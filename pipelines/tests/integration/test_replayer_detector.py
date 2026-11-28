"""End to end: the replayer waits for service-anomaly-detector on two short real windows.

Needs `just up`, `bronze/Bank/` written, the environment of `infra-local/.env` (`just
test-integration` loads it) and `cargo`. The test builds the binary itself (`cargo build
--release`, a no-op when it is up to date): a binary built earlier could be older than the
source and still be the one whose version gets recorded. It starts the binary as its own
subprocess, on a free port of Shelkyr's range with only the variables it needs, so a
detector the owner runs (`just detector`) is neither reused nor disturbed. It replays two
windows with `experiments/skeleton.toml` against the same process, then stops the process
it started (its own PID, SIGTERM) and removes what the replays created: their MLflow runs,
their `replay_run` rows, and the `experiment` row only if the test created it.
"""

import dataclasses
import socket
import subprocess
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import mlflow
import psycopg
import pytest
from confluent_kafka import TopicPartition
from confluent_kafka.admin import AdminClient, OffsetSpec
from replayer_stack import bronze_counts, checked_config, remove_created

from config import Config
from replayer import replay as replay_module
from replayer.__main__ import replay
from replayer.contract import TOPIC
from replayer.experiment import Experiment, load_experiment
from replayer.isolation import SHELKYR_PORTS
from replayer.replay import ReplayRequest, ReplayResult
from replayer.run_registry import insert_replay_run
from replayer.wait import DETECTOR, FetchError, ServiceNotReadyError, fetch_json
from replayer.window import ReplayWindow, parse_instant

pytestmark = pytest.mark.integration

REPO = next(path for path in Path(__file__).resolve().parents if (path / "justfile").is_file())
CRATE = REPO / "service-anomaly-detector"
BINARY = CRATE / "target" / "release" / "service-anomaly-detector"
LOG = Path.home() / ".local" / "state" / "shelkyr" / "logs" / "itest-service-anomaly-detector.log"
# Ports of Shelkyr's range next to the detector's default, none of them in `.env.example`.
CANDIDATE_PORTS = range(28091, 28100)
BUILD_TIMEOUT_S = 900
READY_TIMEOUT_S = 60.0
STOP_TIMEOUT_S = 30.0
WINDOWS = (
    ReplayWindow(
        parse_instant("2021-03-04T10:00:00+08:00"), parse_instant("2021-03-04T10:05:00+08:00")
    ),
    ReplayWindow(
        parse_instant("2021-03-04T10:05:00+08:00"), parse_instant("2021-03-04T10:10:00+08:00")
    ),
)


@pytest.fixture(scope="module")
def config() -> Config:
    return checked_config()


def free_ports(count: int) -> list[str]:
    """Ports of CANDIDATE_PORTS nothing listens on now."""
    found = []
    for port in CANDIDATE_PORTS:
        assert port in SHELKYR_PORTS
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) != 0:
                found.append(str(port))
        if len(found) == count:
            return found
    raise AssertionError(f"fewer than {count} free ports in {CANDIDATE_PORTS}")


def build_detector() -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as log:
        built = subprocess.run(
            ["cargo", "build", "--release", "--quiet"],
            cwd=CRATE,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=BUILD_TIMEOUT_S,
            check=False,
        )
    assert built.returncode == 0, f"cargo build failed: see {LOG}"


def wait_ready(process: subprocess.Popen, url: str) -> None:
    deadline = time.monotonic() + READY_TIMEOUT_S
    while True:
        assert process.poll() is None, f"the detector exited with {process.returncode}: {LOG}"
        try:
            fetch_json(f"{url}/ready")
            return
        except FetchError as error:
            assert time.monotonic() < deadline, f"not ready in {READY_TIMEOUT_S}s: {error}"
        time.sleep(0.2)  # a poll interval, not a synchronisation: the deadline decides


def stop(process: subprocess.Popen) -> None:
    """The process this module started, and only it: SIGTERM, then SIGKILL if it hangs."""
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=STOP_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=STOP_TIMEOUT_S)


@pytest.fixture(scope="module")
def detector_config(config) -> Iterator[Config]:
    """The configuration of a detector this module starts, built from the current source."""
    build_detector()
    (port,) = free_ports(1)
    own = dataclasses.replace(config, anomaly_detector_port=port)
    env = {
        "SHELKYR_KAFKA_BOOTSTRAP_SERVERS": config.kafka_bootstrap_servers,
        "SHELKYR_ANOMALY_DETECTOR_PORT": port,
        "SHELKYR_ANOMALY_DETECTOR_LOG": "info",
    }
    with LOG.open("a", encoding="utf-8") as log:
        process = subprocess.Popen([BINARY], env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        wait_ready(process, own.anomaly_detector_url)
        yield own
    finally:
        stop(process)
    assert process.returncode == 0, f"the detector stopped with {process.returncode}: {LOG}"


def stored_experiment(config: Config, experiment: Experiment) -> bool:
    with psycopg.connect(config.database_url or "") as db:
        row = db.execute(
            "SELECT 1 FROM experiment WHERE experiment_id = %s", (experiment.experiment_id,)
        ).fetchone()
    return row is not None


@pytest.fixture(scope="module")
def skeleton() -> Experiment:
    return load_experiment(REPO / "experiments" / "skeleton.toml")


@dataclass(frozen=True)
class Replays:
    results: list[ReplayResult]
    final_status: dict


@pytest.fixture(scope="module")
def replays(config, detector_config, skeleton) -> Iterator[Replays]:
    """Two replays of different windows against the same detector process."""
    created_experiment = not stored_experiment(config, skeleton)
    # Every run a replay registers, a failed one included: exactly what the cleanup removes.
    created_runs: list[str] = []

    def recorded(db: object, replay_run_id: str, *rest: object) -> None:
        created_runs.append(replay_run_id)
        insert_replay_run(db, replay_run_id, *rest)

    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(replay_module, "insert_replay_run", recorded)
            results = [
                replay(ReplayRequest(skeleton, window, speed=None), detector_config)
                for window in WINDOWS
            ]
        yield Replays(results, fetch_json(f"{detector_config.anomaly_detector_url}/status"))
    finally:
        experiment_id = skeleton.experiment_id if created_experiment else None
        remove_created(config, created_runs, experiment_id)


def test_replays_with_the_detector_end_done_with_its_version_and_the_bronze_counts(config, replays):
    version = replays.final_status["build_version"]
    runs = [result.replay_run_id for result in replays.results]
    with psycopg.connect(config.database_url or "") as db:
        stored = db.execute(
            "SELECT replay_run_id, status, service_versions, finished_at IS NOT NULL"
            " FROM replay_run WHERE replay_run_id = ANY(%s) ORDER BY started_at",
            (runs,),
        ).fetchall()

    assert stored == [(run, "done", {DETECTOR: version}, True) for run in runs]
    for result, window in zip(replays.results, WINDOWS, strict=True):
        assert result.counts == bronze_counts(config, window)
        assert result.service_versions == {DETECTOR: version}


def test_replays_with_the_detector_log_its_version_and_counts_to_mlflow(config, replays):
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    for result in replays.results:
        logged = mlflow.get_run(result.replay_run_id).data

        assert logged.params[f"{DETECTOR}.build_version"] == replays.final_status["build_version"]
        for signal, count in result.counts.items():
            assert logged.metrics[f"{DETECTOR}.messages_{signal}"] == count


def test_the_detector_ends_on_the_second_run_with_its_counts(replays):
    second = replays.results[1]

    assert replays.final_status["replay_run_id"] == second.replay_run_id
    assert replays.final_status["counts"] == second.counts
    assert replays.final_status["done"] is True


def watermarks(config: Config) -> tuple[int, int]:
    admin = AdminClient({"bootstrap.servers": config.kafka_bootstrap_servers})
    partition = TopicPartition(TOPIC, 0)
    low = admin.list_offsets({partition: OffsetSpec.earliest()}, request_timeout=10)
    high = admin.list_offsets({partition: OffsetSpec.latest()}, request_timeout=10)
    return low[partition].result().offset, high[partition].result().offset


def run_count(config: Config, experiment: Experiment) -> int:
    with psycopg.connect(config.database_url or "") as db:
        row = db.execute(
            "SELECT count(*) FROM replay_run WHERE experiment_id = %s", (experiment.experiment_id,)
        ).fetchone()
    return row[0] if row else 0


def test_replay_with_the_detector_not_running_fails_and_touches_nothing(config, skeleton):
    (port,) = free_ports(1)
    nobody = dataclasses.replace(config, anomaly_detector_port=port)
    before = (watermarks(config), run_count(config, skeleton))

    with pytest.raises(ServiceNotReadyError, match=f"{DETECTOR} is under test but not ready"):
        replay(ReplayRequest(skeleton, WINDOWS[0], speed=None), nobody)

    assert (watermarks(config), run_count(config, skeleton)) == before
