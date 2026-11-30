"""End to end: the replayer waits for service-anomaly-detector on two short real scenarios.

Needs `just up`, `bronze/Bank/` written, the environment of `infra-local/.env` (`just
test-integration` loads it) and `cargo`. The test builds the binary itself (`cargo build
--release`, a no-op when it is up to date): a binary built earlier could be older than the
source and still be the one whose version gets recorded. It starts the binary as its own
subprocess, on a free port of Shelkyr's range with only the variables it needs, so a
detector the owner runs (`just detector`) is neither reused nor disturbed. It replays two
scenarios of the catalogue with `experiments/skeleton.toml` (a scored run replays a
scenario) against the same process, then stops the process
it started (its own PID, SIGTERM) and removes what the replays created: their MLflow runs,
their `detection` and `replay_run` rows, and the `experiment` row only if the test created it.

The skeleton detects nothing, so the scored replay stands in for it: on a real single-incident
scenario of the catalogue, it writes three `detection` rows for the run once the detector
reports the run done, before the replayer scores it. Step 6 then reads them, the labels from
the object store, checks the scenario's count and logs the score to the run's MLflow run. A
scored replay whose scenario cuts a detection window (one built by hand: the catalogue holds
none) is refused before anything is touched.
"""

import dataclasses
import socket
import subprocess
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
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
from replayer.run_registry import RunStatus, insert_replay_run
from replayer.wait import (
    DETECTOR,
    FetchError,
    Published,
    Service,
    ServiceDone,
    ServiceNotReadyError,
    fetch_json,
    wait_until_done,
)
from replayer.window import ReplayWindow
from scoring.catalogue import catalogue_path, read_catalogue
from scoring.detection import WINDOW_AFTER_T0, WINDOW_BEFORE_T0, CutWindowError
from scoring.replay_run import MATCHING_ARTIFACT
from scoring.scenarios import SCENARIO_LEAD, Scenario, ScenarioKind
from steps.normalize_bank import LABELS
from storage.datasets import BANK_EVENT_TIME
from storage.s3_client import S3Client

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
# Two of the shortest scenarios of the catalogue (50 minutes, one incident each).
REPLAYED = ("2021-03-04-02", "2021-03-04-04")


def scenario_named(name: str) -> Scenario:
    return read_catalogue(catalogue_path())[name]


def scored_request(experiment: Experiment, scenario: Scenario) -> ReplayRequest:
    return ReplayRequest(experiment, scenario.window, None, scenario=scenario)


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
    scenarios: list[Scenario]
    results: list[ReplayResult]
    final_status: dict


@pytest.fixture(scope="module")
def replays(config, detector_config, skeleton) -> Iterator[Replays]:
    """Two replays of different scenarios against the same detector process."""
    created_experiment = not stored_experiment(config, skeleton)
    # Every run a replay registers, a failed one included: exactly what the cleanup removes.
    created_runs: list[str] = []

    def recorded(db: object, replay_run_id: str, *rest: object) -> None:
        created_runs.append(replay_run_id)
        insert_replay_run(db, replay_run_id, *rest)

    scenarios = [scenario_named(name) for name in REPLAYED]
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(replay_module, "insert_replay_run", recorded)
            results = [
                replay(scored_request(skeleton, scenario), detector_config)
                for scenario in scenarios
            ]
        status = fetch_json(f"{detector_config.anomaly_detector_url}/status")
        yield Replays(scenarios, results, status)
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
    for result, scenario in zip(replays.results, replays.scenarios, strict=True):
        assert result.counts == bronze_counts(config, scenario.window)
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
        replay(scored_request(skeleton, scenario_named(REPLAYED[0])), nobody)

    assert (watermarks(config), run_count(config, skeleton)) == before


MINUTE = timedelta(minutes=1)
HOUR = timedelta(hours=1)
# The false positive: inside the scenario's lead, before the incident's detection window.
FALSE_POSITIVE_BEFORE_T0 = 3 * MINUTE
assert WINDOW_BEFORE_T0 < FALSE_POSITIVE_BEFORE_T0 <= SCENARIO_LEAD


def single_incident_scenario() -> Scenario:
    """The first scenario of the committed catalogue with one incident, a whole lead and no
    midnight inside: its t0 is its start plus the lead."""
    return next(
        scenario
        for scenario in read_catalogue(catalogue_path()).values()
        if scenario.kind is ScenarioKind.INCIDENT
        and scenario.expected_incidents == 1
        and not scenario.lead_shortened
        and scenario.window.days() == [scenario.day]
    )


@dataclass(frozen=True)
class Scored:
    result: ReplayResult
    t0: datetime
    scenario: Scenario


def insert_detections(
    config: Config, published: Published, experiment_id: str, rows: list[tuple]
) -> None:
    with psycopg.connect(config.database_url or "", autocommit=True) as db:
        for sequence, detected_at, component in rows:
            db.execute(
                "INSERT INTO detection (replay_run_id, sequence, experiment_id, stage, "
                "detected_at, component) VALUES (%s, %s, %s, %s, %s, %s)",
                (published.replay_run_id, sequence, experiment_id, "itest", detected_at, component),
            )


@pytest.fixture(scope="module")
def scored(config, detector_config, skeleton) -> Iterator[Scored]:
    """One replay of a real single-incident scenario; its detections: a match one minute
    after t0, a duplicate at the same instant (the higher sequence), a false positive before
    the detection window opens (the lowest time, the highest sequence)."""
    scenario = single_incident_scenario()
    t0 = scenario.start + SCENARIO_LEAD
    rows = [
        (0, t0 + MINUTE, "itest-component"),
        (1, t0 + MINUTE, "itest-component"),
        (2, t0 - FALSE_POSITIVE_BEFORE_T0, None),
    ]
    created_experiment = not stored_experiment(config, skeleton)
    created_runs: list[str] = []

    def recorded(db: object, replay_run_id: str, *rest: object) -> None:
        created_runs.append(replay_run_id)
        insert_replay_run(db, replay_run_id, *rest)

    def done_then_detected(service: Service, published: Published, timeout: float) -> ServiceDone:
        done = wait_until_done(service, published, timeout)
        insert_detections(config, published, skeleton.experiment_id, rows)
        return done

    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(replay_module, "insert_replay_run", recorded)
            patch.setattr(replay_module, "wait_until_done", done_then_detected)
            result = replay(scored_request(skeleton, scenario), detector_config)
        yield Scored(result, t0, scenario)
    finally:
        experiment_id = skeleton.experiment_id if created_experiment else None
        remove_created(config, created_runs, experiment_id)


def logged_matching(run_id: str) -> dict:
    """The matching artifact of a run. Listed first: a download of a missing artifact is
    retried for minutes before it fails."""
    listed = [artifact.path for artifact in mlflow.MlflowClient().list_artifacts(run_id, "scoring")]
    assert listed == [MATCHING_ARTIFACT]
    return mlflow.artifacts.load_dict(f"runs:/{run_id}/{MATCHING_ARTIFACT}")


def test_scored_replay_ends_done_with_its_detections_matched(config, scored):
    with psycopg.connect(config.database_url or "") as db:
        status = db.execute(
            "SELECT status FROM replay_run WHERE replay_run_id = %s",
            (scored.result.replay_run_id,),
        ).fetchone()

    assert status == (RunStatus.DONE.value,)
    assert scored.result.score is not None
    assert [v.verdict.value for v in scored.result.score.verdicts] == [
        "false_positive",
        "match",
        "duplicate",
    ]


def test_scored_replay_logs_the_detection_metrics_to_its_mlflow_run(config, scored):
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    logged = mlflow.get_run(scored.result.replay_run_id).data

    metrics = {k: v for k, v in logged.metrics.items() if k.startswith("detection.")}
    replayed = scored.scenario.end - scored.scenario.start
    normal = replayed - (WINDOW_BEFORE_T0 + WINDOW_AFTER_T0)
    assert metrics == {
        "detection.incidents": 1,
        "detection.incidents_detected": 1,
        "detection.incidents_missed": 0,
        "detection.detections": 3,
        "detection.matches": 1,
        "detection.duplicates": 1,
        "detection.false_positives": 1,
        "detection.replayed_hours": pytest.approx(replayed / HOUR),
        "detection.normal_period_hours": pytest.approx(normal / HOUR),
        "detection.rate": 1.0,
        "detection.rate_ci_low": 1.0,
        "detection.rate_ci_high": 1.0,
        "detection.delay_median_s": MINUTE.total_seconds(),
        "detection.delay_p90_s": MINUTE.total_seconds(),
        "detection.false_positives_per_hour": pytest.approx(1 / (normal / HOUR)),
    }
    assert logged.params["scoring.window_before_t0_s"] == str(WINDOW_BEFORE_T0.total_seconds())
    assert logged.params["scoring.window_after_t0_s"] == str(WINDOW_AFTER_T0.total_seconds())
    assert logged.params["replayed_days"] == str(scored.scenario.day)
    assert logged.params["scenario"] == scored.scenario.name
    assert logged.params["scenario_kind"] == "incident"
    assert logged.params["scenario_expected_incidents"] == "1"


def test_scored_replay_logs_the_matching_a_reader_can_audit(config, scored):
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)

    record = logged_matching(scored.result.replay_run_id)

    t0 = scored.t0.astimezone(UTC).isoformat()
    assert [(d["sequence"], d["verdict"]) for d in record["detections"]] == [
        (2, "false_positive"),
        (0, "match"),
        (1, "duplicate"),
    ]
    assert record["detections"][1]["incident"]["t0"] == t0
    ((incident,),) = [record["incidents"]]
    assert (incident["t0"], incident["detected"], incident["matched_sequence"]) == (t0, True, 0)
    assert incident["delay_s"] == MINUTE.total_seconds()


def test_replays_without_detections_are_scored_with_none(config, replays):
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    for result, scenario in zip(replays.results, replays.scenarios, strict=True):
        logged = mlflow.get_run(result.replay_run_id).data
        record = logged_matching(result.replay_run_id)

        labelled = labelled_t0s(config, scenario.window)
        assert len(labelled) == scenario.expected_incidents
        assert logged.metrics["detection.detections"] == 0
        assert logged.metrics["detection.incidents"] == len(labelled)
        assert [incident["t0"] for incident in record["incidents"]] == labelled
        assert record["detections"] == []


def labelled_t0s(config: Config, window: ReplayWindow) -> list[str]:
    """The t0 of the labels inside `window`, read straight from bronze (not through the
    scoring), in UTC as the matching artifact writes them."""
    frame, _ = S3Client.from_config(config).read_days(LABELS, window.days())
    t0s = sorted(t0 for (t0,) in frame.select(BANK_EVENT_TIME).iter_rows())
    return [t0.astimezone(UTC).isoformat() for t0 in t0s if window.start <= t0 < window.end]


def test_scored_replay_cutting_a_detection_window_is_refused_before_anything(config, skeleton):
    # No detector listens: the refusal comes before the service is even asked.
    (port,) = free_ports(1)
    nobody = dataclasses.replace(config, anomaly_detector_port=port)
    real = single_incident_scenario()
    t0 = real.start + SCENARIO_LEAD
    # A scenario the catalogue cannot hold: its end falls inside the incident's window.
    cut = dataclasses.replace(
        real, name="itest-cut", start=t0 - 5 * MINUTE, end=t0 + 5 * MINUTE, expected_incidents=1
    )
    before = (watermarks(config), run_count(config, skeleton))

    with pytest.raises(CutWindowError, match="its end .* falls inside"):
        replay(scored_request(skeleton, cut), nobody)

    assert (watermarks(config), run_count(config, skeleton)) == before
