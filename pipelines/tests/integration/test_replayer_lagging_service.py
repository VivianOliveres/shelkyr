"""End to end: a service that is behind when the next replay empties the topic ends that
replay done (the reason the reset deletes records instead of the topic,
`.claude/decisions/architecture.md`, 2026-11-28).

Needs what `test_replayer_detector.py` needs, and refuses to start, as it does, while another
detector answers. The module starts its own detector process and signals only that PID:
SIGSTOP freezes it, SIGCONT resumes it, SIGTERM stops it at the end.

1. Run N, a scenario of 50 minutes, with a short wait. Once the detector has started reading run N
   (its status shows run N's start offset and some messages, not done), the publication
   pauses, the detector is stopped, and the publication goes on. Run N fails: the stopped
   detector never answers its status.
2. Run N+1, another scenario. The detector must answer the ready check, which comes after the
   bronze read: it is resumed just before it. Its status is read again just before the
   reset deletes the records: still run N, not done, far behind what was published. That
   is the case under test: a consumer positioned inside records that the reset deletes.
3. Run N+1 must end done: the detector got "offset out of range", resumed at run N+1's start
   message, logged run N superseded, and reports run N+1 done at the offset of its start.

Both runs put the detector under test, so both are scored runs and replay scenarios of the
catalogue (`.claude/decisions/evaluation.md`, 2026-11-30).

No fixed sleep: each step waits for an observable condition (the replayer's own calls, the
detector's status), under a deadline. Everything the replays created is removed, the failed
run N included.
"""

import dataclasses
import json
import signal
import subprocess
import time
from collections.abc import Iterator

import psycopg
import pytest
from replayer_stack import bronze_counts, checked_config, remove_created
from test_replayer_detector import (
    BINARY,
    LOG,
    REPO,
    build_detector,
    detector_env,
    free_ports,
    require_no_detector_answering,
    scenario_named,
    scored_request,
    stop,
    stored_experiment,
    wait_ready,
)

from config import Config
from replayer import __main__ as replayer_main
from replayer import replay as replay_module
from replayer.__main__ import replay
from replayer.broker import ReplayProducer
from replayer.experiment import Experiment, load_experiment
from replayer.replay import ReplayRequest, ReplayResult
from replayer.run_registry import RunStatus, insert_replay_run
from replayer.wait import FetchError, ServiceWaitTimeout, fetch_json

pytestmark = pytest.mark.integration

LAG_LOG = LOG.with_name("itest-lagging-service-anomaly-detector.log")
# Scenarios of the catalogue, among the shortest (50 minutes). Run N, in the day, is far
# more messages than the detector reads between its resumption and the reset, which the
# status read at the reset checks.
RUN_N = "2021-03-04-04"
RUN_N1 = "2021-03-04-02"
# Run N's wait: the detector is stopped, so any wait ends in a timeout; a short one suffices.
STOPPED_WAIT_S = 5.0
# Run N pauses after this many messages, to let the detector start reading it.
PAUSE_AFTER = 10_000
READING_TIMEOUT_S = 60.0
POLL_S = 0.05  # a poll interval, not a synchronisation: each wait has its deadline
SUPERSEDED = "replay run superseded before its end marker"


@dataclasses.dataclass
class Lagged:
    """What the module saw: the offsets the two resets returned, the detector's status at
    each step, the two runs' rows, its log lines since it started."""

    resets: list[int] = dataclasses.field(default_factory=list)
    before_stop: dict = dataclasses.field(default_factory=dict)
    at_reset: dict = dataclasses.field(default_factory=dict)
    run_n_error: str = ""
    result: ReplayResult | None = None
    final: dict = dataclasses.field(default_factory=dict)
    rows: list[tuple] = dataclasses.field(default_factory=list)
    log: list[dict] = dataclasses.field(default_factory=list)


def status_of(url: str) -> dict:
    return fetch_json(f"{url}/status")


def wait_reading(url: str, start_offset: int) -> dict:
    """The detector's status once it reads the run whose start message is at `start_offset`."""
    deadline = time.monotonic() + READING_TIMEOUT_S
    while True:
        try:
            status = status_of(url)
        except FetchError:
            status = {}
        total = sum((status.get("counts") or {}).values())
        if status.get("start_offset") == start_offset and total > 0:
            return status
        assert time.monotonic() < deadline, f"not reading run N in {READING_TIMEOUT_S}s: {status}"
        time.sleep(POLL_S)


def log_lines(after: int) -> list[dict]:
    with LAG_LOG.open("rb") as log:
        log.seek(after)
        return [json.loads(line) for line in log.read().splitlines() if line.startswith(b"{")]


def stored_rows(config: Config, runs: list[str]) -> list[tuple]:
    with psycopg.connect(config.database_url or "") as db:
        return db.execute(
            "SELECT status, finished_at IS NOT NULL FROM replay_run"
            " WHERE replay_run_id = ANY(%s) ORDER BY started_at",
            (runs,),
        ).fetchall()


@pytest.fixture(scope="module")
def config() -> Config:
    return checked_config()


@pytest.fixture(scope="module")
def detector(config) -> Iterator[tuple[subprocess.Popen, Config]]:
    """A detector of this module's own: frozen and resumed by it, so never shared."""
    require_no_detector_answering(config)
    build_detector()
    (port,) = free_ports(1)
    own = dataclasses.replace(config, anomaly_detector_port=port)
    LAG_LOG.parent.mkdir(parents=True, exist_ok=True)
    with LAG_LOG.open("a", encoding="utf-8") as log:
        process = subprocess.Popen(
            [BINARY], env=detector_env(config, port), stdout=log, stderr=subprocess.STDOUT
        )
    try:
        wait_ready(process, own.anomaly_detector_url)
        yield process, own
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGCONT)  # a stopped process cannot handle SIGTERM
        stop(process)
    assert process.returncode == 0, f"the detector stopped with {process.returncode}: {LAG_LOG}"


def run_n(patch: pytest.MonkeyPatch, process: subprocess.Popen, own: Config, seen: Lagged):
    """Run N: the detector is frozen once it reads the run, and the run fails on the wait."""

    class PausingProducer(ReplayProducer):
        sent = 0

        def send(self, value: bytes) -> None:
            super().send(value)
            self.sent += 1
            if self.sent == PAUSE_AFTER:
                self.flush()
                seen.before_stop = wait_reading(own.anomaly_detector_url, seen.resets[-1])
                process.send_signal(signal.SIGSTOP)

    with patch.context() as during_run_n:
        during_run_n.setattr(replayer_main, "ReplayProducer", PausingProducer)
        with pytest.raises(ServiceWaitTimeout) as raised:
            scenario = scenario_named(RUN_N)
            request = ReplayRequest(skeleton(), scenario.window, None, STOPPED_WAIT_S, scenario)
            replay(request, own)
    seen.run_n_error = str(raised.value)


def run_n1(patch: pytest.MonkeyPatch, process: subprocess.Popen, own: Config, seen: Lagged):
    """Run N+1: the detector resumes just before its ready check, behind run N's end."""
    real_ready = replay_module.require_ready

    def resume_then_check(service: object) -> None:
        process.send_signal(signal.SIGCONT)
        real_ready(service)  # type: ignore[arg-type]

    patch.setattr(replay_module, "require_ready", resume_then_check)
    seen.result = replay(scored_request(skeleton(), scenario_named(RUN_N1)), own)
    seen.final = status_of(own.anomaly_detector_url)


def skeleton() -> Experiment:
    return load_experiment(REPO / "experiments" / "skeleton.toml")


@pytest.fixture(scope="module")
def lagged(config, detector) -> Iterator[Lagged]:
    process, own = detector
    created_experiment = not stored_experiment(config, skeleton())
    created_runs: list[str] = []
    seen = Lagged()
    log_from = LAG_LOG.stat().st_size
    real_reset = replay_module.reset_topic

    def recorded(db: object, replay_run_id: str, *rest: object) -> None:
        created_runs.append(replay_run_id)
        insert_replay_run(db, replay_run_id, *rest)

    def reset(admin: object) -> int:
        if seen.resets:  # run N+1: the detector, resumed, is still inside run N
            seen.at_reset = status_of(own.anomaly_detector_url)
        seen.resets.append(real_reset(admin))
        return seen.resets[-1]

    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(replay_module, "insert_replay_run", recorded)
            patch.setattr(replay_module, "reset_topic", reset)
            run_n(patch, process, own, seen)
            run_n1(patch, process, own, seen)
        seen.rows = stored_rows(config, created_runs)
        seen.log = log_lines(log_from)
        yield seen
    finally:
        experiment_id = skeleton().experiment_id if created_experiment else None
        remove_created(config, created_runs, experiment_id)


def test_run_n_fails_on_the_wait_for_the_frozen_detector(lagged):
    assert "did not report replay run" in lagged.run_n_error
    assert lagged.before_stop["done"] is False
    assert lagged.before_stop["start_offset"] == lagged.resets[0]


def test_the_detector_is_behind_run_n_when_the_next_reset_deletes_it(config, lagged):
    published = sum(bronze_counts(config, scenario_named(RUN_N).window).values())
    behind = published - sum(lagged.at_reset["counts"].values())

    assert lagged.at_reset["replay_run_id"] == lagged.before_stop["replay_run_id"]
    assert lagged.at_reset["done"] is False
    assert behind > published // 10, f"only {behind} of {published} messages behind"
    # Its position is in what the reset of run N+1 deletes: below the new low watermark.
    assert lagged.at_reset["start_offset"] < lagged.resets[1]


def test_the_next_run_ends_done_from_its_own_start_message(config, lagged):
    assert lagged.result is not None
    assert lagged.result.status is RunStatus.DONE
    assert lagged.result.counts == bronze_counts(config, scenario_named(RUN_N1).window)
    assert lagged.final["replay_run_id"] == lagged.result.replay_run_id
    assert lagged.final["start_offset"] == lagged.resets[1]
    assert lagged.rows == [("failed", True), ("done", True)]


def test_the_detector_logs_run_n_superseded_by_the_next_run(lagged):
    superseded = [line for line in lagged.log if line.get("message") == SUPERSEDED]

    assert [line.get("replay_run_id") for line in superseded] == [
        lagged.before_stop["replay_run_id"]
    ]


def test_the_detector_resumed_at_the_next_run_through_an_offset_reset(lagged):
    # librdkafka's own wording (rdkafka 2.x): its position was deleted, so it reset to the
    # earliest offset, the next run's start message.
    resets = [
        line["message"]
        for line in lagged.log
        if "offset reset" in line.get("message", "") and "Offset out of range" in line["message"]
    ]

    assert len(resets) == 1
    assert f"BEGINNING offset offset {lagged.resets[1]}" in resets[0]
