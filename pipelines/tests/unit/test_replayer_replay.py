import dataclasses
import signal
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import timedelta
from types import SimpleNamespace

import pytest
from replayer_bronze import (
    D04,
    WINDOW_COUNTS,
    InstantClock,
    at,
    capture,
    fixture_window,
    write_window,
)
from test_replayer_broker import FakeAdmin
from test_replayer_run_registry import EXPERIMENT, FakeConnection

from config import get_config
from replayer import broker, publish, replay, wait
from replayer.broker import DeliveryError
from replayer.contract import SIGNALS, TOPIC, decode, schema_sha256
from replayer.experiment import Experiment
from replayer.replay import (
    MLFLOW_EXPERIMENT,
    ReplayRequest,
    ScoredRunWithoutScenarioError,
    Stack,
    run_replay,
)
from replayer.run_registry import ExperimentConflictError, RunStatus
from replayer.wait import (
    DETECTOR,
    FetchError,
    Service,
    ServiceNotReadyError,
    ServiceRunError,
    ServiceWaitTimeout,
)
from replayer.window import ReplayWindow
from scoring.detection import CutWindowError, DetectionScore, score_detections
from scoring.scenarios import Scenario, ScenarioKind
from storage.frames import ControlTotalError
from storage.locks import LockHeldError, step_lock
from storage.s3_client import MissingPartitionError, S3Client

NO_EXCLUSIONS = ()  # no unlabelled failure is excluded in these tests

RUN_ID = "f" * 32
SCHEMA_ID = 9
# The topic as earlier replays left it: offsets never restart at 0.
TOPIC_HIGH = 1_181_023


class FakeRun:
    def __init__(self, mlflow: "FakeMlflow") -> None:
        self.mlflow = mlflow
        self.info = SimpleNamespace(run_id=RUN_ID)

    def __enter__(self) -> "FakeRun":
        return self

    def __exit__(self, kind: type | None, *_: object) -> None:
        self.mlflow.on_end()
        # mlflow.ActiveRun ends the run FAILED when the body raised.
        self.mlflow.ended = "FAILED" if kind else "FINISHED"


@dataclass
class FakeMlflow:
    """The calls of the `mlflow` module the replay makes."""

    experiment: str | None = None
    run_name: str | None = None
    tags: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    texts: dict = field(default_factory=dict)
    ended: str | None = None
    # Called as the run ends, before its status is set.
    on_end: Callable[[], None] = lambda: None

    def set_experiment(self, name: str) -> None:
        self.experiment = name

    def start_run(self, run_name: str, tags: dict) -> FakeRun:
        self.run_name, self.tags = run_name, tags
        return FakeRun(self)

    def log_params(self, params: dict) -> None:
        self.params |= params

    def log_metrics(self, metrics: dict) -> None:
        self.metrics |= metrics

    def log_text(self, text: str, path: str) -> None:
        self.texts[path] = text

    def set_tag(self, key: str, value: str) -> None:
        self.tags[key] = value

    def log_provenance(self, dataset_version: str) -> dict:
        """Stands for ml.reproducibility.log_run_provenance, which logs through mlflow."""
        self.params["dataset_version"] = dataset_version
        return {"dataset_version": dataset_version}


@dataclass
class FakeProducer:
    timeline: list[str] = field(default_factory=list)
    sent: list[bytes] = field(default_factory=list)
    flushed: bool = False
    fail_flush: bool = False
    # Called with the number of values sent so far, after each send.
    on_send: Callable[[int], None] = lambda sent: None

    def send(self, value: bytes) -> None:
        self.sent.append(value)
        self.timeline.append(f"send.{decode(value)[1]['kind']}")
        self.on_send(len(self.sent))

    def flush(self) -> None:
        self.timeline.append("flush")
        if self.fail_flush:
            raise DeliveryError("1 delivery error(s), the first: invented")
        self.flushed = True


VERSION = "0.1.0+394f1df78fb6"
DETECTOR_URL = "http://127.0.0.1:28090"
# An experiment with no service under test: no [detector] section.
PUBLISH_ONLY = Experiment(
    "publish-only", {"name": "publish-only"}, '{"name":"publish-only"}', "1" * 16
)


@dataclass
class FakeDetector:
    """Answers `/ready` and `/status` like service-anomaly-detector, from what the producer sent.

    `stale_polls`: how many status polls still show the previous run done. Its start message
    is at the offset the reset returns, as on the broker.
    """

    producer: FakeProducer
    start_offset: int = TOPIC_HIGH
    ready: bool = True
    stale_polls: int = 0
    detections: int = 0  # rows it reports committed for the run
    changes: dict = field(default_factory=dict)
    urls: list[str] = field(default_factory=list)
    # Called on each status poll, after it is recorded.
    on_status: Callable[[int], None] = lambda polls: None

    def __call__(self, url: str, timeout_s: float | None = None) -> dict:
        self.urls.append(url)
        if url == f"{DETECTOR_URL}/ready":
            if not self.ready:
                raise FetchError(f"GET {url}: connection refused")
            return {"status": "ready", "broker": "ok"}
        assert url == f"{DETECTOR_URL}/status", url
        if not self.producer.sent:  # the status of the ready check: no run yet
            return self._status(None, False, dict.fromkeys(SIGNALS, 0)) | {"start_offset": None}
        polls = sum(u.endswith("/status") for u in self.urls) - 1
        self.on_status(polls)
        if polls <= self.stale_polls:
            return self._status("previous-run", True, dict.fromkeys(SIGNALS, 1))
        messages = [decode(value)[1] for value in self.producer.sent]
        run = messages[0]["replay_run_id"] if messages else None
        counts = dict.fromkeys(SIGNALS, 0)
        for message in messages:
            if message["kind"] in counts:
                counts[message["kind"]] += 1
        done = bool(messages) and messages[-1]["kind"] == "replay_end"
        return self._status(run, done, counts)

    def _status(self, run: str | None, done: bool, counts: dict) -> dict:
        body = {
            "build_version": VERSION,
            "replay_run_id": run,
            "done": done,
            "counts": counts,
            "counts_match": True if done else None,
            "decode_errors": 0,
            "ignored": 0,
            "start_offset": self.start_offset,
            "schema_sha256": schema_sha256(),
            "detections": self.detections,
            "error": None,
        }
        return body | self.changes


@dataclass
class FakeScorer:
    """Stands for scoring.replay_run.score_replay_run bound to the stack's clients: records
    each call with the last status the run row was given at that moment."""

    db: FakeConnection
    calls: list[tuple[str, ReplayWindow, int, int, tuple]] = field(default_factory=list)
    fail: BaseException | None = None
    # Called on each call, after it is recorded.
    on_score: Callable[[], None] = lambda: None

    def __call__(
        self, replay_run_id: str, window: ReplayWindow, expected: int, reported: int
    ) -> DetectionScore:
        statuses = [params for sql, params in self.db.executed if "SET status" in sql]
        self.calls.append((replay_run_id, window, expected, reported, statuses[-1]))
        self.on_score()
        if self.fail is not None:
            raise self.fail
        return score_detections([], [], window, NO_EXCLUSIONS)


@dataclass
class FakeCheck:
    """Stands for scoring.replay_run.check_replay_window bound to the stack's object store:
    records each window with what the admin client had done by then."""

    admin: FakeAdmin
    checked: list[tuple[ReplayWindow, int, int]] = field(default_factory=list)
    fail: BaseException | None = None

    def __call__(self, window: ReplayWindow, expected: int) -> None:
        self.checked.append((window, expected, len(self.admin.calls)))
        if self.fail is not None:
            raise self.fail


@pytest.fixture
def mlflow(monkeypatch) -> FakeMlflow:
    fake = FakeMlflow()
    monkeypatch.setattr(replay, "mlflow", fake)
    monkeypatch.setattr(replay, "log_run_provenance", fake.log_provenance)
    return fake


@pytest.fixture(autouse=True)
def instant_clocks(monkeypatch):
    """The reset's retries, the pacer and the wait never wait for real, whatever a mutant does."""
    monkeypatch.setattr(broker, "time", InstantClock())
    monkeypatch.setattr(publish, "time", InstantClock())
    monkeypatch.setattr(wait, "time", InstantClock())


@pytest.fixture(autouse=True)
def lock_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("SHELKYR_PIPELINE_LOCK_DIR", str(tmp_path / "locks"))
    get_config.cache_clear()
    yield
    get_config.cache_clear()


@pytest.fixture
def stack(tmp_path) -> Stack:
    timeline: list[str] = []
    registry = SimpleNamespace(register_schema=lambda subject, schema: SCHEMA_ID)
    producer = FakeProducer(timeline=timeline)
    db = FakeConnection()
    admin = FakeAdmin(exists=True, low=0, high=TOPIC_HIGH, timeline=timeline)
    return Stack(
        s3=write_window(S3Client.for_directory(tmp_path / "lake")),
        admin=admin,
        registry=registry,
        producer=producer,
        db=db,
        detector=Service(DETECTOR, DETECTOR_URL, fetch=FakeDetector(producer)),
        check=FakeCheck(admin),
        score=FakeScorer(db),
    )


def fake_check(stack: Stack) -> FakeCheck:
    assert isinstance(stack.check, FakeCheck)
    return stack.check


def fake_scorer(stack: Stack) -> FakeScorer:
    assert isinstance(stack.score, FakeScorer)
    return stack.score


def fake_detector(stack: Stack) -> FakeDetector:
    fetch = stack.detector.fetch
    assert isinstance(fetch, FakeDetector)
    return fetch


def fixture_scenario(expected: int = 2, window: ReplayWindow | None = None) -> Scenario:
    """A scenario over `window` (the window of `write_window` by default), its day the 4th."""
    window = window or fixture_window()
    return Scenario(
        "2021-03-04-day", ScenarioKind.DAY, D04, window.start, window.end, expected, False
    )


def replay_request(
    speed: float | None = None, experiment: Experiment = EXPERIMENT, wait_timeout_s: float = 60.0
) -> ReplayRequest:
    """A replay of `fixture_scenario()`: a run with a service under test replays a scenario."""
    return ReplayRequest(experiment, fixture_window(), speed, wait_timeout_s, fixture_scenario())


def by_hand() -> ReplayRequest:
    """A publish-only replay of the fixture window given by hand, not as a scenario."""
    return ReplayRequest(PUBLISH_ONLY, fixture_window(), None, 60.0)


def decoded(stack: Stack) -> list[dict]:
    values = [decode(value) for value in stack.producer.sent]
    assert {schema_id for schema_id, _ in values} == {SCHEMA_ID}
    return [message for _, message in values]


def test_run_replay_publishes_start_then_the_window_then_end(stack, mlflow):
    result = run_replay(replay_request(), stack)

    messages = decoded(stack)
    assert [m["kind"] for m in (messages[0], messages[-1])] == ["replay_start", "replay_end"]
    assert len(messages) == 2 + sum(WINDOW_COUNTS.values())
    assert messages[0]["fields"]["experiment_config"] == EXPERIMENT.config_json
    assert messages[0]["fields"]["experiment_name"] == "skeleton"
    assert messages[0]["fields"]["window_start"] == fixture_window().start_ms
    # The end is not sent: a service learns it from the end marker only.
    assert set(messages[0]["fields"]) == {"experiment_config", "experiment_name", "window_start"}
    assert messages[-1]["fields"]["counts"] == WINDOW_COUNTS
    assert {(m["experiment_id"], m["replay_run_id"]) for m in messages} == {
        (EXPERIMENT.experiment_id, RUN_ID)
    }
    assert result.replay_run_id == RUN_ID
    assert result.counts == WINDOW_COUNTS
    assert stack.producer.flushed


def test_run_replay_publishes_in_non_decreasing_available_time(stack, mlflow):
    run_replay(replay_request(), stack)

    times = [m["available_time"] for m in decoded(stack)]
    assert times == sorted(times)
    assert (times[0], times[-1]) == (fixture_window().start_ms, fixture_window().end_ms)


def test_run_replay_empties_the_topic_before_publishing_and_keeps_it(stack, mlflow):
    run_replay(replay_request(), stack)

    timeline = stack.producer.timeline
    assert timeline[:6] == [
        "admin.describe",
        "admin.latest",
        "admin.delete_records",
        "admin.earliest",
        "admin.latest",
        "send.replay_start",
    ]
    assert stack.admin.deleted_before == [TOPIC_HIGH]
    assert stack.admin.created == []


def test_run_replay_logs_the_offset_its_start_message_has(stack, mlflow):
    run_replay(replay_request(), stack)

    assert mlflow.params["topic_start_offset"] == TOPIC_HIGH


def test_run_replay_confirms_every_row_delivered_before_sending_the_end(stack, mlflow):
    run_replay(replay_request(), stack)

    timeline = stack.producer.timeline
    assert timeline[-3:] == ["flush", "send.replay_end", "flush"]
    assert timeline.count("flush") == 2


def test_run_replay_writes_the_experiment_then_the_run_then_its_status(stack, mlflow):
    run_replay(replay_request(), stack)

    statements = [sql.split()[0:4] for sql, _ in stack.db.executed]
    assert statements == [
        ["SELECT", "name,", "config", "FROM"],
        ["INSERT", "INTO", "experiment", "(experiment_id,"],
        ["INSERT", "INTO", "replay_run", "(replay_run_id,"],
        ["UPDATE", "replay_run", "SET", "status"],
        ["UPDATE", "replay_run", "SET", "service_versions"],
        ["UPDATE", "replay_run", "SET", "status"],
        ["UPDATE", "replay_run", "SET", "status"],
    ]
    assert stack.db.executed[2][1][0] == RUN_ID
    assert stack.db.executed[3][1] == ("published", False, RUN_ID)
    assert stack.db.executed[4][1][0].obj == {DETECTOR: VERSION}
    assert stack.db.executed[4][1][1] == RUN_ID
    assert stack.db.executed[5][1] == ("scoring", False, RUN_ID)
    assert stack.db.executed[6][1] == ("done", True, RUN_ID)


def statuses(stack: Stack) -> list[str]:
    """The statuses the run's row was given, in order."""
    return [params[0] for sql, params in stack.db.executed if "SET status" in sql]


def test_run_replay_logs_the_run_to_mlflow(stack, mlflow):
    run_replay(replay_request(), stack)

    assert mlflow.experiment == MLFLOW_EXPERIMENT
    assert mlflow.tags == {
        "experiment_id": EXPERIMENT.experiment_id,
        "experiment_name": "skeleton",
        "eval_days_scored": "false",
        f"{DETECTOR}.build_committed": "true",
    }
    assert mlflow.run_name == "skeleton 2021-03-04T15:58:00Z"
    assert mlflow.params["window_start"] == "2021-03-04T15:58:00+00:00"
    assert mlflow.params["window_end"] == "2021-03-04T16:01:00+00:00"
    assert mlflow.params["speed"] == "max"
    assert mlflow.params["topic"] == TOPIC
    assert mlflow.params["schema_id"] == SCHEMA_ID
    assert mlflow.params["experiment_id"] == EXPERIMENT.experiment_id
    assert mlflow.params["experiment_name"] == "skeleton"
    assert mlflow.params["slice_seconds"] == 600.0
    assert mlflow.params["dataset_version"] == "bronze/Bank"
    assert mlflow.texts == {"experiment.json": EXPERIMENT.config_json}
    for name, count in WINDOW_COUNTS.items():
        assert mlflow.metrics[f"messages_{name}"] == count
    assert mlflow.metrics["messages_total"] == sum(WINDOW_COUNTS.values())
    assert mlflow.metrics["publish_seconds"] > 0
    assert mlflow.ended == "FINISHED"


def test_run_replay_with_speed_paces_the_rows_and_logs_the_factor(stack, mlflow, monkeypatch):
    clock = InstantClock()
    monkeypatch.setattr(publish, "time", clock)

    run_replay(replay_request(speed=10.0), stack)

    assert mlflow.params["speed"] == "10.0"
    assert clock.slept == pytest.approx(15.0)  # 23:58:00 to the last row at 00:00:30, / 10


def test_run_replay_logs_the_publish_time_and_the_rate(stack, mlflow, monkeypatch):
    ticks = iter([100.0, 102.5])
    monkeypatch.setattr(replay, "time", SimpleNamespace(monotonic=lambda: next(ticks)))

    result = run_replay(replay_request(), stack)

    assert result.publish_seconds == 2.5
    assert mlflow.metrics["publish_seconds"] == 2.5
    assert mlflow.metrics["messages_per_second"] == sum(WINDOW_COUNTS.values()) / 2.5


def test_run_replay_with_no_measurable_time_logs_a_zero_rate(stack, mlflow, monkeypatch):
    monkeypatch.setattr(replay, "time", SimpleNamespace(monotonic=lambda: 7.0))

    run_replay(replay_request(), stack)

    assert mlflow.metrics["messages_per_second"] == 0.0


def test_run_replay_logs_the_bronze_counts_and_the_published_run(stack, mlflow, monkeypatch):
    records = capture(monkeypatch, replay.logger)

    run_replay(replay_request(), stack)

    assert records == [
        f"Replay of 2021-03-04 15:58:00+00:00 to 2021-03-04 16:01:00+00:00: {WINDOW_COUNTS} "
        "rows in bronze",
        f"Replay run {RUN_ID} done: {WINDOW_COUNTS} published in "
        f"{mlflow.metrics['publish_seconds']:.1f} s",
    ]


def test_run_replay_twice_publishes_the_same_values(stack, mlflow):
    run_replay(replay_request(), stack)
    first = list(stack.producer.sent)
    stack.producer.sent.clear()
    assert first

    run_replay(replay_request(), stack)

    assert stack.producer.sent == first


def test_run_replay_with_a_delivery_error_marks_the_run_failed_and_raises(stack, mlflow):
    stack.producer.fail_flush = True

    with pytest.raises(DeliveryError):
        run_replay(replay_request(), stack)

    assert "send.replay_end" not in stack.producer.timeline
    assert stack.db.executed[-1][1] == ("failed", True, RUN_ID)
    assert mlflow.ended == "FAILED"


def test_run_replay_with_counts_not_matching_bronze_fails_before_the_end(
    stack, mlflow, monkeypatch
):
    monkeypatch.setattr(
        replay, "window_counts", lambda s3, plan, window: WINDOW_COUNTS | {"trace_span": 3}
    )

    with pytest.raises(ControlTotalError, match="trace_span"):
        run_replay(replay_request(), stack)

    assert decoded(stack)[-1]["kind"] != "replay_end"
    assert stack.db.executed[-1][1] == ("failed", True, RUN_ID)


def test_run_replay_with_a_missing_partition_touches_nothing(stack, mlflow):
    window = ReplayWindow(at(5, 23), at(6, 0, 30))

    with pytest.raises(MissingPartitionError):
        run_replay(
            ReplayRequest(EXPERIMENT, window, None, 60.0, fixture_scenario(2, window)), stack
        )

    assert stack.admin.calls == []
    assert stack.db.executed == []
    assert stack.producer.sent == []
    assert mlflow.experiment is None


def test_run_replay_with_a_foreign_advertised_broker_touches_nothing(stack, mlflow, monkeypatch):
    monkeypatch.setattr(replay, "advertised_brokers", lambda admin: [("broker.example", 9092)])

    with pytest.raises(replay.ForeignEndpointError):
        run_replay(replay_request(), stack)

    assert stack.admin.calls == []
    assert stack.db.executed == []


def test_run_replay_with_a_conflicting_experiment_stored_touches_nothing(stack, mlflow):
    stack.db.stored = ("skeleton", {"name": "skeleton", "detector": {}})

    with pytest.raises(ExperimentConflictError):
        run_replay(replay_request(), stack)

    assert stack.admin.calls == []
    assert stack.producer.sent == []
    assert mlflow.experiment is None


def test_run_replay_while_another_replay_holds_the_topic_touches_nothing(stack, mlflow):
    with step_lock(replay.LOCK_STEP, TOPIC), pytest.raises(LockHeldError):
        run_replay(replay_request(), stack)

    assert stack.admin.calls == []
    assert stack.producer.sent == []


def test_run_replay_holds_the_topic_lock_from_reset_to_close(stack, mlflow):
    held = []

    def try_lock(sent: int) -> None:
        try:
            with step_lock(replay.LOCK_STEP, TOPIC):
                held.append(False)
        except LockHeldError:
            held.append(True)

    stack.producer.on_send = try_lock
    run_replay(replay_request(), stack)

    assert held and all(held)
    with step_lock(replay.LOCK_STEP, TOPIC):  # released at the end
        pass


def test_run_replay_on_sigterm_marks_the_run_failed_and_restores_the_handler(stack, mlflow):
    previous = signal.getsignal(signal.SIGTERM)

    def terminate_at_the_third_message(sent: int) -> None:
        if sent == 3:
            handler = signal.getsignal(signal.SIGTERM)
            assert callable(handler), "no SIGTERM handler installed during the replay"
            handler(signal.SIGTERM, None)

    stack.producer.on_send = terminate_at_the_third_message
    with pytest.raises(replay.ReplayTerminated):
        run_replay(replay_request(), stack)

    assert stack.db.executed[-1][1] == ("failed", True, RUN_ID)
    assert mlflow.ended == "FAILED"
    assert len(stack.producer.sent) == 3
    assert signal.getsignal(signal.SIGTERM) is previous


def test_signals_of_the_end_counts_are_every_signal(stack, mlflow):
    run_replay(replay_request(), stack)

    assert set(decoded(stack)[-1]["fields"]["counts"]) == set(SIGNALS)


def test_run_replay_of_an_experiment_with_a_detector_ends_done_with_its_version(stack, mlflow):
    result = run_replay(replay_request(), stack)

    assert result.status is RunStatus.DONE
    assert result.service_versions == {DETECTOR: VERSION}
    assert mlflow.params[f"{DETECTOR}.build_version"] == VERSION
    for name, count in WINDOW_COUNTS.items():
        assert mlflow.metrics[f"{DETECTOR}.messages_{name}"] == count
    assert mlflow.ended == "FINISHED"


def test_run_replay_with_a_detector_scores_the_run_at_scoring_after_the_wait_then_marks_it_done(
    stack, mlflow
):
    result = run_replay(replay_request(), stack)

    # Scored once, its row already `scoring` (no service writes it any more), not yet
    # finished, and its service versions recorded before.
    assert fake_scorer(stack).calls == [
        (RUN_ID, fixture_window(), 2, 0, ("scoring", False, RUN_ID))
    ]
    statements = [sql for sql, _ in stack.db.executed]
    assert "service_versions" in statements[-3]
    assert stack.db.executed[-1][1] == ("done", True, RUN_ID)
    assert result.score == score_detections([], [], fixture_window(), NO_EXCLUSIONS)


def test_run_replay_scores_against_the_detections_the_service_reported_and_logs_them(stack, mlflow):
    fake_detector(stack).detections = 4

    run_replay(replay_request(), stack)

    assert [call[3] for call in fake_scorer(stack).calls] == [4]
    assert mlflow.metrics[f"{DETECTOR}.detections"] == 4


def test_run_replay_with_the_detector_reporting_the_run_in_error_fails_it_at_once(stack, mlflow):
    fake_detector(stack).changes = {"done": False, "error": "configuration: invented"}

    with pytest.raises(ServiceRunError, match="in error: configuration: invented$"):
        run_replay(replay_request(), stack)

    assert fake_scorer(stack).calls == []
    assert stack.db.executed[-1][1] == ("failed", True, RUN_ID)


def test_run_replay_with_a_scoring_failure_marks_the_run_failed_and_raises(stack, mlflow):
    fake_scorer(stack).fail = LookupError("invented scoring failure")

    with pytest.raises(LookupError, match="invented scoring failure"):
        run_replay(replay_request(), stack)

    assert statuses(stack) == ["published", "scoring", "failed"]
    assert stack.db.executed[-1][1] == ("failed", True, RUN_ID)
    assert mlflow.ended == "FAILED"


def test_run_replay_on_sigterm_during_the_score_marks_the_run_failed(stack, mlflow):
    fake_scorer(stack).on_score = sigterm

    with pytest.raises(replay.ReplayTerminated):
        run_replay(replay_request(), stack)

    assert stack.db.executed[-1][1] == ("failed", True, RUN_ID)
    assert mlflow.ended == "FAILED"


def test_run_replay_with_the_detector_failing_its_wait_is_not_scored(stack, mlflow):
    fake_detector(stack).changes = {"decode_errors": 4}

    with pytest.raises(ServiceRunError):
        run_replay(replay_request(), stack)

    assert fake_scorer(stack).calls == []
    # Not `scoring` before the wait accepted the service: it could still be writing.
    assert statuses(stack) == ["published", "failed"]


def test_run_replay_asks_the_detector_ready_before_the_reset_and_polls_after_the_close(
    stack, mlflow
):
    asked_at: list[list[str]] = []
    detector = fake_detector(stack)
    detector.on_status = lambda polls: asked_at.append(list(stack.producer.timeline))

    run_replay(replay_request(), stack)

    assert detector.urls[0] == f"{DETECTOR_URL}/ready"
    assert set(detector.urls[1:]) == {f"{DETECTOR_URL}/status"}
    assert asked_at[0][-2:] == ["send.replay_end", "flush"]


def test_run_replay_waits_while_the_detector_still_shows_the_previous_run(stack, mlflow):
    fake_detector(stack).stale_polls = 3

    result = run_replay(replay_request(), stack)

    assert result.status is RunStatus.DONE
    # One status for the ready check, then three stale ones and this run's.
    assert fake_detector(stack).urls.count(f"{DETECTOR_URL}/status") == 1 + 4


def test_run_replay_of_an_experiment_without_a_detector_ends_published(stack, mlflow):
    result = run_replay(replay_request(experiment=PUBLISH_ONLY), stack)

    assert result.status is RunStatus.PUBLISHED
    assert (result.replay_run_id, result.counts) == (RUN_ID, WINDOW_COUNTS)
    assert result.publish_seconds == mlflow.metrics["publish_seconds"]
    assert result.service_versions == {}
    assert result.score is None
    assert fake_scorer(stack).calls == []
    assert fake_detector(stack).urls == []
    assert stack.db.executed[-1][1] == ("published", False, RUN_ID)
    assert not any("service_versions" in sql for sql, _ in stack.db.executed)
    assert not any(name.startswith(DETECTOR) for name in mlflow.params | mlflow.metrics)


@pytest.mark.parametrize("request_of", [by_hand, lambda: replay_request(experiment=PUBLISH_ONLY)])
def test_run_replay_publish_only_never_passes_through_scoring(stack, mlflow, request_of):
    run_replay(request_of(), stack)

    assert statuses(stack) == ["published"]


def test_run_replay_with_the_detector_not_ready_touches_nothing(stack, mlflow):
    fake_detector(stack).ready = False

    with pytest.raises(ServiceNotReadyError, match=f"{DETECTOR} is under test but not ready"):
        run_replay(replay_request(), stack)

    assert stack.admin.calls == []
    assert stack.db.executed == []
    assert stack.producer.sent == []
    assert mlflow.experiment is None


def test_run_replay_with_the_detector_never_done_fails_at_the_requested_timeout(stack, mlflow):
    fake_detector(stack).stale_polls = 10**9

    with pytest.raises(ServiceWaitTimeout, match=r"within 7\.5 s\. Its status last showed: "):
        run_replay(replay_request(wait_timeout_s=7.5), stack)

    assert stack.db.executed[-1][1] == ("failed", True, RUN_ID)
    assert mlflow.ended == "FAILED"


def test_run_replay_with_the_detector_done_badly_marks_the_run_failed(stack, mlflow):
    fake_detector(stack).changes = {"decode_errors": 4}

    with pytest.raises(ServiceRunError, match="decode_errors is 4"):
        run_replay(replay_request(), stack)

    assert stack.db.executed[-1][1] == ("failed", True, RUN_ID)
    assert not any("service_versions" in sql for sql, _ in stack.db.executed)


def test_run_replay_holds_the_topic_lock_through_the_wait(stack, mlflow):
    held = []

    def try_lock(polls: int) -> None:
        try:
            with step_lock(replay.LOCK_STEP, TOPIC):
                held.append(False)
        except LockHeldError:
            held.append(True)

    fake_detector(stack).stale_polls = 2
    fake_detector(stack).on_status = try_lock
    run_replay(replay_request(), stack)

    assert held == [True, True, True]


def test_run_replay_on_sigterm_during_the_wait_marks_the_run_failed(stack, mlflow):
    def terminate_at_the_second_poll(polls: int) -> None:
        if polls == 2:
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)  # type: ignore[operator]

    fake_detector(stack).stale_polls = 5
    fake_detector(stack).on_status = terminate_at_the_second_poll

    with pytest.raises(replay.ReplayTerminated):
        run_replay(replay_request(), stack)

    assert stack.db.executed[-1][1] == ("failed", True, RUN_ID)
    assert mlflow.ended == "FAILED"


def test_run_replay_with_a_detector_built_on_another_schema_touches_nothing(stack, mlflow):
    fake_detector(stack).changes = {"schema_sha256": "0" * 64}

    with pytest.raises(ServiceNotReadyError, match="decodes with schema '0000"):
        run_replay(replay_request(), stack)

    assert fake_detector(stack).urls == [f"{DETECTOR_URL}/ready", f"{DETECTOR_URL}/status"]
    assert stack.admin.calls == []
    assert stack.db.executed == []
    assert mlflow.experiment is None


def test_run_replay_accepts_the_detector_only_at_the_offset_the_reset_returned(stack, mlflow):
    # The detector read a start message, but not the one this run's reset placed.
    fake_detector(stack).start_offset = TOPIC_HIGH - 1

    with pytest.raises(ServiceRunError, match=f"start_offset is {TOPIC_HIGH - 1}, the run's start"):
        run_replay(replay_request(), stack)

    assert stack.db.executed[-1][1] == ("failed", True, RUN_ID)


def test_run_replay_with_a_dirty_detector_build_tags_the_run_and_warns(stack, mlflow, monkeypatch):
    records = capture(monkeypatch, replay.logger)
    fake_detector(stack).changes = {"build_version": f"{VERSION}.dirty"}

    result = run_replay(replay_request(), stack)

    assert result.status is RunStatus.DONE
    assert mlflow.tags[f"{DETECTOR}.build_committed"] == "false"
    assert (
        f"{DETECTOR} {VERSION}.dirty is not a commit's build (uncommitted changes, or built "
        "without git): this run is not reproducible from a commit"
    ) in records


def test_run_replay_with_a_committed_detector_build_does_not_warn(stack, mlflow, monkeypatch):
    records = capture(monkeypatch, replay.logger)

    run_replay(replay_request(), stack)

    assert not any("not a commit's build" in record for record in records)


def sigterm() -> None:
    """What the installed handler does when SIGTERM arrives now."""
    handler = signal.getsignal(signal.SIGTERM)
    assert callable(handler), "no SIGTERM handler installed during the replay"
    handler(signal.SIGTERM, None)


@dataclass
class SignallingConnection(FakeConnection):
    """A SIGTERM arrives at the first statement starting with `starting`: right after it
    has executed, or just before (`before`), when it is not yet written."""

    starting: tuple[str, ...] = ()
    before: bool = False
    times: int = 1

    def execute(self, sql: str, params: tuple):  # noqa: ANN201 - FakeCursor
        due = self.times and " ".join(sql.split()).startswith(self.starting)
        if due and self.before:
            self.times -= 1
            sigterm()
        cursor = super().execute(sql, params)
        if due and not self.before:
            self.times -= 1
            sigterm()
        return cursor


def test_run_replay_on_sigterm_right_after_the_run_row_is_inserted_marks_it_failed(stack, mlflow):
    stack.db = SignallingConnection(starting=("INSERT INTO replay_run",))

    with pytest.raises(replay.ReplayTerminated):
        run_replay(replay_request(), stack)

    statements = [sql.split()[:3] for sql, _ in stack.db.executed]
    assert statements[-2:] == [["INSERT", "INTO", "replay_run"], ["UPDATE", "replay_run", "SET"]]
    assert stack.db.executed[-1][1] == ("failed", True, RUN_ID)
    assert stack.producer.sent == []
    assert mlflow.ended == "FAILED"


def test_run_replay_on_a_second_sigterm_while_failing_still_marks_the_run_failed(stack, mlflow):
    # The first SIGTERM stops the publication; the second arrives as the failure is about
    # to be written.
    stack.db = SignallingConnection(starting=("UPDATE replay_run SET status",), before=True)
    stack.producer.on_send = lambda sent: sigterm() if sent == 3 else None

    with pytest.raises(replay.ReplayTerminated):
        run_replay(replay_request(), stack)

    assert stack.db.executed[-1][1] == ("failed", True, RUN_ID)
    assert stack.db.times == 0  # the second SIGTERM did arrive


def test_run_replay_on_sigterm_during_the_reset_stops_before_any_run_row(stack, mlflow):
    stack.admin.delete_records = _signalling(stack.admin.delete_records)  # type: ignore[method-assign]

    with pytest.raises(replay.ReplayTerminated):
        run_replay(replay_request(), stack)

    assert not any("replay_run" in sql for sql, _ in stack.db.executed)
    assert mlflow.experiment is None


def _signalling(call: Callable) -> Callable:
    def signalled(*args: object, **kwargs: object) -> object:
        answer = call(*args, **kwargs)
        sigterm()
        return answer

    return signalled


def test_run_replay_on_sigterm_after_its_last_step_keeps_the_run_done_and_warns(
    stack, mlflow, monkeypatch
):
    records = capture(monkeypatch, replay.logger)
    mlflow.on_end = sigterm

    result = run_replay(replay_request(), stack)

    assert result.status is RunStatus.DONE
    assert stack.db.executed[-1][1] == ("done", True, RUN_ID)
    assert mlflow.ended == "FINISHED"
    assert (
        f"Signal {signal.SIGTERM.value} arrived after the last step it could stop: the run keeps "
        "its status"
    ) in records


def test_run_replay_restores_the_sigterm_handler_after_a_run(stack, mlflow):
    previous = signal.getsignal(signal.SIGTERM)

    run_replay(replay_request(), stack)

    assert signal.getsignal(signal.SIGTERM) is previous


def test_termination_outside_any_interruptible_block_only_records_the_signal():
    termination = replay._Termination()

    termination.handle(signal.SIGTERM, None)

    assert (termination.pending, termination.raised) == (signal.SIGTERM, False)


def test_termination_inside_a_block_raises_naming_the_signal():
    termination = replay._Termination()

    with (
        pytest.raises(replay.ReplayTerminated, match=r"^Signal 15 received: the replay stops$"),
        termination.interruptible(),
    ):
        termination.handle(signal.SIGTERM, None)

    assert termination.raised
    assert not termination.interruptible_now


def test_termination_pending_raises_at_the_start_of_the_next_block():
    termination = replay._Termination()
    termination.handle(signal.SIGTERM, None)
    entered = []

    with pytest.raises(replay.ReplayTerminated), termination.interruptible():
        entered.append(True)

    assert entered == []


def test_termination_raises_once_however_many_signals_follow():
    termination = replay._Termination()
    with pytest.raises(replay.ReplayTerminated), termination.interruptible():
        termination.handle(signal.SIGTERM, None)

    # A later block, and a SIGTERM inside it: the replay already stops, nothing raises.
    with termination.interruptible():
        termination.handle(signal.SIGTERM, None)
        termination.handle(signal.SIGTERM, None)

    assert termination.raised


def test_run_replay_to_be_scored_checks_its_window_before_touching_anything(stack, mlflow):
    run_replay(replay_request(), stack)

    assert fake_check(stack).checked == [(fixture_window(), 2, 0)]


def test_run_replay_with_a_window_cutting_a_detection_window_touches_nothing(stack, mlflow):
    fake_check(stack).fail = CutWindowError("Window [...) cuts 1 detection window(s)")

    with pytest.raises(CutWindowError, match="cuts 1 detection window"):
        run_replay(replay_request(), stack)

    assert stack.admin.calls == []
    assert stack.db.executed == []
    assert stack.producer.sent == []
    assert fake_detector(stack).urls == []
    assert mlflow.experiment is None


def test_run_replay_not_scored_does_not_check_its_window(stack, mlflow):
    run_replay(replay_request(experiment=PUBLISH_ONLY), stack)

    assert fake_check(stack).checked == []


def test_run_replay_of_a_scenario_logs_it_and_scores_against_its_expected_count(stack, mlflow):
    request = ReplayRequest(EXPERIMENT, fixture_window(), None, 60.0, fixture_scenario(3))

    run_replay(request, stack)

    assert {k: v for k, v in mlflow.params.items() if k.startswith("scenario")} == {
        "scenario": "2021-03-04-day",
        "scenario_kind": "day",
        "scenario_day": "2021-03-04",
        "scenario_role": "train",
        "scenario_expected_incidents": 3,
        "scenario_lead_shortened": "false",
    }
    assert [call[2] for call in fake_scorer(stack).calls] == [3]
    assert [call[1] for call in fake_check(stack).checked] == [3]


def test_run_replay_of_eval_days_granted_tags_the_run(stack, mlflow):
    request = dataclasses.replace(replay_request(), eval_days_scored=True)

    run_replay(request, stack)

    assert mlflow.tags["eval_days_scored"] == "true"


def test_run_replay_of_a_scenario_publishes_what_the_same_window_by_hand_does(stack, mlflow):
    run_replay(replay_request(experiment=PUBLISH_ONLY), stack)
    with_scenario = decoded(stack)
    stack.producer.sent.clear()

    run_replay(by_hand(), stack)

    assert decoded(stack) == with_scenario


def test_run_replay_by_hand_logs_no_scenario(stack, mlflow):
    run_replay(by_hand(), stack)

    assert not any(name.startswith("scenario") for name in mlflow.params)


def test_replay_request_with_a_scenario_of_another_window_raises():
    other = ReplayWindow(fixture_window().start, fixture_window().end + timedelta(minutes=1))

    with pytest.raises(ValueError, match="Scenario 2021-03-04-day is .* the request's window"):
        ReplayRequest(EXPERIMENT, other, None, 60.0, fixture_scenario())


def test_replay_request_of_an_experiment_under_test_without_a_scenario_raises_naming_it():
    with pytest.raises(
        ScoredRunWithoutScenarioError,
        match=r"^Experiment skeleton has a \[detector\] section: its run is scored, and a scored "
        r"run replays a scenario\. Pass --scenario NAME instead of --start and --end$",
    ):
        ReplayRequest(EXPERIMENT, fixture_window(), None)


def test_replay_request_of_an_experiment_under_test_is_scored_on_its_scenario():
    assert replay_request().scored == fixture_scenario()


@pytest.mark.parametrize("request_of", [by_hand, lambda: replay_request(experiment=PUBLISH_ONLY)])
def test_replay_request_publish_only_is_not_scored_with_or_without_a_scenario(request_of):
    assert request_of().scored is None


def test_run_replay_publish_only_of_a_scenario_logs_it_and_scores_nothing(stack, mlflow):
    result = run_replay(replay_request(experiment=PUBLISH_ONLY), stack)

    assert mlflow.params["scenario"] == "2021-03-04-day"
    assert (result.status, result.score) == (RunStatus.PUBLISHED, None)
    assert fake_check(stack).checked == fake_scorer(stack).calls == []
