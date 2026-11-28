import signal
from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
from replayer_bronze import WINDOW_COUNTS, InstantClock, at, capture, fixture_window, write_window
from test_replayer_broker import FakeAdmin
from test_replayer_run_registry import EXPERIMENT, FakeConnection

from config import get_config
from replayer import broker, publish, replay
from replayer.broker import DeliveryError
from replayer.contract import SIGNALS, TOPIC, decode
from replayer.replay import MLFLOW_EXPERIMENT, ReplayRequest, Stack, run_replay
from replayer.run_registry import ExperimentConflictError
from replayer.window import ReplayWindow
from storage.frames import ControlTotalError
from storage.locks import LockHeldError, step_lock
from storage.s3_client import MissingPartitionError, S3Client

RUN_ID = "f" * 32
SCHEMA_ID = 9


class FakeRun:
    def __init__(self, mlflow: "FakeMlflow") -> None:
        self.mlflow = mlflow
        self.info = SimpleNamespace(run_id=RUN_ID)

    def __enter__(self) -> "FakeRun":
        return self

    def __exit__(self, kind: type | None, *_: object) -> None:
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


@pytest.fixture
def mlflow(monkeypatch) -> FakeMlflow:
    fake = FakeMlflow()
    monkeypatch.setattr(replay, "mlflow", fake)
    monkeypatch.setattr(replay, "log_run_provenance", fake.log_provenance)
    return fake


@pytest.fixture(autouse=True)
def instant_clocks(monkeypatch):
    """The reset's retries and the pacer never wait for real, whatever a mutant does."""
    monkeypatch.setattr(broker, "time", InstantClock())
    monkeypatch.setattr(publish, "time", InstantClock())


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
    return Stack(
        s3=write_window(S3Client.for_directory(tmp_path / "lake")),
        admin=FakeAdmin(exists=True, timeline=timeline),
        registry=registry,
        producer=FakeProducer(timeline=timeline),
        db=FakeConnection(),
    )


def replay_request(speed: float | None = None) -> ReplayRequest:
    return ReplayRequest(experiment=EXPERIMENT, window=fixture_window(), speed=speed)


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
    assert messages[0]["fields"]["window_end"] == fixture_window().end_ms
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


def test_run_replay_resets_the_topic_before_publishing(stack, mlflow):
    run_replay(replay_request(), stack)

    timeline = stack.producer.timeline
    assert timeline[:4] == ["admin.delete", "admin.create", "admin.offsets", "send.replay_start"]
    assert stack.admin.created[0].topic == TOPIC


def test_run_replay_confirms_every_row_delivered_before_sending_the_end(stack, mlflow):
    run_replay(replay_request(), stack)

    timeline = stack.producer.timeline
    assert timeline[-3:] == ["flush", "send.replay_end", "flush"]
    assert timeline.count("flush") == 2


def test_run_replay_writes_the_experiment_then_the_run_then_its_status(stack, mlflow):
    run_replay(replay_request(), stack)

    statements = [sql.split()[0:3] for sql, _ in stack.db.executed]
    assert statements == [
        ["SELECT", "name,", "config"],
        ["INSERT", "INTO", "experiment"],
        ["INSERT", "INTO", "replay_run"],
        ["UPDATE", "replay_run", "SET"],
    ]
    assert stack.db.executed[2][1][0] == RUN_ID
    assert stack.db.executed[3][1] == ("published", False, RUN_ID)


def test_run_replay_logs_the_run_to_mlflow(stack, mlflow):
    run_replay(replay_request(), stack)

    assert mlflow.experiment == MLFLOW_EXPERIMENT
    assert mlflow.tags == {"experiment_id": EXPERIMENT.experiment_id, "experiment_name": "skeleton"}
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
        f"Replay run {RUN_ID} published: {WINDOW_COUNTS} in "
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
        run_replay(ReplayRequest(EXPERIMENT, window, None), stack)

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
