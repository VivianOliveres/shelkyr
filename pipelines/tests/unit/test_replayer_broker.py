from concurrent.futures import Future
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
from confluent_kafka import KafkaError, KafkaException, TopicPartition
from replayer_bronze import RealClockForbidden, capture

from replayer import broker
from replayer.broker import (
    PRODUCER_SETTINGS,
    TOPIC_SETTINGS,
    DeliveryError,
    ReplayProducer,
    TopicResetError,
    advertised_brokers,
    register_schema,
    reset_topic,
)
from replayer.contract import SUBJECT, TOPIC, schema_text


@pytest.fixture(autouse=True)
def no_real_clock(monkeypatch):
    monkeypatch.setattr(broker, "time", RealClockForbidden())


def done(value: object = None) -> Future:
    future: Future = Future()
    future.set_result(value)
    return future


def failed(code: int) -> Future:
    future: Future = Future()
    future.set_exception(KafkaException(KafkaError(code, "invented")))
    return future


def bounded(timeout: float | None) -> None:
    """A client call without a positive timeout can block the replay forever."""
    assert isinstance(timeout, int | float) and timeout > 0, f"unbounded timeout {timeout!r}"


def topic_metadata(partitions: int, leader: int = 1) -> SimpleNamespace:
    return SimpleNamespace(
        error=None, partitions={p: SimpleNamespace(leader=leader) for p in range(partitions)}
    )


@dataclass
class FakeAdmin:
    """Shaped like confluent_kafka.admin.AdminClient for the calls the reset makes."""

    exists: bool = True
    # Create calls answered "already exists" (a deletion still in progress) before one succeeds.
    pending_deletes: int = 0
    partitions: int = 1
    latest_offset: int = 0
    calls: list[str] = field(default_factory=list)
    created: list = field(default_factory=list)
    # The topic is missing from the metadata for this many listings after its creation.
    unlisted_after_create: int = 0
    # Shared with other fakes, so a test can check the order of calls across clients.
    timeline: list[str] = field(default_factory=list)

    def _call(self, name: str) -> None:
        self.calls.append(name)
        self.timeline.append(f"admin.{name}")

    def list_topics(self, topic: str | None = None, timeout: float = -1) -> SimpleNamespace:
        bounded(timeout)
        listed = self.exists
        if self.exists and self.unlisted_after_create and self.created:
            self.unlisted_after_create -= 1
            listed = False
        topics = {TOPIC: topic_metadata(self.partitions)} if listed else {}
        brokers = {1: SimpleNamespace(host="localhost", port=29092)}
        return SimpleNamespace(topics=topics, brokers=brokers)

    def delete_topics(self, topics: list[str], operation_timeout: float) -> dict:
        bounded(operation_timeout)
        self._call("delete")
        self.exists = False
        return {name: done() for name in topics}

    def create_topics(self, topics: list, operation_timeout: float) -> dict:
        bounded(operation_timeout)
        self._call("create")
        if self.pending_deletes:
            self.pending_deletes -= 1
            return {t.topic: failed(KafkaError.TOPIC_ALREADY_EXISTS) for t in topics}
        self.created.extend(topics)
        self.exists = True
        return {t.topic: done() for t in topics}

    def list_offsets(self, requests: dict) -> dict:
        assert list(requests) == [TopicPartition(TOPIC, 0)]
        self._call("offsets")
        return {tp: done(SimpleNamespace(offset=self.latest_offset)) for tp in requests}


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def reset(admin: FakeAdmin, timeout_s: float = 10.0) -> None:
    clock = FakeClock()
    reset_topic(admin, timeout_s=timeout_s, monotonic=clock.monotonic, sleep=clock.sleep)


def test_reset_topic_with_existing_topic_deletes_then_creates_one_partition():
    admin = FakeAdmin(exists=True)

    reset(admin)

    assert admin.calls == ["delete", "create", "offsets"]
    (created,) = admin.created
    assert (created.topic, created.num_partitions) == (TOPIC, 1)
    assert created.config == TOPIC_SETTINGS


def test_topic_settings_keep_every_message_whatever_its_age():
    assert TOPIC_SETTINGS["retention.ms"] == "-1"
    assert TOPIC_SETTINGS["retention.bytes"] == "-1"


def test_reset_topic_without_topic_only_creates_it():
    admin = FakeAdmin(exists=False)

    reset(admin)

    assert admin.calls == ["create", "offsets"]


def test_reset_topic_while_deletion_is_pending_retries_the_creation():
    admin = FakeAdmin(exists=True, pending_deletes=2)

    reset(admin)

    assert admin.calls == ["delete", "create", "create", "create", "offsets"]


def test_reset_topic_with_deletion_never_ending_fails_at_the_deadline():
    admin = FakeAdmin(exists=True, pending_deletes=10_000)

    with pytest.raises(TopicResetError, match=r"still exists after 10"):
        reset(admin)


def test_reset_topic_with_no_time_left_tries_the_creation_once():
    admin = FakeAdmin(exists=True, pending_deletes=10_000)

    with pytest.raises(TopicResetError):
        reset(admin, timeout_s=0)

    assert admin.calls == ["delete", "create"]


def test_reset_topic_logs_the_deletion_and_the_creation(monkeypatch):
    records = capture(monkeypatch, broker.logger)

    reset(FakeAdmin(exists=True))

    assert records == [
        f"Reset: topic {TOPIC} deleted",
        f"Reset: topic {TOPIC} created, one empty partition",
    ]


def test_reset_topic_with_the_new_topic_not_yet_in_the_metadata_waits_for_it():
    admin = FakeAdmin(exists=True, unlisted_after_create=3)

    reset(admin)

    assert admin.calls == ["delete", "create", "offsets"]


def test_reset_topic_with_the_new_topic_never_in_the_metadata_fails_at_the_deadline():
    admin = FakeAdmin(exists=True, unlisted_after_create=10_000)

    with pytest.raises(TopicResetError, match="not in the cluster metadata"):
        reset(admin)


def test_reset_topic_with_another_creation_error_fails_at_once():
    admin = FakeAdmin(exists=False)
    admin.create_topics = lambda topics, operation_timeout: {  # type: ignore[method-assign]
        t.topic: failed(KafkaError.TOPIC_AUTHORIZATION_FAILED) for t in topics
    }

    with pytest.raises(KafkaException):
        reset(admin)


def test_reset_topic_with_messages_left_fails():
    admin = FakeAdmin(exists=True, latest_offset=3)

    with pytest.raises(TopicResetError, match="3 message"):
        reset(admin)


def test_reset_topic_with_several_partitions_fails():
    admin = FakeAdmin(exists=True, partitions=3)

    with pytest.raises(TopicResetError, match="3 partitions"):
        reset(admin)


def test_advertised_brokers_lists_host_and_port_of_each():
    assert advertised_brokers(FakeAdmin()) == [("localhost", 29092)]


def test_register_schema_registers_the_schema_file_under_the_topic_subject():
    registered = []
    registry = SimpleNamespace(
        register_schema=lambda subject, schema: registered.append((subject, schema)) or 42
    )

    assert register_schema(registry) == 42
    ((subject, schema),) = registered
    assert subject == SUBJECT == f"{TOPIC}-value"
    assert (schema.schema_type, schema.schema_str) == ("AVRO", schema_text())


class FakeProducer:
    """Shaped like confluent_kafka.Producer: delivery reports are served by poll and flush."""

    def __init__(self, settings: dict) -> None:
        self.settings = settings
        self.produced: list[tuple[str, bytes]] = []
        self.full_for = 0  # produce calls refused with BufferError before one is accepted
        self.polls: list[float] = []
        self.reports: list[KafkaError] = []  # errors served to on_delivery at the next poll
        self.remaining = 0

    def produce(self, topic: str, value: bytes) -> None:
        if self.full_for:
            self.full_for -= 1
            raise BufferError("Local: Queue full")
        self.produced.append((topic, value))

    def _serve(self) -> None:
        for error in self.reports:
            self.settings["on_delivery"](error, None)
        self.reports.clear()

    def poll(self, timeout: float) -> int:
        assert timeout is not None, "poll(None) blocks until a callback"
        self.polls.append(timeout)
        self._serve()
        return 0

    def flush(self, timeout: float) -> int:
        bounded(timeout)
        self._serve()
        return self.remaining


def producer() -> tuple[ReplayProducer, FakeProducer]:
    made: list[FakeProducer] = []
    wrapper = ReplayProducer(
        "127.0.0.1:29092", make=lambda s: made.append(FakeProducer(s)) or made[-1]
    )
    return wrapper, made[0]


def test_replay_producer_settings_make_an_ordered_idempotent_producer():
    _, fake = producer()

    assert fake.settings["bootstrap.servers"] == "127.0.0.1:29092"
    assert fake.settings["enable.idempotence"] is True
    assert fake.settings["acks"] == "all"
    assert PRODUCER_SETTINGS["max.in.flight.requests.per.connection"] <= 5
    assert fake.settings["delivery.report.only.error"] is True
    assert fake.settings["enable.gapless.guarantee"] is True


def test_producer_settings_are_accepted_by_librdkafka():
    from confluent_kafka import Producer

    Producer({"bootstrap.servers": "127.0.0.1:29092", **PRODUCER_SETTINGS})


def test_send_produces_the_value_to_the_replay_topic():
    wrapper, fake = producer()

    wrapper.send(b"one")
    wrapper.send(b"two")
    wrapper.flush()

    assert fake.produced == [(TOPIC, b"one"), (TOPIC, b"two")]


def test_send_with_full_queue_polls_then_retries_the_same_value():
    wrapper, fake = producer()
    fake.full_for = 2

    wrapper.send(b"one")

    assert fake.produced == [(TOPIC, b"one")]
    assert len(fake.polls) == 2


def test_send_after_a_delivery_error_raises_at_the_next_poll(monkeypatch):
    monkeypatch.setattr(broker, "_POLL_EVERY", 3)
    wrapper, fake = producer()
    fake.reports.append(KafkaError(KafkaError._MSG_TIMED_OUT, "invented"))
    wrapper.send(b"x")
    wrapper.send(b"x")

    with pytest.raises(DeliveryError, match="1 delivery error"):
        wrapper.send(b"x")


def test_send_with_queue_full_and_a_delivery_error_raises():
    wrapper, fake = producer()
    fake.full_for = 1
    fake.reports.append(KafkaError(KafkaError._MSG_TIMED_OUT, "invented"))

    with pytest.raises(DeliveryError):
        wrapper.send(b"x")


def test_flush_with_a_delivery_error_raises_naming_it():
    wrapper, fake = producer()
    wrapper.send(b"x")
    fake.reports.append(KafkaError(KafkaError._MSG_TIMED_OUT, "invented"))

    with pytest.raises(DeliveryError, match="_MSG_TIMED_OUT"):
        wrapper.flush()


def test_flush_with_messages_left_in_the_queue_raises():
    wrapper, fake = producer()
    fake.remaining = 4

    with pytest.raises(DeliveryError, match="4 message"):
        wrapper.flush()


def test_a_fatal_client_error_fails_the_next_flush():
    wrapper, fake = producer()

    fake.settings["error_cb"](KafkaError(KafkaError._FATAL, "invented", fatal=True))

    with pytest.raises(DeliveryError, match="_FATAL"):
        wrapper.flush()


def test_a_transient_client_error_does_not_fail_the_replay_and_is_logged(monkeypatch):
    records = capture(monkeypatch, broker.logger)
    wrapper, fake = producer()

    fake.settings["error_cb"](KafkaError(KafkaError._TRANSPORT, "invented"))

    wrapper.flush()
    assert records == ['Broker client: KafkaError{code=_TRANSPORT,val=-195,str="invented"}']


def test_send_polls_the_delivery_reports_once_every_poll_period(monkeypatch):
    monkeypatch.setattr(broker, "_POLL_EVERY", 3)
    wrapper, fake = producer()

    counts = []
    for _ in range(8):
        wrapper.send(b"x")
        counts.append(len(fake.polls))

    assert counts == [0, 0, 1, 1, 1, 2, 2, 2]
    assert fake.polls == [0, 0]
