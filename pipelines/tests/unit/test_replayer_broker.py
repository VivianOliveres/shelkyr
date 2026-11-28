from concurrent.futures import Future
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
from confluent_kafka import OFFSET_END, KafkaError, KafkaException, TopicPartition
from confluent_kafka.admin import ConfigEntry, ConfigSource, OffsetSpec, ResourceType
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


# What Redpanda's describe_configs reported on 2026-11-28, abridged: every value a string, and
# entries the replayer never sets (Redpanda's own included). A topic created without settings
# gets the broker's defaults, a retention of 7 days among them.
BROKER_DEFAULTS = {
    "cleanup.policy": "delete",
    "retention.ms": "604800000",
    "retention.bytes": "-1",
    "segment.bytes": "134217728",
    "message.timestamp.type": "CreateTime",
    "redpanda.remote.read": "false",
    "retention.local.target.ms": "86400000",
}
# The replay topic as the replayer created it, as reported on the same day.
REPLAY_TOPIC_REPORTED = BROKER_DEFAULTS | {"retention.ms": "-1"}


def topic_metadata(partitions: int, leader: int = 1) -> SimpleNamespace:
    return SimpleNamespace(
        error=None, partitions={p: SimpleNamespace(leader=leader) for p in range(partitions)}
    )


@dataclass
class FakeAdmin:
    """Shaped like confluent_kafka.admin.AdminClient for the calls the reset makes.

    The partition holds the offsets [low, high): a reset deletes records, never the topic,
    so offsets keep growing across replays.
    """

    exists: bool = True
    partitions: int = 1
    low: int = 0
    high: int = 0
    # Records the broker keeps whatever the request: a deletion that did not take effect.
    undeletable: int = 0
    calls: list[str] = field(default_factory=list)
    created: list = field(default_factory=list)
    deleted_before: list[int] = field(default_factory=list)
    # The topic is missing from the metadata for this many listings after its creation.
    unlisted_after_create: int = 0
    # Shared with other fakes, so a test can check the order of calls across clients.
    timeline: list[str] = field(default_factory=list)
    # The topic's settings as describe_configs reports them.
    settings: dict[str, str] = field(default_factory=lambda: dict(REPLAY_TOPIC_REPORTED))
    # The topic is listed with these errors, and no partition, one listing each, first.
    listing_errors: list[int] = field(default_factory=list)
    # describe_configs fails with these error codes, one call each, before it answers.
    describe_errors: list[int] = field(default_factory=list)

    def _call(self, name: str) -> None:
        self.calls.append(name)
        self.timeline.append(f"admin.{name}")

    def append(self, count: int) -> None:
        """Messages published since the last reset."""
        self.high += count

    def list_topics(self, topic: str | None = None, timeout: float = -1) -> SimpleNamespace:
        bounded(timeout)
        listed = self.exists
        if self.exists and self.unlisted_after_create and self.created:
            self.unlisted_after_create -= 1
            listed = False
        topics = {TOPIC: topic_metadata(self.partitions)} if listed else {}
        if listed and self.listing_errors:
            # As librdkafka lists a topic with an error: the error, and no partition.
            error = KafkaError(self.listing_errors.pop(0))
            topics = {TOPIC: SimpleNamespace(error=error, partitions={})}
        brokers = {1: SimpleNamespace(host="localhost", port=29092)}
        return SimpleNamespace(topics=topics, brokers=brokers)

    def delete_topics(self, topics: list[str], operation_timeout: float = -1) -> dict:
        raise AssertionError("the reset deleted the topic: a long-lived consumer would stall")

    def create_topics(self, topics: list, operation_timeout: float) -> dict:
        bounded(operation_timeout)
        self._call("create")
        if self.exists:
            return {t.topic: failed(KafkaError.TOPIC_ALREADY_EXISTS) for t in topics}
        self.created.extend(topics)
        self.exists = True
        (topic,) = topics
        self.settings = BROKER_DEFAULTS | topic.config
        return {t.topic: done() for t in topics}

    def describe_configs(self, resources: list, request_timeout: float) -> dict:
        bounded(request_timeout)
        self._call("describe")
        (resource,) = resources
        assert (resource.restype, resource.name) == (ResourceType.TOPIC, TOPIC)
        if self.describe_errors:
            return {resource: failed(self.describe_errors.pop(0))}
        entries = {
            name: ConfigEntry(name, value, source=ConfigSource.DYNAMIC_TOPIC_CONFIG)
            for name, value in self.settings.items()
        }
        return {resource: done(entries)}

    def alter_configs(self, resources: list, **_: object) -> dict:
        raise AssertionError("the reset altered the topic's settings: that is the owner's call")

    def incremental_alter_configs(self, resources: list, **_: object) -> dict:
        raise AssertionError("the reset altered the topic's settings: that is the owner's call")

    def delete_records(
        self, partitions: list, request_timeout: float, operation_timeout: float
    ) -> dict:
        bounded(request_timeout)
        bounded(operation_timeout)
        self._call("delete_records")
        (partition,) = partitions
        assert (partition.topic, partition.partition) == (TOPIC, 0)
        before = self.high if partition.offset == OFFSET_END else partition.offset
        self.deleted_before.append(before)
        self.low = max(self.low, min(before, self.high - self.undeletable))
        return {partition: done(SimpleNamespace(low_watermark=self.low))}

    def list_offsets(self, requests: dict, request_timeout: float) -> dict:
        bounded(request_timeout)
        ((partition, spec),) = requests.items()
        assert partition == TopicPartition(TOPIC, 0)
        earliest = isinstance(spec, type(OffsetSpec.earliest()))
        assert earliest or isinstance(spec, type(OffsetSpec.latest())), spec
        self._call("earliest" if earliest else "latest")
        offset = self.low if earliest else self.high
        return {partition: done(SimpleNamespace(offset=offset))}


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def reset(admin: FakeAdmin, timeout_s: float = 10.0) -> int:
    clock = FakeClock()
    return reset_topic(admin, timeout_s=timeout_s, monotonic=clock.monotonic, sleep=clock.sleep)


def test_reset_topic_with_messages_deletes_the_records_up_to_the_high_watermark():
    admin = FakeAdmin(exists=True, low=120, high=1_181_023)

    reset(admin)

    assert admin.calls == ["describe", "latest", "delete_records", "earliest", "latest"]
    assert admin.deleted_before == [1_181_023]
    assert (admin.low, admin.high) == (1_181_023, 1_181_023)
    assert admin.created == []


def test_reset_topic_returns_the_offset_the_next_replay_starts_at():
    assert reset(FakeAdmin(exists=True, low=0, high=74_247)) == 74_247


def test_reset_topic_twice_keeps_the_offsets_growing():
    admin = FakeAdmin(exists=True, low=0, high=10)
    first = reset(admin)
    admin.append(25)

    second = reset(admin)

    assert (first, second) == (10, 35)
    assert admin.deleted_before == [10, 35]


def test_topic_settings_keep_every_message_whatever_its_age():
    assert TOPIC_SETTINGS["retention.ms"] == "-1"
    assert TOPIC_SETTINGS["retention.bytes"] == "-1"


def test_reset_topic_without_topic_creates_it_with_one_partition_and_the_settings():
    admin = FakeAdmin(exists=False)

    assert reset(admin) == 0

    assert admin.calls == ["create", "describe", "latest", "delete_records", "earliest", "latest"]
    (created,) = admin.created
    assert (created.topic, created.num_partitions) == (TOPIC, 1)
    assert created.config == TOPIC_SETTINGS


def test_reset_topic_created_by_another_client_since_the_listing_uses_it():
    admin = FakeAdmin(exists=True, high=4)
    listed = admin.list_topics
    admin.list_topics = lambda timeout: (  # type: ignore[method-assign]
        SimpleNamespace(topics={}, brokers={}) if not admin.calls else listed(timeout=timeout)
    )

    assert reset(admin) == 4

    assert admin.calls == ["create", "describe", "latest", "delete_records", "earliest", "latest"]


def test_reset_topic_logs_the_offset_the_topic_is_emptied_to(monkeypatch):
    records = capture(monkeypatch, broker.logger)

    reset(FakeAdmin(exists=True, low=3, high=40))

    assert records == [f"Reset: topic {TOPIC} emptied, one partition, next offset 40"]


def test_reset_topic_logs_the_creation_of_a_missing_topic(monkeypatch):
    records = capture(monkeypatch, broker.logger)

    reset(FakeAdmin(exists=False))

    assert records == [
        f"Reset: topic {TOPIC} created",
        f"Reset: topic {TOPIC} emptied, one partition, next offset 0",
    ]


def test_reset_topic_with_the_new_topic_not_yet_in_the_metadata_waits_for_it():
    admin = FakeAdmin(exists=False, unlisted_after_create=3)

    reset(admin)

    assert admin.calls == ["create", "describe", "latest", "delete_records", "earliest", "latest"]


def test_reset_topic_with_the_new_topic_never_in_the_metadata_fails_at_the_deadline():
    admin = FakeAdmin(exists=False, unlisted_after_create=10_000)

    with pytest.raises(
        TopicResetError, match="still not in the cluster metadata after 10.0s, nothing was deleted"
    ):
        reset(admin)

    assert "delete_records" not in admin.calls


def test_reset_topic_with_no_time_left_lists_the_metadata_once():
    admin = FakeAdmin(exists=False, unlisted_after_create=10_000)

    with pytest.raises(TopicResetError):
        reset(admin, timeout_s=0)

    assert admin.unlisted_after_create == 10_000 - 1


def test_reset_topic_with_another_creation_error_fails_at_once():
    admin = FakeAdmin(exists=False)
    admin.create_topics = lambda topics, operation_timeout: {  # type: ignore[method-assign]
        t.topic: failed(KafkaError.TOPIC_AUTHORIZATION_FAILED) for t in topics
    }

    with pytest.raises(KafkaException):
        reset(admin)


def test_reset_topic_with_a_failed_deletion_raises():
    admin = FakeAdmin(exists=True, high=9)
    admin.delete_records = lambda partitions, request_timeout, operation_timeout: {  # type: ignore[method-assign]
        partitions[0]: failed(KafkaError.POLICY_VIOLATION)
    }

    with pytest.raises(KafkaException):
        reset(admin)


def test_reset_topic_with_records_left_after_the_deletion_fails_naming_the_offsets():
    admin = FakeAdmin(exists=True, low=0, high=12, undeletable=3)

    with pytest.raises(TopicResetError, match=r"holds 3 message\(s\), offsets 9 to 12,"):
        reset(admin)


def test_reset_topic_with_several_partitions_fails_before_deleting_anything():
    admin = FakeAdmin(exists=True, partitions=3, high=50)

    with pytest.raises(TopicResetError, match="3 partitions"):
        reset(admin)

    assert "delete_records" not in admin.calls
    assert admin.low == 0


def test_reset_topic_with_the_settings_it_is_created_with_and_broker_entries_succeeds():
    # The broker reports many settings the replayer never sets: only its own are compared.
    admin = FakeAdmin(exists=True, high=7)
    assert set(admin.settings) > set(TOPIC_SETTINGS)

    assert reset(admin) == 7


def test_reset_topic_created_by_hand_with_the_default_retention_fails_before_deleting_anything():
    admin = FakeAdmin(exists=True, high=50, settings=dict(BROKER_DEFAULTS))

    with pytest.raises(
        TopicResetError,
        match=r"^Topic shelkyr\.replay has retention\.ms=604800000 \(expected -1\),",
    ):
        reset(admin)

    assert admin.calls == ["describe"]
    assert admin.low == 0


def test_reset_topic_with_several_settings_changed_names_each_and_only_those():
    settings = REPLAY_TOPIC_REPORTED | {
        "retention.bytes": "1073741824",
        "cleanup.policy": "compact",
    }
    admin = FakeAdmin(exists=True, high=50, settings=settings)

    with pytest.raises(TopicResetError) as raised:
        reset(admin)

    message = str(raised.value)
    # In the order of TOPIC_SETTINGS.
    assert (
        "has retention.bytes=1073741824 (expected -1), cleanup.policy=compact (expected delete),"
        in (message)
    )
    assert "retention.ms" not in message
    assert "nothing was deleted" in message
    assert "delete_records" not in admin.calls


def test_reset_topic_with_a_setting_the_broker_does_not_report_fails_naming_it():
    settings = {k: v for k, v in REPLAY_TOPIC_REPORTED.items() if k != "cleanup.policy"}
    admin = FakeAdmin(exists=True, high=5, settings=settings)

    with pytest.raises(
        TopicResetError, match=r"cleanup\.policy=\(not reported\) \(expected delete\)"
    ):
        reset(admin)

    assert "delete_records" not in admin.calls


def test_reset_topic_created_without_the_settings_fails():
    # The check runs on a topic the reset created too: the broker, or another client between
    # the listing and the creation, may have left other settings.
    admin = FakeAdmin(exists=False)
    admin.create_topics = lambda topics, operation_timeout: (  # type: ignore[method-assign]
        setattr(admin, "exists", True),
        setattr(admin, "settings", dict(BROKER_DEFAULTS)),
        {t.topic: done() for t in topics},
    )[-1]

    with pytest.raises(TopicResetError, match=r"retention\.ms=604800000 \(expected -1\)"):
        reset(admin)


@pytest.mark.parametrize(
    "code", [KafkaError.LEADER_NOT_AVAILABLE, KafkaError.UNKNOWN_TOPIC_OR_PART]
)
def test_reset_topic_listed_with_a_transient_error_waits_for_it_to_clear(code):
    # A topic listed with an error has no partitions: counted, it would read as 0 of them.
    admin = FakeAdmin(exists=True, high=4, listing_errors=[code] * 3)

    assert reset(admin) == 4

    assert admin.calls == ["describe", "latest", "delete_records", "earliest", "latest"]


def test_reset_topic_listed_with_a_transient_error_until_the_deadline_fails_naming_it():
    admin = FakeAdmin(exists=True, high=4, listing_errors=[KafkaError.LEADER_NOT_AVAILABLE] * 10**4)

    with pytest.raises(
        TopicResetError,
        match=r"still listed with .*LEADER_NOT_AVAILABLE.* after 10\.0s, nothing was deleted",
    ):
        reset(admin)

    assert admin.calls == []


def test_reset_topic_listed_with_another_error_fails_at_once_naming_it():
    admin = FakeAdmin(
        exists=True, high=4, listing_errors=[KafkaError.TOPIC_AUTHORIZATION_FAILED] * 2
    )
    clock = FakeClock()

    with pytest.raises(
        TopicResetError,
        match=r"is listed with the error .*TOPIC_AUTHORIZATION_FAILED.*, nothing was deleted$",
    ):
        reset_topic(admin, timeout_s=10.0, monotonic=clock.monotonic, sleep=clock.sleep)

    assert clock.now == 0.0
    assert admin.calls == []


def test_reset_topic_just_created_with_its_settings_not_yet_readable_retries_them():
    admin = FakeAdmin(exists=False, describe_errors=[KafkaError.UNKNOWN_TOPIC_OR_PART] * 3)

    assert reset(admin) == 0

    describes = ["describe"] * 4
    assert admin.calls == ["create", *describes, "latest", "delete_records", "earliest", "latest"]


def test_reset_topic_with_its_settings_unreadable_until_the_deadline_fails_naming_why():
    admin = FakeAdmin(
        exists=True, high=4, describe_errors=[KafkaError.UNKNOWN_TOPIC_OR_PART] * 10**4
    )

    with pytest.raises(
        TopicResetError,
        match=r"settings are still unreadable after 10\.0s \(.*UNKNOWN_TOPIC_OR_PART.*\), nothing",
    ):
        reset(admin)

    assert "delete_records" not in admin.calls


def test_reset_topic_with_its_settings_refused_otherwise_raises_at_once():
    admin = FakeAdmin(exists=True, high=4, describe_errors=[KafkaError.TOPIC_AUTHORIZATION_FAILED])
    clock = FakeClock()

    with pytest.raises(KafkaException):
        reset_topic(admin, timeout_s=10.0, monotonic=clock.monotonic, sleep=clock.sleep)

    assert clock.now == 0.0
    assert admin.calls == ["describe"]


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
