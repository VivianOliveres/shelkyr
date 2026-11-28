"""The replay topic on the broker: its reset, its schema, and a producer that loses nothing.

Reset: a missing topic is created first, with `TOPIC_SETTINGS`. Then, before any deletion,
the topic must have one partition and those settings, as the broker reports them: the
topic is never recreated, so a setting changed by hand would otherwise stay (a retention
that expires a run's messages while a service reads them). The reset never alters a
setting; a mismatch stops it for the owner to fix. Then the records of the topic are
deleted up to its high watermark, and the topic is checked empty (low watermark == high
watermark). The topic itself is never deleted: a long-lived librdkafka consumer stalls
silently on a topic deleted and created again (`.claude/decisions/architecture.md`,
2026-11-28). So the topic keeps its id and its offsets keep growing across replays: a replay
starts at the offset the reset returns, never at 0. Emptying its own topic
(`contract.TOPIC`) is the replayer's sanctioned exception to "deleting is a hand-back"; the
endpoints are checked first (`isolation`).

Delivery: the producer is idempotent (acks from every in-sync replica, at most five
requests in flight, sequence numbers), so a retry never reorders or duplicates a message
in the partition. Any delivery error, or a message still queued after the final flush,
fails the replay.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from confluent_kafka import KafkaError, KafkaException, Producer, TopicPartition
from confluent_kafka.admin import ConfigResource, NewTopic, OffsetSpec, ResourceType
from confluent_kafka.schema_registry import Schema

from replayer.contract import SUBJECT, TOPIC, schema_text
from utils.logging import get_logger

logger = get_logger(__name__)

# A replay's messages carry 2021 available times but the broker stamps them at production;
# retention is off anyway, so no message of a run disappears while a service reads it. The
# next reset empties the topic. Created with these, and checked against them by every reset:
# the values are written as describe_configs returns them (strings), since they are compared
# exactly.
TOPIC_SETTINGS = {"retention.ms": "-1", "retention.bytes": "-1", "cleanup.policy": "delete"}
PRODUCER_SETTINGS: dict[str, Any] = {
    "enable.idempotence": True,
    "acks": "all",
    "max.in.flight.requests.per.connection": 5,
    "compression.type": "lz4",
    "linger.ms": 20,
    "batch.size": 1_000_000,
    # Only failures call back: a callback per delivered message would cost a Python call each.
    "delivery.report.only.error": True,
    # A batch failure that would leave a gap in the partition stops the producer (a fatal
    # error) instead of letting later messages through: a consumer then never reads past a
    # hole. librdkafka marks it experimental; a message.timeout.ms expiry is not covered,
    # and the flush before the end marker catches that one.
    "enable.gapless.guarantee": True,
}
# What a topic created a moment ago can still answer: its metadata has not reached every
# broker, or it has no leader yet.
_NOT_YET_PROPAGATED = frozenset({KafkaError.UNKNOWN_TOPIC_OR_PART, KafkaError.LEADER_NOT_AVAILABLE})
ADMIN_TIMEOUT_S = 10.0
RESET_TIMEOUT_S = 30.0
_RETRY_EVERY_S = 0.2
FLUSH_TIMEOUT_S = 120.0
# The delivery reports are served by poll(): often enough to fail fast, rarely enough to be free.
_POLL_EVERY = 1000
_QUEUE_FULL_WAIT_S = 0.05


class DeliveryError(RuntimeError):
    """A message of the replay may not be on the topic: the replay is not complete."""


class TopicResetError(RuntimeError):
    """The replay topic could not be brought back to one empty partition."""


def advertised_brokers(admin: Any) -> list[tuple[str, int]]:
    brokers = admin.list_topics(timeout=ADMIN_TIMEOUT_S).brokers.values()
    return [(broker.host, broker.port) for broker in brokers]


def register_schema(registry: Any) -> int:
    """Register the schema file under the topic's subject; the id of an unchanged schema is
    the one it already has."""
    return registry.register_schema(
        SUBJECT,
        Schema(schema_text(), "AVRO"),  # pragma: no mutate - AVRO is the default type
    )


def reset_topic(
    admin: Any,
    *,
    timeout_s: float = RESET_TIMEOUT_S,
    monotonic: Callable[[], float] | None = None,
    sleep: Callable[[float], None] | None = None,
) -> int:
    """Create the replay topic if missing, check its partition count and its settings, delete
    its records, check it empty. Returns its high watermark: the offset of the next message
    published."""
    # The clock is looked up at the call, not at the definition: a test can replace it.
    monotonic = monotonic or time.monotonic
    deadline = _Deadline(monotonic() + timeout_s, monotonic, sleep or time.sleep)
    if TOPIC not in admin.list_topics(timeout=ADMIN_TIMEOUT_S).topics:
        _create(admin)
    _require_one_partition(_metadata(admin, deadline, timeout_s))
    _require_settings(_settings(admin, deadline, timeout_s))
    partition = TopicPartition(TOPIC, 0)
    high = _offset(admin, partition, OffsetSpec.latest())
    deleted = admin.delete_records(
        [TopicPartition(TOPIC, 0, high)],
        request_timeout=ADMIN_TIMEOUT_S,
        operation_timeout=ADMIN_TIMEOUT_S,
    )
    for future in deleted.values():
        future.result()
    low = _offset(admin, partition, OffsetSpec.earliest())
    high = _offset(admin, partition, OffsetSpec.latest())
    if low != high:
        raise TopicResetError(
            f"Topic {TOPIC} holds {high - low} message(s), offsets {low} to {high}, after its "
            "reset. Expected none"  # pragma: no mutate - error wording
        )
    logger.info(
        "Reset: topic %s emptied, one partition, next offset %d",  # pragma: no mutate - log wording
        TOPIC,
        high,
    )
    return high


@dataclass(frozen=True)
class _Deadline:
    at: float
    monotonic: Callable[[], float]
    sleep: Callable[[float], None]

    def wait_or_raise(self, message: str) -> None:
        """Sleep before the next try, or raise TopicResetError once the deadline is reached."""
        if self.monotonic() >= self.at:
            raise TopicResetError(message)
        self.sleep(_RETRY_EVERY_S)


def _create(admin: Any) -> None:
    new = NewTopic(TOPIC, num_partitions=1, config=TOPIC_SETTINGS)
    try:
        admin.create_topics([new], operation_timeout=ADMIN_TIMEOUT_S)[TOPIC].result()
    except KafkaException as error:
        # Created by another client since the listing: it is checked like an existing one.
        if error.args[0].code() != KafkaError.TOPIC_ALREADY_EXISTS:
            raise
        return
    logger.info(
        "Reset: topic %s created",  # pragma: no mutate - log wording
        TOPIC,
    )


def _transient(error: KafkaError) -> bool:
    return error.code() in _NOT_YET_PROPAGATED or error.retriable()


def _metadata(admin: Any, deadline: _Deadline, timeout_s: float) -> Any:
    """The topic's metadata, once listed without an error. A new topic reaches the client's
    metadata a little after its creation, and may first be listed without a leader; any
    other error is not waited for. A topic listed with an error has no partitions to count."""
    while True:
        metadata = admin.list_topics(timeout=ADMIN_TIMEOUT_S).topics.get(TOPIC)
        if metadata is not None and metadata.error is None:
            return metadata
        if metadata is not None and not _transient(metadata.error):
            raise TopicResetError(
                f"Topic {TOPIC} is listed with the error {metadata.error}, nothing was deleted"
            )
        state = (
            "not in the cluster metadata" if metadata is None else f"listed with {metadata.error}"
        )
        deadline.wait_or_raise(
            f"Topic {TOPIC} is still {state} after {timeout_s}s, nothing was deleted. "
            "Expected it listed without an error"  # pragma: no mutate - error wording
        )


def _settings(admin: Any, deadline: _Deadline, timeout_s: float) -> dict[str, str | None]:
    """The topic's settings as the broker reports them. Right after its creation a broker
    can still answer that it does not know the topic: that answer is retried."""
    resource = ConfigResource(ResourceType.TOPIC, TOPIC)
    while True:
        (described,) = admin.describe_configs([resource], request_timeout=ADMIN_TIMEOUT_S).values()
        try:
            return {name: entry.value for name, entry in described.result().items()}
        except KafkaException as error:
            if not _transient(error.args[0]):
                raise
            deadline.wait_or_raise(
                f"Topic {TOPIC}: its settings are still unreadable after {timeout_s}s "
                f"({error.args[0]}), nothing was deleted"
            )


def _require_one_partition(metadata: Any) -> None:
    """Checked before any deletion. The replayer never deletes the topic: one with another
    partition count is deleted by hand, by the owner."""
    if len(metadata.partitions) != 1:
        raise TopicResetError(
            f"Topic {TOPIC} has {len(metadata.partitions)} partitions, nothing was deleted. "
            "Expected 1: the stream's order is one partition's"  # pragma: no mutate - error wording
        )


def _require_settings(found: dict[str, str | None]) -> None:
    """Checked before any deletion, on a topic the reset just created too (another client may
    have created it first). Only the keys of TOPIC_SETTINGS are compared: the broker reports
    every other setting as well, Redpanda's own included."""
    differing = [
        f"{name}={found.get(name, '(not reported)')} (expected {expected})"
        for name, expected in TOPIC_SETTINGS.items()
        if found.get(name) != expected
    ]
    if differing:
        raise TopicResetError(
            f"Topic {TOPIC} has {', '.join(differing)}, nothing was deleted. "
            "Fix the topic by hand: the reset never alters it"  # pragma: no mutate - error wording
        )


def _offset(admin: Any, partition: TopicPartition, spec: Any) -> int:
    """`spec`: `OffsetSpec.earliest()` or `OffsetSpec.latest()`."""
    answer = admin.list_offsets({partition: spec}, request_timeout=ADMIN_TIMEOUT_S)
    return answer[partition].result().offset


class ReplayProducer:
    """Sends values to the replay topic and fails on the first sign of a lost message."""

    def __init__(self, bootstrap_servers: str, make: Callable[[dict], Any] = Producer) -> None:
        self._errors: list[str] = []
        self._unpolled = 0
        self._producer = make(
            {
                "bootstrap.servers": bootstrap_servers,
                **PRODUCER_SETTINGS,
                "on_delivery": self._on_delivery,
                "error_cb": self._on_error,
            }
        )

    def _on_delivery(self, error: KafkaError | None, _message: object) -> None:
        if error is not None:
            self._errors.append(str(error))

    def _on_error(self, error: KafkaError) -> None:
        if error.fatal():
            self._errors.append(str(error))
        else:  # librdkafka retries a transient error itself, until message.timeout.ms
            logger.warning(
                "Broker client: %s",  # pragma: no mutate - log wording
                error,
            )

    def _raise_if_failed(self) -> None:
        if self._errors:
            raise DeliveryError(
                f"{len(self._errors)} delivery error(s), the first: {self._errors[0]}. "
                "The replay is incomplete"  # pragma: no mutate - error wording
            )

    def send(self, value: bytes) -> None:
        while True:
            try:
                self._producer.produce(TOPIC, value=value)
                break
            except BufferError:  # the local queue is full: let it drain, then retry
                self._producer.poll(_QUEUE_FULL_WAIT_S)
                self._raise_if_failed()
        self._unpolled += 1
        if self._unpolled >= _POLL_EVERY:
            self._unpolled = 0
            self._producer.poll(0)
            self._raise_if_failed()

    def flush(self, timeout_s: float = FLUSH_TIMEOUT_S) -> None:
        """Wait for every queued message; raise unless all of them are on the topic."""
        remaining = self._producer.flush(timeout_s)
        self._raise_if_failed()
        if remaining:
            raise DeliveryError(
                f"{remaining} message(s) still queued after {timeout_s}s of flush. "
                "The replay is incomplete"  # pragma: no mutate - error wording
            )
