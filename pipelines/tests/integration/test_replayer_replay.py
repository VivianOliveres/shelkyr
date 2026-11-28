"""Two replays of three real minutes of bronze, read back from the topic.

Needs `just up`, the environment of `infra-local/.env` (`just test-integration` loads it)
and `bronze/Bank/` written. The tests use their own experiment (a file under a temporary
directory, with a unique name) and remove what they created: their MLflow runs, their
`replay_run` rows and their `experiment` row. The experiment has no `[detector]` section, so
the replays wait for no service. The replay topic is left holding the second replay; the
next replay resets it.
"""

import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import mlflow
import psycopg
import pytest
from confluent_kafka import OFFSET_BEGINNING, Consumer, TopicCollection, TopicPartition
from confluent_kafka.admin import AdminClient
from confluent_kafka.schema_registry import SchemaRegistryClient
from confluent_kafka.schema_registry.avro import AvroDeserializer
from confluent_kafka.serialization import MessageField, SerializationContext
from replayer_stack import bronze_counts, checked_config, remove_created

from config import Config
from replayer.__main__ import replay
from replayer.contract import NAMESPACE, SIGNALS, TOPIC
from replayer.experiment import load_experiment
from replayer.replay import ReplayRequest, ReplayResult
from replayer.window import ReplayWindow, parse_instant
from storage.datasets import get_spec

pytestmark = pytest.mark.integration

# A busy minute range of 2021-03-04: every signal has rows in it.
WINDOW = ReplayWindow(
    parse_instant("2021-03-04T10:00:00+08:00"), parse_instant("2021-03-04T10:03:00+08:00")
)
KIND = {
    f"{NAMESPACE}.{name}": kind
    for kind, name in {
        "metric_app": "MetricApp",
        "metric_container": "MetricContainer",
        "log_service": "LogService",
        "trace_span": "TraceSpan",
        "replay_start": "ReplayStart",
        "replay_end": "ReplayEnd",
    }.items()
}
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


@pytest.fixture(scope="module")
def config() -> Config:
    return checked_config()


def _ms(moment: datetime) -> int:
    return (moment - EPOCH) // timedelta(milliseconds=1)


def topic_id(config: Config) -> str:
    admin = AdminClient({"bootstrap.servers": config.kafka_bootstrap_servers})
    described = admin.describe_topics(TopicCollection([TOPIC]), request_timeout=10)
    return str(described[TOPIC].result().topic_id)


@dataclass(frozen=True)
class TopicContent:
    first_offset: int  # the low watermark: offsets never restart at 0
    messages: list[dict]


def read_topic(config: Config) -> TopicContent:
    """Every message of the replay topic, decoded through the schema registry."""
    registry = SchemaRegistryClient({"url": config.schema_registry_url})
    deserialize = AvroDeserializer(registry, return_record_name=True)
    context = SerializationContext(TOPIC, MessageField.VALUE)
    consumer = Consumer(
        {
            "bootstrap.servers": config.kafka_bootstrap_servers,
            "group.id": f"itest-{uuid.uuid4().hex}",  # never joined: assign() and no commit
            "enable.auto.commit": False,
        }
    )
    try:
        partition = TopicPartition(TOPIC, 0, OFFSET_BEGINNING)
        consumer.assign([partition])
        low, high = consumer.get_watermark_offsets(partition, timeout=10)
        messages: list[dict] = []
        while len(messages) < high - low:
            message = consumer.poll(10)
            assert message is not None, f"topic read stopped at {len(messages)} of {high - low}"
            assert message.error() is None, message.error()
            assert message.offset() == low + len(messages)
            body = deserialize(message.value(), context)
            record, fields = body.pop("payload")
            messages.append(
                body
                | {
                    "event_time": _ms(body["event_time"]),
                    "available_time": _ms(body["available_time"]),
                    "kind": KIND[record],
                    "fields": fields,
                }
            )
        return TopicContent(low, messages)
    finally:
        consumer.close()


def stream_key(message: dict) -> tuple:
    signal = message["kind"]
    natural_key = get_spec(SIGNALS[signal]).natural_key
    rank = list(SIGNALS).index(signal)
    return message["available_time"], rank, *(message["fields"][c] for c in natural_key)


@dataclass(frozen=True)
class TwoReplays:
    request: ReplayRequest
    first: ReplayResult
    second: ReplayResult
    first_messages: list[dict]
    second_messages: list[dict]
    first_offset: int
    second_offset: int
    topic_ids: tuple[str, str]


@pytest.fixture(scope="module")
def replays(config, tmp_path_factory) -> Iterator[TwoReplays]:
    """Two replays of WINDOW under an experiment of the test's own, each read back."""
    path = tmp_path_factory.mktemp("experiments") / f"itest-{uuid.uuid4().hex[:8]}.toml"
    path.write_text("# No [detector] section: no service is waited for.\n", encoding="utf-8")
    request = ReplayRequest(load_experiment(path), WINDOW, speed=None)
    run_ids: list[str] = []
    attempted = False
    try:
        attempted = True
        first = replay(request, config)
        run_ids.append(first.replay_run_id)
        first_content = read_topic(config)
        first_topic = topic_id(config)
        second = replay(request, config)  # its reset empties the topic of the first one
        run_ids.append(second.replay_run_id)
        second_content = read_topic(config)
        ids = (first_topic, topic_id(config))
        yield TwoReplays(
            request,
            first,
            second,
            first_content.messages,
            second_content.messages,
            first_content.first_offset,
            second_content.first_offset,
            ids,
        )
    finally:
        if attempted:  # a replay may have written the experiment row before failing
            remove_created(config, run_ids, request.experiment.experiment_id)


def test_replay_publishes_the_window_whole_and_in_the_stream_order(config, replays):
    start, *rows, end = replays.first_messages

    assert (start["kind"], end["kind"]) == ("replay_start", "replay_end")
    expected = bronze_counts(config, WINDOW)
    assert all(expected.values()), f"the window must hold every signal: {expected}"
    published = {signal: sum(m["kind"] == signal for m in rows) for signal in SIGNALS}
    assert published == expected == replays.first.counts
    assert end["fields"]["counts"] == expected
    assert [stream_key(m) for m in rows] == sorted(stream_key(m) for m in rows)
    assert start["available_time"] == WINDOW.start_ms <= rows[0]["available_time"]
    assert rows[-1]["available_time"] < WINDOW.end_ms == end["available_time"]


def test_replay_messages_carry_both_ids_and_the_experiment(replays):
    experiment = replays.request.experiment
    start = replays.first_messages[0]

    ids = {(m["experiment_id"], m["replay_run_id"]) for m in replays.first_messages}
    assert ids == {(experiment.experiment_id, replays.first.replay_run_id)}
    assert start["fields"]["experiment_config"] == experiment.config_json
    assert start["fields"]["experiment_name"] == experiment.name


def test_two_replays_publish_the_same_messages_apart_from_the_run_id(replays):
    assert replays.second.replay_run_id != replays.first.replay_run_id
    assert [m | {"replay_run_id": ""} for m in replays.second_messages] == [
        m | {"replay_run_id": ""} for m in replays.first_messages
    ]


def test_replay_runs_are_recorded_published_in_postgres_and_mlflow(config, replays):
    runs = [replays.first.replay_run_id, replays.second.replay_run_id]
    experiment = replays.request.experiment
    with psycopg.connect(config.database_url or "") as db:
        stored_runs = db.execute(
            "SELECT replay_run_id, experiment_id, status, window_start, window_end, finished_at"
            " FROM replay_run WHERE replay_run_id = ANY(%s) ORDER BY started_at",
            (runs,),
        ).fetchall()
        stored = db.execute(
            "SELECT name, config FROM experiment WHERE experiment_id = %s",
            (experiment.experiment_id,),
        ).fetchone()

    assert stored_runs == [
        (run, experiment.experiment_id, "published", WINDOW.start, WINDOW.end, None) for run in runs
    ]
    assert stored == (experiment.name, experiment.config)
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    logged = mlflow.get_run(replays.first.replay_run_id).data
    assert logged.tags["experiment_id"] == experiment.experiment_id
    assert logged.metrics["messages_total"] == sum(replays.first.counts.values())


def test_replay_keeps_the_topic_and_its_offsets_grow(replays):
    assert replays.topic_ids[0] == replays.topic_ids[1], "the topic was deleted and recreated"
    assert replays.second_offset == replays.first_offset + len(replays.first_messages)
