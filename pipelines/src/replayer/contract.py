"""The message contract of the replay topic: its name, its Avro schema, the wire format.

ONE topic with ONE partition carries every signal and the two control messages, so the
broker's order is the order of the stream (`.claude/decisions/architecture.md`,
2026-11-27). The schema is `replay_message.avsc`, next to this file: the Rust services read
the same file. A value is in the Confluent wire format (magic byte 0, the schema id as four
big-endian bytes, the Avro binary body), so any client with the schema registry decodes it.

Times are epoch milliseconds, UTC. A signal row carries its bronze `event_time` and
`available_time`; the start message carries the window start as both, the end message the
window end as both, so `available_time` never decreases along the stream. The start message
never carries the window's end: a scenario's end is derived from the labels, so it would
tell a service when the last incident is (`.claude/decisions/evaluation.md`, 2026-11-30).
"""

import hashlib
import io
import json
import struct
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from functools import cache
from pathlib import Path
from typing import Any

import fastavro

from replayer.experiment import Experiment
from replayer.window import ReplayWindow
from storage.datasets import BANK_AVAILABLE_TIME, BANK_EVENT_TIME, get_spec

TOPIC = "shelkyr.replay"
# The registry subject of the topic's values (Confluent TopicNameStrategy).
SUBJECT = f"{TOPIC}-value"
NAMESPACE = "shelkyr.replay"
SCHEMA_PATH = Path(__file__).with_name("replay_message.avsc")

# Signal -> its bronze dataset. The order is the tie-break of the stream: rows with the same
# available time go out in this order, then by the natural key of their dataset.
SIGNALS: dict[str, str] = {
    "metric_app": "bronze_bank_metric_app",
    "metric_container": "bronze_bank_metric_container",
    "log_service": "bronze_bank_log_service",
    "trace_span": "bronze_bank_trace_span",
}
START = "replay_start"
END = "replay_end"
# Message kind -> its record in the payload union.
_RECORDS = {
    "metric_app": "MetricApp",
    "metric_container": "MetricContainer",
    "log_service": "LogService",
    "trace_span": "TraceSpan",
    START: "ReplayStart",
    END: "ReplayEnd",
}
_KIND_OF_RECORD = {f"{NAMESPACE}.{record}": kind for kind, record in _RECORDS.items()}
_MAGIC_BYTE = 0
_HEADER = struct.Struct(">bI")
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MILLISECOND = timedelta(milliseconds=1)

RunIds = tuple[str, str]  # (experiment id, replay run id)
# A bronze row as the publisher reads it: (available ms, event ms, signal, the signal's
# columns in the order of `signal_columns`).
Row = tuple[int, int, str, tuple]


class WireFormatError(ValueError):
    """A value is not a Confluent-framed Avro message."""


def schema_text() -> str:
    return SCHEMA_PATH.read_text(
        encoding="utf-8",  # pragma: no mutate - equal to the default here
    )


def schema_sha256() -> str:
    """Lowercase hex SHA-256 of the schema file's raw bytes, as a service reports the schema
    compiled into it (`schema_sha256` of its status): equal hashes, one schema. The bytes,
    not the text: reading text would translate line endings."""
    return hashlib.sha256(SCHEMA_PATH.read_bytes()).hexdigest()


@cache
def parsed_schema() -> Any:
    return fastavro.parse_schema(json.loads(schema_text()))


@cache
def signal_columns(signal: str) -> tuple[str, ...]:
    """The fields of a signal's record: the bronze columns minus the two times of the envelope."""
    schema = get_spec(SIGNALS[signal]).schema
    return tuple(name for name in schema if name not in (BANK_EVENT_TIME, BANK_AVAILABLE_TIME))


def _envelope(ids: RunIds, times: tuple[int, int], kind: str, fields: dict) -> dict:
    """`times` is (event ms, available ms)."""
    experiment_id, replay_run_id = ids
    event_ms, available_ms = times
    return {
        "experiment_id": experiment_id,
        "replay_run_id": replay_run_id,
        "event_time": event_ms,
        "available_time": available_ms,
        # Tuple notation names the union branch: no guess between records of similar shape.
        "payload": (f"{NAMESPACE}.{_RECORDS[kind]}", fields),
    }


def signal_message(ids: RunIds, row: Row) -> dict:
    available_ms, event_ms, signal, values = row
    fields = dict(zip(signal_columns(signal), values, strict=True))
    return _envelope(ids, (event_ms, available_ms), signal, fields)


def start_message(ids: RunIds, experiment: Experiment, window: ReplayWindow) -> dict:
    fields = {
        "experiment_name": experiment.name,
        "experiment_config": experiment.config_json,
        "window_start": window.start_ms,
    }
    return _envelope(ids, (window.start_ms, window.start_ms), START, fields)


def end_message(ids: RunIds, window: ReplayWindow, counts: Mapping[str, int]) -> dict:
    missing = [signal for signal in SIGNALS if signal not in counts]
    if missing:
        raise ValueError(f"End of replay without a count for {missing}. Expected {list(SIGNALS)}")
    fields = {"counts": {signal: counts[signal] for signal in SIGNALS}}
    return _envelope(ids, (window.end_ms, window.end_ms), END, fields)


def encode(schema_id: int, message: dict) -> bytes:
    buffer = io.BytesIO()
    buffer.write(_HEADER.pack(_MAGIC_BYTE, schema_id))
    fastavro.schemaless_writer(buffer, parsed_schema(), message)
    return buffer.getvalue()


def decode(value: bytes) -> tuple[int, dict]:
    """The schema id and the message, its payload flattened to `kind` and `fields`.

    For tests and tools that hold the schema file; a service decodes with the registry.
    """
    if len(value) <= _HEADER.size or value[0] != _MAGIC_BYTE:
        raise WireFormatError(
            f"Value of {len(value)} bytes starting {value[:1]!r}: expected the magic byte 0, "
            "a four-byte schema id and an Avro body"  # pragma: no mutate - error wording
        )
    _, schema_id = _HEADER.unpack_from(value)
    # The schema's top level is a record: the reader returns a dict.
    body: dict[str, Any] = fastavro.schemaless_reader(  # type: ignore[assignment]
        io.BytesIO(value[_HEADER.size :]),
        parsed_schema(),
        return_record_name=True,
    )
    record, fields = body.pop("payload")
    times = {name: _epoch_ms(body[name]) for name in ("event_time", "available_time")}
    if "window_start" in fields:
        fields = fields | {"window_start": _epoch_ms(fields["window_start"])}
    return schema_id, body | times | {"kind": _KIND_OF_RECORD[record], "fields": fields}


def _epoch_ms(moment: datetime) -> int:
    # fastavro reads a timestamp-millis as an aware datetime; timedelta division stays exact.
    return (moment - _EPOCH) // _MILLISECOND
