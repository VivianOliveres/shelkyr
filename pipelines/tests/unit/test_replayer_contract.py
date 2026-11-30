import hashlib
import io
import json
import struct
from datetime import UTC, datetime

import fastavro
import polars as pl
import pytest

from replayer.contract import (
    NAMESPACE,
    SCHEMA_PATH,
    SIGNALS,
    TOPIC,
    WireFormatError,
    decode,
    encode,
    end_message,
    parsed_schema,
    schema_sha256,
    signal_columns,
    signal_message,
    start_message,
)
from replayer.experiment import Experiment
from replayer.window import ReplayWindow
from storage.datasets import BANK_AVAILABLE_TIME, BANK_EVENT_TIME, get_spec

AVRO_OF_POLARS = {pl.Int64: "long", pl.Float64: "double", pl.String: "string"}
SCHEMA_ID = 70_000  # above 65535: the id needs all four bytes of the header
T0 = 1_614_787_200_000  # 2021-03-04 00:00 UTC+8, epoch milliseconds


def a_window() -> ReplayWindow:
    return ReplayWindow(
        datetime(2021, 3, 3, 16, tzinfo=UTC), datetime(2021, 3, 3, 16, 1, tzinfo=UTC)
    )


def _payload_branches() -> list[dict]:
    schema = json.loads(SCHEMA_PATH.read_text())
    (payload,) = [field for field in schema["fields"] if field["name"] == "payload"]
    return payload["type"]


def test_signal_records_with_bronze_registry_have_its_source_columns_and_types():
    branches = {branch["name"]: branch for branch in _payload_branches()}

    for signal, dataset in SIGNALS.items():
        spec = get_spec(dataset)
        source = {
            name: AVRO_OF_POLARS[dtype]
            for name, dtype in spec.schema.items()
            if name not in (BANK_EVENT_TIME, BANK_AVAILABLE_TIME)
        }
        fields = branches[signal_message_record(signal)]["fields"]

        assert {field["name"]: field["type"] for field in fields} == source
        assert [field["name"] for field in fields] == list(source)
        assert signal_columns(signal) == tuple(source)


def signal_message_record(signal: str) -> str:
    return "".join(part.capitalize() for part in signal.split("_"))


def test_payload_union_order_is_the_signals_then_start_then_end():
    names = [branch["name"] for branch in _payload_branches()]

    assert names == [*(signal_message_record(s) for s in SIGNALS), "ReplayStart", "ReplayEnd"]


def test_signals_with_tie_order_are_app_container_log_span():
    assert list(SIGNALS) == ["metric_app", "metric_container", "log_service", "trace_span"]
    assert TOPIC == "shelkyr.replay"


def test_envelope_times_are_timestamp_millis():
    fields = {
        field["name"]: field["type"] for field in json.loads(SCHEMA_PATH.read_text())["fields"]
    }

    for name in ("event_time", "available_time"):
        assert fields[name] == {"type": "long", "logicalType": "timestamp-millis"}


def _span() -> dict:
    return {
        "timestamp": T0,
        "cmdb_id": "Tomcat01",
        "parent_id": "parent-1",
        "span_id": "span-1",
        "trace_id": "trace-1",
        "duration": 87,
    }


def test_encode_with_signal_message_uses_confluent_wire_format():
    message = signal_message(
        ("exp-1", "run-1"), (T0 + 87, T0, "trace_span", tuple(_span().values()))
    )

    value = encode(SCHEMA_ID, message)

    assert value[0] == 0
    assert struct.unpack(">I", value[1:5]) == (SCHEMA_ID,)
    body = fastavro.schemaless_reader(
        io.BytesIO(value[5:]), parsed_schema(), return_record_name=True
    )
    assert body["experiment_id"] == "exp-1"
    assert body["replay_run_id"] == "run-1"
    assert body["payload"] == (f"{NAMESPACE}.TraceSpan", _span())


def test_decode_with_encoded_signal_message_returns_schema_id_and_times_in_ms():
    message = signal_message(
        ("exp-1", "run-1"), (T0 + 87, T0, "trace_span", tuple(_span().values()))
    )

    schema_id, decoded = decode(encode(SCHEMA_ID, message))

    assert schema_id == SCHEMA_ID
    assert decoded == {
        "experiment_id": "exp-1",
        "replay_run_id": "run-1",
        "event_time": T0,
        "available_time": T0 + 87,
        "kind": "trace_span",
        "fields": _span(),
    }


@pytest.mark.parametrize("value", [b"", b"\x01\x00\x00\x00\x01rest", b"\x00\x00\x00"])
def test_decode_without_confluent_header_raises(value):
    with pytest.raises(WireFormatError, match="magic byte"):
        decode(value)


def test_start_message_carries_config_and_window_start_but_never_the_window_end():
    experiment = Experiment("skeleton", {"name": "skeleton"}, '{"name":"skeleton"}', "0" * 16)
    message = start_message(("exp-1", "run-1"), experiment, a_window())

    _, decoded = decode(encode(SCHEMA_ID, message))

    assert decoded["kind"] == "replay_start"
    assert (decoded["event_time"], decoded["available_time"]) == (T0, T0)
    # No end: a scenario's end tells when its last incident is.
    assert decoded["fields"] == {
        "experiment_name": "skeleton",
        "experiment_config": '{"name":"skeleton"}',
        "window_start": T0,
    }


def test_end_message_with_counts_carries_them_and_the_window_end_as_its_times():
    counts = {"metric_app": 1, "metric_container": 2, "log_service": 3, "trace_span": 4}

    _, decoded = decode(encode(SCHEMA_ID, end_message(("exp-1", "run-1"), a_window(), counts)))

    assert decoded["kind"] == "replay_end"
    assert (decoded["event_time"], decoded["available_time"]) == (T0 + 60_000, T0 + 60_000)
    assert decoded["fields"] == {"counts": counts}
    assert decoded["replay_run_id"] == "run-1"


def test_end_message_with_a_signal_missing_from_counts_raises():
    with pytest.raises(ValueError, match="trace_span"):
        end_message(
            ("e", "r"), a_window(), {"metric_app": 1, "metric_container": 2, "log_service": 3}
        )


def test_decode_returns_times_as_integer_milliseconds():
    message = signal_message(("e", "r"), (T0 + 87, T0, "trace_span", tuple(_span().values())))

    _, decoded = decode(encode(SCHEMA_ID, message))

    assert type(decoded["event_time"]) is int
    assert type(decoded["available_time"]) is int


def test_decode_with_a_header_and_no_body_raises():
    with pytest.raises(WireFormatError, match="5 bytes"):
        decode(b"\x00\x00\x00\x00\x07")


def test_decode_with_a_wrong_magic_byte_shows_it():
    with pytest.raises(WireFormatError, match=r"starting b'\\x01':"):
        decode(b"\x01\x00\x00\x00\x07rest")


def test_signal_message_with_a_value_missing_raises():
    with pytest.raises(ValueError, match="zip"):
        signal_message(("e", "r"), (T0, T0, "trace_span", tuple(_span().values())[:-1]))


def test_schema_sha256_is_the_lowercase_hex_hash_of_the_file_bytes_as_the_service_reports():
    expected = hashlib.sha256(SCHEMA_PATH.read_bytes()).hexdigest()

    assert schema_sha256() == expected
    assert len(expected) == 64 and expected == expected.lower()


def test_schema_sha256_hashes_the_raw_bytes_not_the_text(tmp_path, monkeypatch):
    # Read as text, CRLF would become LF and hash like another file: the Rust build hashes
    # the bytes it compiles in.
    crlf = tmp_path / "replay_message.avsc"
    crlf.write_bytes(b'{"type": "record",\r\n "name": "X"}')
    monkeypatch.setattr("replayer.contract.SCHEMA_PATH", crlf)

    assert schema_sha256() == hashlib.sha256(b'{"type": "record",\r\n "name": "X"}').hexdigest()
    assert schema_sha256() != hashlib.sha256(b'{"type": "record",\n "name": "X"}').hexdigest()
