//! The contract with the Python side: the bytes the replayer writes, and the values both
//! languages hold. Each Python value used here has its copy checked against the Python
//! source, so a change on one side fails here until the other follows.

// The whole file is test code; clippy's allow-unwrap-in-tests only sees `#[test]` functions,
// not their helpers.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};

use serde_json::{Value as Json, json};
use sha2::{Digest, Sha256};

use service_anomaly_detector::config::{
    BOOTSTRAP_SERVERS_VAR, DEFAULT_LISTEN_PORT, LISTEN_PORT_VAR, LOG_FILTER_VAR, LOOPBACK_HOSTS,
    SHELKYR_PORTS,
};
use service_anomaly_detector::consumer::TOPIC;
use service_anomaly_detector::message::{
    Decoder, Payload, ReplayMessage, Row, SCHEMA_PATH, SCHEMA_SHA256, SCHEMA_TEXT, Signal,
};

fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .to_path_buf()
}

fn read(relative: &str) -> String {
    std::fs::read_to_string(repository().join(relative)).unwrap()
}

fn fixture() -> Json {
    let text = read("service-anomaly-detector/tests/fixtures/replay_messages.json");
    serde_json::from_str(&text).unwrap()
}

fn hex_bytes(hex: &str) -> Vec<u8> {
    (0..hex.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(&hex[at..at + 2], 16).unwrap())
        .collect()
}

/// The message in the shape of Python's `contract.decode`, to compare with the fixture.
fn as_python_decodes(message: &ReplayMessage) -> Json {
    json!({
        "experiment_id": message.experiment_id,
        "replay_run_id": message.replay_run_id,
        "event_time": message.event_time_ms,
        "available_time": message.available_time_ms,
        "kind": message.payload.kind(),
        "fields": fields_as_python_decodes(&message.payload),
    })
}

fn fields_as_python_decodes(payload: &Payload) -> Json {
    match payload {
        Payload::Row(Row::MetricApp(row)) => json!({
            "timestamp": row.timestamp, "rr": row.rr, "sr": row.sr, "cnt": row.cnt,
            "mrt": row.mrt, "tc": row.tc,
        }),
        Payload::Row(Row::MetricContainer(row)) => json!({
            "timestamp": row.timestamp, "cmdb_id": row.cmdb_id, "kpi_name": row.kpi_name,
            "value": row.value,
        }),
        Payload::Row(Row::LogService(row)) => json!({
            "log_id": row.log_id, "timestamp": row.timestamp, "cmdb_id": row.cmdb_id,
            "log_name": row.log_name, "value": row.value,
        }),
        Payload::Row(Row::TraceSpan(row)) => json!({
            "timestamp": row.timestamp, "cmdb_id": row.cmdb_id, "parent_id": row.parent_id,
            "span_id": row.span_id, "trace_id": row.trace_id, "duration": row.duration,
        }),
        Payload::Start(start) => json!({
            "experiment_name": start.experiment_name,
            "experiment_config": start.experiment_config,
            "window_start": start.window_start_ms,
        }),
        Payload::End(end) => json!({"counts": serde_json::to_value(end.counts).unwrap()}),
    }
}

#[test]
fn fixture_was_generated_from_the_current_schema_and_encoder() {
    let fixture = fixture();
    let regenerate = fixture["regenerate"].as_str().unwrap();
    let recorded = fixture["sources_sha256"].as_object().unwrap();
    assert!(
        recorded.contains_key(SCHEMA_PATH),
        "the fixture must record the schema"
    );
    for (relative, sha256) in recorded {
        let current = format!("{:x}", Sha256::digest(read(relative).as_bytes()));
        assert_eq!(
            sha256.as_str().unwrap(),
            current,
            "{relative} changed since the fixture was generated. From the repository root: {regenerate}"
        );
    }
}

#[test]
fn every_fixture_message_decodes_as_python_decodes_it() {
    let decoder = Decoder::new().unwrap();
    let fixture = fixture();
    let messages = fixture["messages"].as_array().unwrap();
    for entry in messages {
        let value = hex_bytes(entry["value_hex"].as_str().unwrap());
        let (schema_id, message) = decoder.decode(Some(&value)).unwrap();
        assert_eq!(
            Json::from(schema_id),
            entry["schema_id"],
            "{}",
            entry["name"]
        );
        assert_eq!(
            as_python_decodes(&message),
            entry["decoded"],
            "{}",
            entry["name"]
        );
    }
}

#[test]
fn fixture_holds_one_message_of_each_kind() {
    let fixture = fixture();
    let kinds: Vec<&str> = fixture["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["decoded"]["kind"].as_str().unwrap())
        .collect();
    let mut expected = vec!["replay_start"];
    expected.extend(Signal::ALL.map(Signal::name));
    expected.push("replay_end");
    assert_eq!(kinds, expected);
}

#[test]
fn truncated_fixture_message_is_a_decode_error() {
    let decoder = Decoder::new().unwrap();
    let fixture = fixture();
    for entry in fixture["messages"].as_array().unwrap() {
        let value = hex_bytes(entry["value_hex"].as_str().unwrap());
        let truncated = &value[..value.len() - 1];
        assert!(
            decoder.decode(Some(truncated)).is_err(),
            "{}",
            entry["name"]
        );
    }
}

#[test]
fn fixture_message_with_trailing_bytes_is_a_decode_error() {
    let decoder = Decoder::new().unwrap();
    let fixture = fixture();
    let mut value = hex_bytes(fixture["messages"][1]["value_hex"].as_str().unwrap());
    value.extend_from_slice(&[0, 0]);
    let error = decoder.decode(Some(&value)).unwrap_err();
    assert!(error.to_string().contains("2 byte(s) left"), "{error}");
}

#[test]
fn end_marker_with_a_negative_count_is_a_decode_error() {
    let decoder = Decoder::new().unwrap();
    let fixture = fixture();
    let end = fixture["messages"].as_array().unwrap().last().unwrap();
    let mut value = hex_bytes(end["value_hex"].as_str().unwrap());
    // The counts are the last four longs; the trace_span count is 1, zigzag 0x02. 0x01 is -1.
    let last = value.len() - 1;
    assert_eq!(
        value[last], 0x02,
        "the fixture's last byte must be trace_span = 1"
    );
    value[last] = 0x01;
    let error = decoder.decode(Some(&value)).unwrap_err();
    assert_eq!(
        error.to_string(),
        "count of trace_span is -1: expected a count >= 0"
    );
}

#[test]
fn schema_hash_is_the_sha256_of_the_file_s_raw_bytes() {
    let bytes = std::fs::read(repository().join(SCHEMA_PATH)).unwrap();
    assert_eq!(*SCHEMA_SHA256, format!("{:x}", Sha256::digest(&bytes)));
    assert_eq!(SCHEMA_SHA256.len(), 64);
}

#[test]
fn compiled_schema_is_the_replayer_s_file() {
    assert_eq!(SCHEMA_TEXT, read(SCHEMA_PATH));
}

#[test]
fn signals_are_the_schema_s_signal_counts_in_order() {
    let schema: Json = serde_json::from_str(SCHEMA_TEXT).unwrap();
    let payload = schema["fields"]
        .as_array()
        .unwrap()
        .iter()
        .find(|field| field["name"] == "payload")
        .unwrap();
    let end = payload["type"]
        .as_array()
        .unwrap()
        .iter()
        .find(|branch| branch["name"] == "ReplayEnd")
        .unwrap();
    let names: Vec<&str> = end["fields"][0]["type"]["fields"]
        .as_array()
        .unwrap()
        .iter()
        .map(|field| field["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, Signal::ALL.map(Signal::name));
}

/// The fields of the payload record `name` in the compiled schema, in order.
fn payload_record_fields(name: &str) -> Vec<String> {
    let schema: Json = serde_json::from_str(SCHEMA_TEXT).unwrap();
    let payload = schema["fields"]
        .as_array()
        .unwrap()
        .iter()
        .find(|field| field["name"] == "payload")
        .unwrap();
    let record = payload["type"]
        .as_array()
        .unwrap()
        .iter()
        .find(|branch| branch["name"] == name)
        .unwrap();
    record["fields"]
        .as_array()
        .unwrap()
        .iter()
        .map(|field| field["name"].as_str().unwrap().to_owned())
        .collect()
}

#[test]
fn start_message_does_not_carry_the_window_s_end() {
    // A scenario's end is derived from the labels: a service learns it from the end marker
    // only (`.claude/decisions/evaluation.md`, 2026-11-30). The decoder reads fields by name
    // and would silently skip one added back, so the schema itself is pinned.
    let fields = payload_record_fields("ReplayStart");
    assert_eq!(
        fields,
        ["experiment_name", "experiment_config", "window_start"]
    );
}

/// The text of a Python assignment `NAME = <value>` at the start of a line.
fn python_assignment(source: &str, name: &str) -> String {
    let prefix = format!("{name} = ");
    source
        .lines()
        .find_map(|line| line.strip_prefix(&prefix))
        .unwrap_or_else(|| panic!("no `{prefix}...` line"))
        .trim()
        .to_owned()
}

#[test]
fn topic_is_the_replayer_s() {
    let contract = read("pipelines/src/replayer/contract.py");
    assert_eq!(
        python_assignment(&contract, "TOPIC"),
        format!("\"{TOPIC}\"")
    );
}

#[test]
fn port_range_is_the_replayer_s() {
    let isolation = read("pipelines/src/replayer/isolation.py");
    let python = format!(
        "range({}, {})",
        SHELKYR_PORTS.start(),
        u32::from(*SHELKYR_PORTS.end()) + 1
    );
    assert_eq!(python_assignment(&isolation, "SHELKYR_PORTS"), python);
}

#[test]
fn loopback_hosts_are_the_replayer_s() {
    let isolation = read("pipelines/src/replayer/isolation.py");
    let literal = python_assignment(&isolation, "LOOPBACK_HOSTS");
    let inner = literal
        .strip_prefix("frozenset({")
        .and_then(|rest| rest.strip_suffix("})"))
        .unwrap_or_else(|| panic!("LOOPBACK_HOSTS is not a frozenset literal: {literal}"));
    let mut python: Vec<&str> = inner
        .split(", ")
        .map(|host| host.trim_matches('"'))
        .collect();
    let mut rust = LOOPBACK_HOSTS.to_vec();
    python.sort_unstable();
    rust.sort_unstable();
    assert_eq!(python, rust);
}

#[test]
fn env_example_names_every_variable_and_the_default_port() {
    let example = read("infra-local/.env.example");
    let value_of = |name: &str| {
        let prefix = format!("{name}=");
        example
            .lines()
            .find_map(|line| line.strip_prefix(&prefix))
            .unwrap_or_else(|| panic!("infra-local/.env.example does not name {name}"))
            .to_owned()
    };
    assert!(!value_of(BOOTSTRAP_SERVERS_VAR).is_empty());
    assert_eq!(value_of(LISTEN_PORT_VAR), DEFAULT_LISTEN_PORT.to_string());
    assert!(!value_of(LOG_FILTER_VAR).is_empty());
}
