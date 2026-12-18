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
    BOOTSTRAP_SERVERS_VAR, DATABASE_URL_VAR, DEFAULT_LISTEN_PORT, LISTEN_PORT_VAR, LOG_FILTER_VAR,
    LOOPBACK_HOSTS, SHELKYR_PORTS,
};
use service_anomaly_detector::consumer::TOPIC;
use service_anomaly_detector::detector::{DetectorConfig, SECTION, parse_config};
use service_anomaly_detector::message::{
    Decoder, Payload, ReplayMessage, Row, SCHEMA_PATH, SCHEMA_SHA256, SCHEMA_TEXT, Signal,
};
use service_anomaly_detector::min_deviation::PAYLOAD_KIND;
use service_anomaly_detector::rise::RiseParams;
use service_anomaly_detector::robust_z::{MAD_TO_SIGMA, MEAN_AD_TO_SIGMA};
use service_anomaly_detector::rule_levels::{self, RuleLevelsParams};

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
fn robust_z_scale_factors_are_the_train_profile_s() {
    // The online test reproduces the offline one of the train-day profile.
    let visibility = read("pipelines/src/scoring/visibility.py");
    let factor = |name: &str| python_assignment(&visibility, name).parse::<f64>().unwrap();
    assert_eq!(factor("MAD_TO_SIGMA"), MAD_TO_SIGMA);
    assert_eq!(factor("MEAN_AD_TO_SIGMA"), MEAN_AD_TO_SIGMA);
}

#[test]
fn series_spread_payload_kind_is_the_fit_step_s() {
    // The detector refuses a normal state row of any other kind.
    let step = read("pipelines/src/steps/fit_series_spread.py");
    assert_eq!(
        python_assignment(&step, "PAYLOAD_KIND"),
        format!("\"{PAYLOAD_KIND}\"")
    );
}

#[test]
fn rule_level_kinds_are_the_fit_step_s() {
    // The detector refuses a version or a row of any other kind. The fit step writes the
    // kinds of `ml.rule_features`, which the rules explainer reads them by too.
    let features = read("pipelines/src/ml/rule_features.py");
    assert_eq!(
        python_assignment(&features, "LEVEL_KIND"),
        format!("\"{}\"", rule_levels::KIND)
    );
    assert_eq!(
        python_assignment(&features, "LEVEL_PAYLOAD"),
        format!("\"{}\"", rule_levels::PAYLOAD_KIND)
    );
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
    assert!(value_of(DATABASE_URL_VAR).starts_with("postgresql://"));
}

/// Every experiment file of the repository, as (name, the configuration a start message
/// carries): the parsed file plus its name, as `pipelines/src/replayer/experiment.py` builds it.
fn experiments() -> Vec<(String, Json)> {
    let mut found: Vec<(String, Json)> = std::fs::read_dir(repository().join("experiments"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            path.extension()
                .is_some_and(|extension| extension == "toml")
        })
        .map(|path| {
            let name = path.file_stem().unwrap().to_str().unwrap().to_owned();
            let parsed: toml::Table = std::fs::read_to_string(&path).unwrap().parse().unwrap();
            let mut config = serde_json::to_value(parsed).unwrap();
            config["name"] = Json::from(name.clone());
            (name, config)
        })
        .collect();
    found.sort_by(|left, right| left.0.cmp(&right.0));
    found
}

/// Past experiments the current build refuses: they enable `tier_share_low` with a fitted
/// level, which the rule table no longer reads; its level is the experiment's static level
/// (`.claude/decisions/architecture.md`, 2026-12-17, "The detector gets one last pass
/// (`rule-levels-v4`)..."). Their runs were made by earlier builds and stay as they are; the
/// files are not edited.
const REFUSED_PAST_EXPERIMENTS: [&str; 3] =
    ["rule-levels-v2", "rule-levels-v2-memory", "rule-levels-v3"];

#[test]
fn every_experiment_but_the_refused_past_ones_configures_a_detector_this_service_accepts() {
    let experiments = experiments();
    assert!(
        experiments
            .iter()
            .any(|(name, _)| name == "fixed-rate-15min")
    );
    for (name, config) in experiments {
        let parsed = parse_config(&config.to_string());
        if REFUSED_PAST_EXPERIMENTS.contains(&name.as_str()) {
            let refusal = "the [detector] section of the experiment is invalid: \
                           rule_levels.rules enables tier_share_low, whose level is not fitted: \
                           expected its level in rule_levels.static_levels";
            let message = parsed.map_err(|error| error.to_string());
            assert_eq!(message, Err(refusal.to_owned()), "experiments/{name}.toml");
            continue;
        }
        assert!(parsed.is_ok(), "experiments/{name}.toml: {parsed:?}");
        assert_eq!(
            parsed.unwrap().is_some(),
            config.get(SECTION).is_some(),
            "experiments/{name}.toml"
        );
    }
}

/// The experiment files with a single `[detector.rise]` table: the ones replayed before a rise
/// could be an array of tables, 11 when the array came.
const SINGLE_RISE_FILES: usize = 11;

#[test]
fn every_single_rise_table_is_read_as_one_rule_with_its_values() {
    let single: Vec<(String, Json)> = experiments()
        .into_iter()
        .filter(|(_, config)| config[SECTION].get("rise").is_some_and(Json::is_object))
        .collect();
    assert!(single.len() >= SINGLE_RISE_FILES, "{}", single.len());
    for (name, config) in single {
        let table = &config[SECTION]["rise"];
        let Ok(Some(DetectorConfig::RobustZ(params))) = parse_config(&config.to_string()) else {
            panic!("experiments/{name}.toml: expected robust_z");
        };
        let expected = RiseParams {
            family: table["family"].as_str().unwrap().into(),
            suffix: table["suffix"].as_str().unwrap().into(),
            rise_min: table["rise_min"].as_f64().unwrap(),
            within_minutes: u32::try_from(table["within_minutes"].as_u64().unwrap()).unwrap(),
        };
        assert_eq!(params.rise, [expected], "experiments/{name}.toml");
    }
}

/// The experiment of `name` as the service reads it.
fn experiment(name: &str) -> Json {
    let (_, config) = experiments()
        .into_iter()
        .find(|(found, _)| found == name)
        .unwrap_or_else(|| panic!("experiments/{name}.toml is missing"));
    config
}

/// The experiments of the rule table, and the normal state each replays.
const RULE_LEVEL_FILES: [(&str, &str); 4] = [
    ("rule-levels-v2", "rule-levels-train-v2"),
    ("rule-levels-v2-memory", "rule-levels-train-v2"),
    ("rule-levels-v3", "rule-levels-train-v3"),
    ("rule-levels-v4", "rule-levels-train-v4"),
];

#[test]
fn the_rule_level_experiments_keep_the_frozen_rises_log_count_drop_and_episodes() {
    let frozen = experiment("robust-z-floor1-gap1000-share20-apache03-rw50k-gate");
    for (name, _) in RULE_LEVEL_FILES {
        let config = experiment(name);
        let section = config[SECTION].as_object().unwrap();
        for key in ["rise", "log_count_drop", "quiet_minutes", "z_min"] {
            assert_eq!(
                section[key], frozen[SECTION][key],
                "experiments/{name}.toml: {key}"
            );
        }
        // One episode per component from rule-levels-v4 on (2026-12-17).
        let episode_key = if name == "rule-levels-v4" {
            &json!("component")
        } else {
            &frozen[SECTION]["episode_key"]
        };
        assert_eq!(
            &section["episode_key"], episode_key,
            "experiments/{name}.toml"
        );
        assert_eq!(section["families"], json!({}), "experiments/{name}.toml");
        for key in ["min_deviation", "edge_gap", "tier_share"] {
            assert!(!section.contains_key(key), "experiments/{name}.toml: {key}");
        }
    }
}

/// The rule table of the experiment `name`.
fn rule_levels_of(name: &str) -> RuleLevelsParams {
    let Ok(Some(DetectorConfig::RobustZ(params))) = parse_config(&experiment(name).to_string())
    else {
        panic!("experiments/{name}.toml: expected robust_z");
    };
    params
        .rule_levels
        .unwrap_or_else(|| panic!("experiments/{name}.toml: no rule_levels"))
}

#[test]
fn the_rule_level_experiments_have_the_parameters_the_levels_were_fitted_with() {
    let fixture = read("service-anomaly-detector/tests/fixtures/rule_levels.json");
    let mut fixture: Json = serde_json::from_str(&fixture).unwrap();
    // A floor, a static level, the restart silence and the log share drop are alert-design
    // choices of each experiment, never fitted; the fixture's are invented to pin the decision.
    let parameters = fixture["parameters"].as_object_mut().unwrap();
    for key in [
        "floors",
        "static_levels",
        "restart_silence_minutes",
        "log_share_drop",
    ] {
        assert!(parameters.remove(key).is_some(), "{key}");
    }
    let fitted = &fixture["parameters"];
    for (name, normal_state) in RULE_LEVEL_FILES {
        // As written: the past experiments are refused by this build (REFUSED_PAST_EXPERIMENTS).
        let table = &experiment(name)[SECTION]["rule_levels"];
        let read = json!({
            "readings": table["hold_readings"],
            "rise_within_minutes": table["rise_within_minutes"],
            "min_calls": table["min_calls"],
            "pairing_minutes": table["pairing_minutes"],
            "min_tier_spans": table["min_tier_spans"],
            "tiers": table["tiers"],
            "relative_tolerance": fitted["relative_tolerance"],
        });
        assert_eq!(&read, fitted, "experiments/{name}.toml");
        assert_eq!(
            table["normal_state"], normal_state,
            "experiments/{name}.toml"
        );
    }
}

/// The rules the experiment `name` enables, as written.
fn rules_written(name: &str) -> Vec<String> {
    let rules = experiment(name)[SECTION]["rule_levels"]["rules"].clone();
    serde_json::from_value(rules).unwrap()
}

#[test]
fn the_memory_experiment_is_the_other_with_the_two_memory_rules() {
    let rules = RULE_LEVEL_FILES.map(|(name, _)| rules_written(name));
    let four = [
        "cpu_high",
        "jvm_cpu_high",
        "inbound_gap_high",
        "tier_share_low",
    ];
    assert_eq!(rules[0], four);
    assert_eq!(
        rules[1],
        [&four[..], &["memory_rise", "nonheap_rise"]].concat()
    );
}

#[test]
fn the_v3_experiment_is_the_memory_one_with_the_ig_user_cpu_rule_and_the_memory_floor() {
    // .claude/decisions/architecture.md, 2026-12-17: user CPU on IG, a floor of 2 points on the
    // memory rise, levels refitted without the listed abnormal windows.
    let mut expected = experiment("rule-levels-v2-memory");
    let table = &mut expected[SECTION]["rule_levels"];
    table["normal_state"] = json!("rule-levels-train-v3");
    table["rules"]
        .as_array_mut()
        .unwrap()
        .push(json!("user_cpu_high"));
    table["floors"] = json!({"memory_rise": 2.0});
    expected["name"] = json!("rule-levels-v3");
    assert_eq!(experiment("rule-levels-v3"), expected);
}

#[test]
fn the_v4_experiment_is_v3_with_the_six_changes_of_its_decision() {
    // .claude/decisions/architecture.md, 2026-12-17, "The detector gets one last pass
    // (`rule-levels-v4`)...".
    let mut expected = experiment("rule-levels-v3");
    let section = &mut expected[SECTION];
    section["episode_key"] = json!("component");
    let table = &mut section["rule_levels"];
    table["normal_state"] = json!("rule-levels-train-v4");
    table["floors"] = json!({"memory_rise": 2.0, "inbound_gap_high": 500.0,
                             "nonheap_rise": 2_000_000.0});
    table["static_levels"] = json!({"tier_share_low": 0.05});
    table["restart_silence_minutes"] = json!(60);
    section["log_share_drop"] = json!({
        "family": "network", "log_name": "apache_access_log",
        "components": ["apache01", "apache02"], "min_lines": 20, "level": 0.2,
        "hold_readings": 3, "prior_minutes": 30, "prior_level": 0.25, "min_prior_readings": 10,
    });
    expected["name"] = json!("rule-levels-v4");
    assert_eq!(experiment("rule-levels-v4"), expected);
    let table = rule_levels_of("rule-levels-v4");
    assert_eq!(
        (table.floors.len(), table.static_levels.len()),
        (3, 1),
        "{table:?}"
    );
    assert_eq!(table.restart_silence_minutes, Some(60));
    let Ok(Some(DetectorConfig::RobustZ(params))) =
        parse_config(&experiment("rule-levels-v4").to_string())
    else {
        panic!("experiments/rule-levels-v4.toml: expected robust_z");
    };
    let share = params.log_share_drop.unwrap();
    assert_eq!((share.min_lines, share.prior_minutes), (20, 30));
}

/// The lock function of a script: from its comment to the function's closing brace.
fn test_lock_of(script: &str) -> String {
    let text = read(script);
    let start = text
        .find("# One `cargo test` at a time on this host")
        .unwrap_or_else(|| panic!("{script} has no test lock"));
    let end = text[start..].find("\n}\n").unwrap() + start + 3;
    text[start..end].to_owned()
}

#[test]
fn the_scripts_that_run_cargo_tests_take_the_same_lock() {
    // Both scripts run this crate's database tests against the one test cluster; the twin
    // copies of the lock cannot be one file, since scripts/test-mutate-diff.sh copies
    // mutate-diff.sh alone.
    let each = test_lock_of("scripts/cargo-each.sh");
    assert!(each.contains("rust-test-database.lock"), "{each}");
    assert_eq!(each, test_lock_of("scripts/mutate-diff.sh"));
}
