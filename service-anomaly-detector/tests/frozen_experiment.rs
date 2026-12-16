//! The frozen experiment of `.claude/decisions/architecture.md`, 2026-12-16 ("The log count drop
//! is gated on the Tomcat logs having stopped while the traces go on"), on a synthetic stream
//! that makes each of its rules decide: the detections it writes are pinned, byte for byte, as
//! the code wrote them before the rule levels were added. A refactor of a rule it uses (the span
//! pairing, the tier counts, the rise window) must leave them as they are.

// The whole file is test code; clippy's allow-unwrap-in-tests only sees `#[test]` functions.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeSet;

use serde_json::{Value as Json, json};
use sha2::{Digest, Sha256};

use service_anomaly_detector::detector::{Detector, parse_config};
use service_anomaly_detector::message::{
    LogService, MetricContainer, Payload, ReplayMessage, Row, TraceSpan,
};
use service_anomaly_detector::min_deviation::SeriesSpreads;

const FROZEN: &str =
    include_str!("../../experiments/robust-z-floor1-gap1000-share20-apache03-rw50k-gate.toml");
/// 2021-03-04T02:00:00Z.
const T: i64 = 1_614_823_200_000;
const MINUTE: i64 = 60_000;
const MINUTES: i64 = 130;
const TOMCATS: [&str; 4] = ["Tomcat01", "Tomcat02", "Tomcat03", "Tomcat04"];
const COMPONENTS: [&str; 10] = [
    "apache01", "apache02", "Tomcat01", "Tomcat02", "Tomcat03", "Tomcat04", "MG01", "MG02", "IG01",
    "Redis01",
];
const MEMORY: [&str; 4] = [
    "OSLinux-OSLinux_MEMORY_MEMORY_MEMUsedMemPerc",
    "OSLinux-OSLinux_MEMORY_MEMORY_NoCacheMemPerc",
    "OSLinux-OSLinux_MEMORY_MEMORY_UserMem",
    "OSLinux-OSLinux_MEMORY_MEMORY_CacheMem",
];

/// A deterministic generator: the same stream every run.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    /// A value in [-1, 1).
    fn noise(&mut self) -> f64 {
        (self.next() % 2_000) as f64 / 1_000.0 - 1.0
    }
}

fn envelope(event_ms: i64, available_ms: i64, row: Row) -> ReplayMessage {
    ReplayMessage {
        experiment_id: "8704edb991a5ef24".into(),
        replay_run_id: "run-frozen".into(),
        event_time_ms: event_ms,
        available_time_ms: available_ms,
        payload: Payload::Row(row),
    }
}

fn metric(component: &str, kpi_name: &str, at: i64, value: f64) -> ReplayMessage {
    let row = MetricContainer {
        timestamp: at / 1000,
        cmdb_id: component.into(),
        kpi_name: kpi_name.into(),
        value,
    };
    envelope(at, at, Row::MetricContainer(row))
}

fn span(
    component: &str,
    (span_id, parent_id): (&str, &str),
    end: i64,
    duration: i64,
) -> ReplayMessage {
    let row = TraceSpan {
        timestamp: end - duration,
        cmdb_id: component.into(),
        parent_id: parent_id.into(),
        span_id: span_id.into(),
        trace_id: format!("gw{end}"),
        duration,
    };
    envelope(end - duration, end, Row::TraceSpan(row))
}

fn line(component: &str, log_name: &str, at: i64, n: usize) -> ReplayMessage {
    let row = LogService {
        log_id: format!("{component}-{at}-{n}"),
        timestamp: at / 1000,
        cmdb_id: component.into(),
        log_name: log_name.into(),
        value: "masked".into(),
    };
    envelope(at, at, Row::LogService(row))
}

/// The container metrics of `component` in `minute`, faults included.
fn metrics(rng: &mut Lcg, component: &str, minute: i64, offset: i64) -> Vec<ReplayMessage> {
    let at = T + minute * MINUTE + offset;
    let cpu_fault = component == "Tomcat02" && (60..63).contains(&minute);
    let memory_fault = component == "MG01" && (70..72).contains(&minute);
    let scale = if cpu_fault { 4.0 } else { 1.0 };
    let mut rows = vec![
        metric(
            component,
            "OSLinux-CPU_CPU_CPUUserTime",
            at,
            scale * (20.0 + rng.noise()),
        ),
        metric(
            component,
            "OSLinux-CPU_CPU_CPUCpuUtil",
            at,
            scale * (25.0 + rng.noise()),
        ),
        metric(
            component,
            "OSLinux-CPU_CPU_CPULoad",
            at,
            scale * (2.0 + 0.1 * rng.noise()),
        ),
    ];
    rows.extend(memory(rng, component, at, memory_fault));
    rows.extend(disks(rng, component, minute, at));
    rows
}

/// The memory metrics of `component` at `at`, tripled during a fault.
fn memory(rng: &mut Lcg, component: &str, at: i64, fault: bool) -> Vec<ReplayMessage> {
    let mut rows = Vec::new();
    for (index, kpi) in MEMORY.iter().enumerate() {
        let base = [50.0, 30.0, 1_000.0, 500.0][index];
        let value = if fault {
            3.0 * base
        } else {
            base + rng.noise()
        };
        rows.push(metric(component, kpi, at, value));
    }
    rows
}

/// The filesystem and disk I/O metrics of `component` in `minute`, at `at`, faults included.
fn disks(rng: &mut Lcg, component: &str, minute: i64, at: i64) -> [ReplayMessage; 2] {
    let filled = if component == "IG01" && minute >= 80 {
        89.0
    } else {
        15.0
    };
    let io = if component == "Tomcat03" && minute == 85 {
        70_000.0
    } else {
        300.0 + 50.0 * rng.noise()
    };
    [
        metric(
            component,
            "OSLinux-OSLinux_FILESYSTEM_-tomcat_FSCapacity",
            at,
            filled,
        ),
        metric(
            component,
            "OSLinux-OSLinux_LOCALDISK_LOCALDISK-sdb_DSKReadWrite",
            at,
            io,
        ),
    ]
}

/// Calls from `caller` to `callee` ending in `minute`, numbered from `first`.
fn calls(
    (caller, callee): (&str, &str),
    minute: i64,
    (first, count): (u64, u64),
    gap: i64,
) -> Vec<ReplayMessage> {
    (0..count)
        .flat_map(|index| {
            let n = first + index;
            let end = T + minute * MINUTE + 2_000 + (n % 50_000) as i64;
            let client_id = format!("c-{n}@{caller}");
            let server_id = format!("{}", 21_030_400_000_000_000_u64 + n);
            [
                span(callee, (&server_id, &client_id), end - 1, 40),
                span(caller, (&client_id, &format!("{}", n + 7)), end, 40 + gap),
            ]
        })
        .collect()
}

/// The spans of `minute`: roots of the Tomcats, Apache to Tomcat and Tomcat to MG calls.
fn spans(rng: &mut Lcg, minute: i64) -> Vec<ReplayMessage> {
    let mut rows = Vec::new();
    let mut n = (minute as u64) * 10_000;
    for (index, tomcat) in TOMCATS.iter().enumerate() {
        let silent = *tomcat == "Tomcat04" && (95..97).contains(&minute);
        let roots = if silent { 0 } else { 10 + rng.next() % 2 };
        for root in 0..roots {
            let id = format!("{}", 31_030_400_000_000_000_u64 + n + root);
            let end = T + minute * MINUTE + 5_000 + (index as i64) * 1_000 + root as i64 * 100;
            rows.push(span(tomcat, (&id, &id), end, 30));
        }
        n += 100;
        if !silent {
            rows.extend(calls(("apache01", tomcat), minute, (n, 5), 20));
        }
        n += 100;
        let mg = if index % 2 == 0 { "MG01" } else { "MG02" };
        rows.extend(calls((tomcat, mg), minute, (n, 5), 10));
        n += 100;
    }
    if minute == 90 {
        rows.extend(calls(("Tomcat01", "MG02"), minute, (n, 10), 1_500));
        rows.extend(calls(("Tomcat02", "MG02"), minute, (n + 100, 10), 1_500));
    }
    rows
}

/// The log lines of `minute`: the Apaches' and the Tomcats', one drop and one stop.
fn lines(rng: &mut Lcg, minute: i64) -> Vec<ReplayMessage> {
    let stopped = (110..112).contains(&minute);
    let mut rows = Vec::new();
    for (index, apache) in ["apache01", "apache02"].iter().enumerate() {
        let dropped = *apache == "apache02" && minute == 100;
        let count = match (stopped, dropped) {
            (true, _) => 0,
            (false, true) => 10,
            (false, false) => 120 + rng.next() % 10,
        };
        for n in 0..count {
            let at = T + minute * MINUTE + 1_000 + index as i64 * 13 + n as i64 * 400;
            rows.push(line(apache, "apache_access_log", at, n as usize));
        }
    }
    for tomcat in TOMCATS {
        let count = if stopped { 0 } else { 30 + rng.next() % 5 };
        for n in 0..count {
            let at = T + minute * MINUTE + 1_500 + n as i64 * 1_700;
            rows.push(line(tomcat, "localhost_access_log", at, n as usize));
        }
    }
    rows
}

/// The stream, in available-time order (stable for equal times).
fn stream() -> Vec<ReplayMessage> {
    let mut rng = Lcg(20_261_216);
    let mut rows = Vec::new();
    for minute in 0..MINUTES {
        for (index, component) in COMPONENTS.iter().enumerate() {
            rows.extend(metrics(
                &mut rng,
                component,
                minute,
                30_000 + index as i64 * 997,
            ));
        }
        rows.extend(spans(&mut rng, minute));
        rows.extend(lines(&mut rng, minute));
    }
    rows.sort_by_key(|message| message.available_time_ms);
    rows
}

fn frozen_detector() -> Detector {
    let table: toml::Table = FROZEN.parse().unwrap();
    let config =
        json!({"name": "frozen", "detector": serde_json::to_value(table).unwrap()["detector"]});
    let config = parse_config(&config.to_string()).unwrap();
    let mut detector = Detector::new(config.as_ref(), T);
    let spreads: SeriesSpreads = COMPONENTS
        .iter()
        .flat_map(|component| MEMORY.map(|kpi| (((*component).to_owned(), kpi.to_owned()), 1.0)))
        .collect();
    assert!(detector.normal_state_needed().is_some());
    detector.load_normal_state(spreads);
    detector
}

/// Each detection as a row would hold it: time, component, evidence.
fn detections() -> Vec<String> {
    let mut detector = frozen_detector();
    let mut clock = i64::MIN;
    stream()
        .iter()
        .flat_map(|message| {
            clock = clock.max(message.available_time_ms);
            detector.observe(clock, message)
        })
        .map(|fired| {
            let component = fired.component.unwrap_or_default();
            format!("{} {component} {}", fired.detected_at_ms, fired.evidence)
        })
        .collect()
}

/// The SHA-256 of the detections, one a line, as the code wrote them before the rule levels.
const PINNED_SHA256: &str = "fdda493d43211cec452bab167f24dd4ddee6d90a99e26eeca70d97c2c0ab09f8";
const PINNED_COUNT: usize = 7;

#[test]
fn the_frozen_experiment_writes_the_detections_it_wrote_before_the_rule_levels() {
    let written = detections();
    let rules: BTreeSet<String> = written
        .iter()
        .map(|row| {
            let evidence: Json = serde_json::from_str(row.splitn(3, ' ').nth(2).unwrap()).unwrap();
            evidence["rule"].as_str().unwrap().to_owned()
        })
        .collect();
    let every_rule = [
        "edge_gap",
        "log_count_drop",
        "rise",
        "robust_z",
        "tier_share",
    ];
    assert_eq!(
        rules.iter().map(String::as_str).collect::<Vec<_>>(),
        every_rule,
        "{written:#?}"
    );
    let sha = format!("{:x}", Sha256::digest(written.join("\n").as_bytes()));
    assert_eq!(
        (written.len(), sha.as_str()),
        (PINNED_COUNT, PINNED_SHA256),
        "{written:#?}"
    );
}
