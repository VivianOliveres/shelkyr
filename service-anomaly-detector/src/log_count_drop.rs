//! The log count drop rule of the `robust_z` method (`.claude/decisions/architecture.md`,
//! 2026-12-16, "The Apaches are detected by a drop of their access-log line count"): a
//! component whose network fails writes fewer lines of its access log, as fewer requests
//! reach it.
//!
//! - A `log_service` row counts when its `log_name` is the rule's and its `cmdb_id` one of
//!   `components`: in the minute of the replay clock when it is read (UTC minutes), which in a
//!   replay is the minute of its available time. No other row counts.
//! - The run covers every minute from the one of its first message on. A covered minute is
//!   judged once, when the replay clock passes its end, whatever the row that brings it there,
//!   for every listed component: its count, 0 for a component without a line. When the clock
//!   jumps, every minute it passes is judged, in order; past the window after the last line
//!   read, a silent minute's reference holds only zeros and decides nothing, so a jump longer
//!   than the window judges only the window before the clock (`LogCountDrop::after`), with the
//!   same decisions and the same state as minute by minute. A minute before the run's first
//!   message is not a value.
//! - The count of minute m is tested against the median of the counts of the component in the
//!   covered minutes of `[m - window_minutes, m)`. With at least `min_points` of them and a
//!   median of at least `min_reference`, the component deviates when the count is at most
//!   `ratio` times the median. The count joins the reference after its test, deviating or
//!   not; older counts are dropped.
//! - Each component that deviates is decided faulty at the clock that closed the minute, with
//!   the rule's `family`, minute after minute and, within a minute, in the order of
//!   `components`. A log that stops decides at each minute until the zeros bring the median
//!   under `min_reference`: one episode, its decisions a minute apart. The end marker judges
//!   nothing (the replay contract): the minute still open at the end of a run is
//!   never judged.
//! - With a `gate` table (`.claude/decisions/architecture.md`, 2026-12-16, "The log count drop
//!   is gated on the Tomcat logs having stopped while the traces go on"), a minute is judged
//!   only when the log collection does not look stopped. The gate counts in the open minute,
//!   over its `components` together, the lines of its `log_name` and the server spans
//!   (`TraceSpan::is_server`); its components need not be the rule's. Each of its two counts
//!   has a quotient: the minute's count over the median of its counts in the same covered
//!   minutes as the rule's reference, with no value short of `min_points` of them or on a
//!   median of 0. When both have a value and the lines' quotient is under the gate's `ratio`
//!   times the spans', the minute decides nothing for any component; its counts, the rule's
//!   and the gate's, join their references all the same. A minute without a line or a span of
//!   the gate (both quotients 0) is judged. The evidence of a decision then adds the two
//!   quotients, `gate_log_quotient` and `gate_span_quotient` (null without a value), and
//!   `gate_ratio`. Without the table, a span changes nothing and the evidence is as before.
//!
//! The decisions go through the episodes of the method (`robust_z.rs`). Nothing here reads the
//! wall clock; the maps are ordered.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::Deserialize;
use serde_json::{Value as Json, json};

use crate::consumer::rfc3339;
use crate::message::{LogService, TraceSpan};
use crate::robust_z::{
    Decision, MS_PER_MINUTE, ParamsError, count, median, minute_of, name, positive, present,
};

/// The rule of the log count drop decisions, in their evidence.
const RULE: &str = "log_count_drop";

/// The `[detector.log_count_drop]` table of a `robust_z` experiment.
#[derive(Clone, Debug, PartialEq)]
pub struct LogCountDropParams {
    /// The family its decisions carry; neither a family of `families` nor a rise rule's.
    pub family: String,
    /// The `log_name` of the lines counted.
    pub log_name: String,
    /// The components whose lines are counted, each once.
    pub components: Vec<String>,
    /// A count deviates when it is at most this times the median; above 0, under 1.
    pub ratio: f64,
    /// The median under which no count is tested, in lines a minute; above 0.
    pub min_reference: f64,
    /// The trailing window of the reference, in minutes; at least 1.
    pub window_minutes: u32,
    /// Covered minutes in the reference before a count is tested; at least 1, at most
    /// `window_minutes`.
    pub min_points: u32,
    /// The gate, `[detector.log_count_drop.gate]`; None when the table has no such table.
    pub gate: Option<LogCountDropGate>,
}

/// The `[detector.log_count_drop.gate]` table.
#[derive(Clone, Debug, PartialEq)]
pub struct LogCountDropGate {
    /// The `log_name` of the lines the gate counts.
    pub log_name: String,
    /// The components whose lines and server spans the gate counts, together, each once.
    pub components: Vec<String>,
    /// A minute is not judged when its lines quotient is under this times its spans
    /// quotient; above 0, under 1.
    pub ratio: f64,
}

/// The gate as written, every value checked by `TryFrom` so that a refusal names its key.
#[derive(Deserialize)]
#[serde(
    deny_unknown_fields,
    expecting = "log_count_drop.gate as a table of log_name, components and ratio"
)]
pub(crate) struct RawGate {
    log_name: Json,
    components: Json,
    ratio: Json,
}

impl TryFrom<RawGate> for LogCountDropGate {
    type Error = ParamsError;

    fn try_from(raw: RawGate) -> Result<Self, ParamsError> {
        Ok(Self {
            log_name: name(&raw.log_name, "log_count_drop.gate.log_name")?,
            components: components(&raw.components, "log_count_drop.gate.components")?,
            ratio: ratio(&raw.ratio, "log_count_drop.gate.ratio")?,
        })
    }
}

/// The table as written, every value checked by `TryFrom` so that a refusal names its key.
#[derive(Deserialize)]
#[serde(
    deny_unknown_fields,
    expecting = "log_count_drop as a table of family, log_name, components, ratio, \
                 min_reference, window_minutes and min_points, and an optional gate"
)]
pub(crate) struct RawLogCountDrop {
    family: Json,
    log_name: Json,
    components: Json,
    ratio: Json,
    min_reference: Json,
    window_minutes: Json,
    min_points: Json,
    #[serde(default, deserialize_with = "present")]
    gate: Option<RawGate>,
}

impl TryFrom<RawLogCountDrop> for LogCountDropParams {
    type Error = ParamsError;

    fn try_from(raw: RawLogCountDrop) -> Result<Self, ParamsError> {
        let params = Self {
            family: name(&raw.family, "log_count_drop.family")?,
            log_name: name(&raw.log_name, "log_count_drop.log_name")?,
            components: components(&raw.components, "log_count_drop.components")?,
            ratio: ratio(&raw.ratio, "log_count_drop.ratio")?,
            min_reference: positive(&raw.min_reference, "log_count_drop.min_reference")?,
            window_minutes: count(&raw.window_minutes, "log_count_drop.window_minutes", 1)?,
            min_points: count(&raw.min_points, "log_count_drop.min_points", 1)?,
            gate: raw.gate.map(LogCountDropGate::try_from).transpose()?,
        };
        if params.min_points > params.window_minutes {
            return Err(ParamsError::PointsAboveWindow {
                key: "log_count_drop.min_points",
                points: params.min_points,
                window: params.window_minutes,
            });
        }
        Ok(params)
    }
}

/// A number above 0 and under 1, at `key`: the rule's ratio at 1 or more would name a
/// component at its usual count, the gate's would hold minutes whose lines keep pace with the
/// spans.
fn ratio(value: &Json, key: &'static str) -> Result<f64, ParamsError> {
    value
        .as_f64()
        .filter(|ratio| *ratio > 0.0 && *ratio < 1.0)
        .ok_or_else(|| ParamsError::Ratio {
            key,
            found: value.to_string(),
        })
}

/// The components as written at `key`: a list of names, not empty, none empty nor twice.
pub(crate) fn components(value: &Json, key: &'static str) -> Result<Vec<String>, ParamsError> {
    let form = || ParamsError::LogComponentsForm {
        key,
        found: value.to_string(),
    };
    let names = value
        .as_array()
        .filter(|names| !names.is_empty())
        .ok_or_else(form)?
        .iter()
        .map(|name| name.as_str().filter(|name| !name.is_empty()))
        .map(|name| name.map(str::to_owned))
        .collect::<Option<Vec<String>>>()
        .ok_or_else(form)?;
    let mut seen = BTreeSet::new();
    if let Some(twice) = names.iter().find(|name| !seen.insert(name.as_str())) {
        return Err(ParamsError::LogComponentTwice {
            key,
            component: twice.clone(),
        });
    }
    Ok(names)
}

/// One listed component.
#[derive(Clone, Debug, PartialEq)]
struct Counted {
    name: String,
    /// Its lines in the open minute.
    lines: u32,
    /// (minute start, count) of its judged minutes, in increasing minute, none older than the
    /// window before the latest judged.
    history: VecDeque<(i64, u32)>,
}

/// A count of a judged minute that deviates.
#[derive(Clone, Copy, Debug, PartialEq)]
struct LowCount {
    count: u32,
    median: f64,
    reference_minutes: usize,
}

/// The trailing window of a reference in milliseconds, and the minutes it needs.
type Window = (i64, usize);

/// The median of the counts of `history` in the window before `minute`, when there are at
/// least the window's minimum of them, and their number; `count` then joins `history` as the
/// count of `minute`, the counts older than the window dropped.
fn joined(
    history: &mut VecDeque<(i64, u32)>,
    minute: i64,
    count: u32,
    (window_ms, min_points): Window,
) -> (Option<f64>, usize) {
    let oldest = minute.saturating_sub(window_ms);
    while history.front().is_some_and(|(at, _)| *at < oldest) {
        history.pop_front();
    }
    let mut reference: Vec<f64> = history.iter().map(|(_, count)| f64::from(*count)).collect();
    history.push_back((minute, count));
    let points = reference.len();
    (
        median(&mut reference).filter(|_| points >= min_points),
        points,
    )
}

/// `count` over `median`; None without a median or on a median of 0, where it says nothing.
fn quotient(count: u32, median: Option<f64>) -> Option<f64> {
    median
        .filter(|median| *median > 0.0)
        .map(|median| f64::from(count) / median)
}

/// The gate: the lines of its log and the server spans of its components, together, in the
/// open minute and in the judged ones.
#[derive(Clone, Debug, PartialEq)]
struct Gate {
    params: LogCountDropGate,
    lines: u32,
    spans: u32,
    /// (minute start, count) of the judged minutes, as a component's history.
    line_history: VecDeque<(i64, u32)>,
    span_history: VecDeque<(i64, u32)>,
}

/// The gate's quotients in a judged minute, each the minute's count over the median of its
/// reference, and its ratio.
#[derive(Clone, Copy, Debug, PartialEq)]
struct GateReading {
    lines: Option<f64>,
    spans: Option<f64>,
    ratio: f64,
}

impl Gate {
    fn new(params: &LogCountDropGate) -> Self {
        Self {
            params: params.clone(),
            lines: 0,
            spans: 0,
            line_history: VecDeque::new(),
            span_history: VecDeque::new(),
        }
    }

    fn read_line(&mut self, line: &LogService) {
        if line.log_name == self.params.log_name && self.params.components.contains(&line.cmdb_id) {
            self.lines = self.lines.saturating_add(1);
        }
    }

    fn read_span(&mut self, span: &TraceSpan) {
        if span.is_server() && self.params.components.contains(&span.cmdb_id) {
            self.spans = self.spans.saturating_add(1);
        }
    }

    /// The reading of `minute`; its counts then join their references.
    fn reading(&mut self, minute: i64, window: Window) -> GateReading {
        let (lines, spans) = (
            std::mem::take(&mut self.lines),
            std::mem::take(&mut self.spans),
        );
        let (lines_median, _) = joined(&mut self.line_history, minute, lines, window);
        let (spans_median, _) = joined(&mut self.span_history, minute, spans, window);
        GateReading {
            lines: quotient(lines, lines_median),
            spans: quotient(spans, spans_median),
            ratio: self.params.ratio,
        }
    }
}

impl GateReading {
    /// The log collection looks stopped: the lines fall under `ratio` times the spans.
    fn stopped(self) -> bool {
        match (self.lines, self.spans) {
            (Some(lines), Some(spans)) => lines < self.ratio * spans,
            _ => false,
        }
    }

    /// The reading in `evidence`, a quotient without a value as null.
    fn write_to(self, evidence: &mut Json) {
        if let Some(fields) = evidence.as_object_mut() {
            fields.insert("gate_log_quotient".into(), json!(self.lines));
            fields.insert("gate_span_quotient".into(), json!(self.spans));
            fields.insert("gate_ratio".into(), json!(self.ratio));
        }
    }
}

/// The rule, with the lines of the open minute and the counts of each component.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LogCountDrop {
    params: LogCountDropParams,
    window_ms: i64,
    min_points: usize,
    /// In the order of `components`.
    components: Vec<Counted>,
    index_of: BTreeMap<String, usize>,
    /// The start of the minute the lines are counted in; None before the run's first message.
    open: Option<i64>,
    gate: Option<Gate>,
}

impl LogCountDrop {
    pub(crate) fn new(params: &LogCountDropParams) -> Self {
        let components: Vec<Counted> = params
            .components
            .iter()
            .map(|name| Counted {
                name: name.clone(),
                lines: 0,
                history: VecDeque::new(),
            })
            .collect();
        let index_of = components
            .iter()
            .enumerate()
            .map(|(index, component)| (component.name.clone(), index))
            .collect();
        Self {
            params: params.clone(),
            window_ms: i64::from(params.window_minutes) * MS_PER_MINUTE,
            // A u32 fits a usize on every target this service builds for.
            min_points: usize::try_from(params.min_points).unwrap_or(usize::MAX),
            components,
            index_of,
            open: None,
            gate: params.gate.as_ref().map(Gate::new),
        }
    }

    /// The decisions on every minute whose end `clock_ms` has passed, minute after minute;
    /// the first call of the run opens the minute of its clock.
    pub(crate) fn advance(&mut self, clock_ms: i64) -> Vec<Decision> {
        let Some(first) = self.open else {
            self.open = Some(minute_of(clock_ms));
            return Vec::new();
        };
        let mut decisions = Vec::new();
        let mut minute = first;
        while clock_ms >= minute.saturating_add(MS_PER_MINUTE) {
            decisions.extend(self.judge(minute));
            minute = self.after(first, minute, clock_ms);
        }
        self.open = Some(minute);
        decisions
    }

    /// The minute to judge after `judged`, the clock at `clock_ms`, `first` being the minute
    /// the lines (and the gate's spans) were read in. The minutes after it are silent: past
    /// its window, a silent minute's reference holds only zeros, under any `min_reference`,
    /// so it decides nothing, and a gate only holds a minute back. Of those, only the window
    /// before the last one is judged, for its zeros to be the reference of the next minute,
    /// the gate's included: a clock that jumps far costs the window, not the jump.
    fn after(&self, first: i64, judged: i64, clock_ms: i64) -> i64 {
        let next = judged.saturating_add(MS_PER_MINUTE);
        if next <= first.saturating_add(self.window_ms) {
            return next;
        }
        let last = minute_of(clock_ms).saturating_sub(MS_PER_MINUTE);
        next.max(last.saturating_sub(self.window_ms))
    }

    /// `line`, read into the open minute: counted when it is of the log and of a listed
    /// component, and by the gate when it is of its log and of one of its components.
    pub(crate) fn read(&mut self, line: &LogService) {
        if let Some(gate) = &mut self.gate {
            gate.read_line(line);
        }
        if line.log_name != self.params.log_name {
            return;
        }
        let counted = self
            .index_of
            .get(&line.cmdb_id)
            .and_then(|index| self.components.get_mut(*index));
        if let Some(component) = counted {
            component.lines = component.lines.saturating_add(1);
        }
    }

    /// `span`, read into the open minute: counted by the gate when it is a server span of one
    /// of its components; without a gate, it changes nothing.
    pub(crate) fn read_span(&mut self, span: &TraceSpan) {
        if let Some(gate) = &mut self.gate {
            gate.read_span(span);
        }
    }

    /// The decisions on `minute`, in the order of the components: none when the gate finds
    /// the log collection stopped, every count joining its reference all the same.
    fn judge(&mut self, minute: i64) -> Vec<Decision> {
        let window = (self.window_ms, self.min_points);
        let reading = self.gate.as_mut().map(|gate| gate.reading(minute, window));
        let low: Vec<(usize, LowCount)> = (0..self.components.len())
            .filter_map(|index| self.test(index, minute).map(|low| (index, low)))
            .collect();
        if reading.is_some_and(GateReading::stopped) {
            return Vec::new();
        }
        low.into_iter()
            .map(|(index, low)| {
                let mut decision = self.decision(index, minute, low);
                reading.inspect(|reading| reading.write_to(&mut decision.evidence));
                decision
            })
            .collect()
    }

    /// The count of component `index` in `minute`, when it deviates; it then joins the
    /// component's reference, deviating or not.
    fn test(&mut self, index: usize, minute: i64) -> Option<LowCount> {
        let window = (self.window_ms, self.min_points);
        let (ratio, min_reference) = (self.params.ratio, self.params.min_reference);
        let component = self.components.get_mut(index)?;
        let count = std::mem::take(&mut component.lines);
        let (median, reference_minutes) = joined(&mut component.history, minute, count, window);
        let median = median?;
        (median >= min_reference && f64::from(count) <= ratio * median).then_some(LowCount {
            count,
            median,
            reference_minutes,
        })
    }

    /// The decision on component `index`, whose count deviates in `minute`.
    fn decision(&self, index: usize, minute: i64, low: LowCount) -> Decision {
        let component = self
            .components
            .get(index)
            .map_or_else(String::new, |component| component.name.clone());
        Decision {
            component,
            family: self.params.family.clone(),
            evidence: json!({
                "family": self.params.family,
                "rule": RULE,
                "minute": rfc3339(minute),
                "log_name": self.params.log_name,
                "count": low.count,
                "median": low.median,
                "ratio": self.params.ratio,
                "min_reference": self.params.min_reference,
                "reference_minutes": low.reference_minutes,
            }),
        }
    }

    /// The counts a component keeps, in order; empty for a component not listed.
    #[cfg(test)]
    fn history(&self, component: &str) -> Vec<(i64, u32)> {
        self.index_of
            .get(component)
            .map(|index| self.components[*index].history.iter().copied().collect())
            .unwrap_or_default()
    }

    /// The gate's (lines, server spans) in the open minute; None without a gate.
    #[cfg(test)]
    fn gate_open(&self) -> Option<(u32, u32)> {
        self.gate.as_ref().map(|gate| (gate.lines, gate.spans))
    }

    /// The gate's (lines, server spans) histories, in order; empty without a gate.
    #[cfg(test)]
    fn gate_history(&self) -> [Vec<(i64, u32)>; 2] {
        self.gate
            .as_ref()
            .map(|gate| {
                [&gate.line_history, &gate.span_history]
                    .map(|history| history.iter().copied().collect())
            })
            .unwrap_or_default()
    }

    /// The gate's (lines, spans) quotients of the open minute, read on a copy so that nothing
    /// is judged; None without a gate or before the run's first message.
    #[cfg(test)]
    fn gate_reading(&self) -> Option<(Option<f64>, Option<f64>)> {
        let mut gate = self.gate.clone()?;
        let reading = gate.reading(self.open?, (self.window_ms, self.min_points));
        Some((reading.lines, reading.spans))
    }

    /// The open minute and the lines each component holds in it, components with none left
    /// out.
    #[cfg(test)]
    fn open_lines(&self) -> (Option<i64>, Vec<(&str, u32)>) {
        let lines = self
            .components
            .iter()
            .filter(|component| component.lines > 0)
            .map(|component| (component.name.as_str(), component.lines))
            .collect();
        (self.open, lines)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use serde_json::json;

    use super::*;
    use crate::detector::{DetectorConfig, Fired};
    use crate::edge_gap::tests::{MG01, TOMCAT02, in_order, when_and_where};
    use crate::message::{Payload, ReplayMessage, Row};
    use crate::robust_z::tests::{
        CPU_FAULT_EVIDENCE, MINUTE, SECOND, T, TOMCAT, USER_TIME, config_of,
        cpu_fault_evidence_with, feed, metric, params, refused, section,
    };
    use crate::robust_z::{EpisodeKey, RobustZ, RobustZParams};
    use crate::tier_share::tests::{detector_section, parsed, served, tier_share_params};

    pub(crate) const APACHE01: &str = "apache01";
    pub(crate) const APACHE02: &str = "apache02";
    const ACCESS_LOG: &str = "apache_access_log";
    const TOMCAT_LOG: &str = "localhost_access_log";

    /// An experiment's canonical JSON with a log count drop that judges a minute against the
    /// one before it, from one line: `[detector.log_count_drop]` of window 1.
    pub(crate) const LOG_COUNT_DROP_EXPERIMENT: &str = r#"{"detector":{"agreeing_series":2,"agreement_minutes":3,"algorithm":"robust_z","episode_key":"component_family","families":{"cpu":["_JVM_CPULoad"]},"log_count_drop":{"components":["apache01","apache02"],"family":"network","log_name":"apache_access_log","min_points":1,"min_reference":1.0,"ratio":0.5,"window_minutes":1},"min_history_minutes":30,"min_points":10,"quiet_minutes":15,"window_minutes":60,"z_min":10.0},"name":"x"}"#;

    fn log_count_drop_params() -> LogCountDropParams {
        LogCountDropParams {
            family: "network".into(),
            log_name: ACCESS_LOG.into(),
            components: vec![APACHE01.into(), APACHE02.into()],
            ratio: 0.5,
            min_reference: 10.0,
            window_minutes: 30,
            min_points: 10,
            gate: None,
        }
    }

    /// The rule of `log_count_drop_params` gated on the access log and the server spans of
    /// Tomcat01 and Tomcat02, at 0.5.
    fn gated_params() -> LogCountDropParams {
        LogCountDropParams {
            gate: Some(LogCountDropGate {
                log_name: TOMCAT_LOG.into(),
                components: vec![TOMCAT.into(), TOMCAT02.into()],
                ratio: 0.5,
            }),
            ..log_count_drop_params()
        }
    }

    // The table.

    fn table() -> Json {
        json!({"family": "network", "log_name": ACCESS_LOG, "components": [APACHE01, APACHE02],
               "ratio": 0.5, "min_reference": 10.0, "window_minutes": 30, "min_points": 10})
    }

    fn with_key(key: &str, value: Option<Json>) -> Json {
        let mut table = table();
        match value {
            Some(value) => table[key] = value,
            None => drop(table.as_object_mut().unwrap().remove(key)),
        }
        table
    }

    fn read_rule(section: &Json) -> Option<LogCountDropParams> {
        match config_of(section) {
            Ok(Some(DetectorConfig::RobustZ(read))) => read.log_count_drop,
            other => panic!("{section}: expected robust_z, got {other:?}"),
        }
    }

    fn refused_table(table: Json) -> String {
        refused(&[("log_count_drop", Some(table))])
    }

    #[test]
    fn the_log_count_drop_table_is_read_with_its_values_and_is_optional() {
        let section = section(&[("log_count_drop", Some(table()))]);
        assert_eq!(read_rule(&section), Some(log_count_drop_params()));
        assert_eq!(read_rule(&crate::robust_z::tests::section(&[])), None);
    }

    #[test]
    fn each_invalid_log_count_drop_value_is_refused_naming_its_key() {
        let invalid = [
            ("family", vec![json!(""), json!(3), json!(null)]),
            ("log_name", vec![json!(""), json!(["apache_access_log"])]),
            (
                "ratio",
                vec![json!(0), json!(1), json!(1.5), json!(-0.3), json!("0.3")],
            ),
            ("min_reference", vec![json!(0), json!(-100.0), json!("100")]),
            ("window_minutes", vec![json!(0), json!(1.5)]),
            ("min_points", vec![json!(0), json!("10")]),
            (
                "components",
                vec![
                    json!([]),
                    json!(APACHE01),
                    json!([APACHE01, ""]),
                    json!([APACHE01, 2]),
                    json!(null),
                ],
            ),
        ];
        let cases = invalid
            .into_iter()
            .flat_map(|(key, values)| values.into_iter().map(move |value| (key, value)));
        for (key, value) in cases {
            let message = refused_table(with_key(key, Some(value.clone())));
            let expected = format!("log_count_drop.{key} = {value}: expected");
            assert!(message.starts_with(&expected), "{message}");
        }
    }

    #[test]
    fn a_component_listed_twice_is_refused_naming_it() {
        let twice = with_key("components", Some(json!([APACHE01, APACHE02, APACHE01])));
        let message = refused_table(twice);
        assert!(
            message.starts_with(
                "log_count_drop.components names apache01 twice: expected each component once"
            ),
            "{message}"
        );
    }

    #[test]
    fn the_extreme_log_count_drop_values_allowed_are_accepted() {
        let mut table = table();
        for (key, value) in [
            ("ratio", json!(0.001)),
            ("min_reference", json!(0.001)),
            ("window_minutes", json!(1)),
            ("min_points", json!(1)),
            ("components", json!([APACHE02])),
        ] {
            table[key] = value;
        }
        let read = read_rule(&section(&[("log_count_drop", Some(table.clone()))])).unwrap();
        let values = (
            read.ratio,
            read.min_reference,
            read.window_minutes,
            read.min_points,
        );
        assert_eq!(values, (0.001, 0.001, 1, 1));
        assert_eq!(read.components, [APACHE02]);
        table["ratio"] = json!(0.999);
        let read = read_rule(&section(&[("log_count_drop", Some(table))])).unwrap();
        assert_eq!(read.ratio, 0.999);
    }

    #[test]
    fn log_count_drop_min_points_may_equal_the_window_but_not_exceed_it() {
        let mut table = table();
        table["min_points"] = json!(30);
        let read = read_rule(&section(&[("log_count_drop", Some(table.clone()))]));
        assert_eq!(read.map(|rule| rule.min_points), Some(30));
        table["min_points"] = json!(31);
        let message = refused_table(table);
        assert!(
            message.starts_with(
                "log_count_drop.min_points = 31: expected at most window_minutes (30)"
            ),
            "{message}"
        );
    }

    #[test]
    fn an_unknown_or_missing_log_count_drop_key_or_a_table_of_another_form_is_refused() {
        let message = refused_table(with_key("tiers", Some(json!({}))));
        assert!(message.contains("unknown field `tiers`"), "{message}");
        let message = refused_table(with_key("log_name", None));
        assert!(message.contains("missing field `log_name`"), "{message}");
        for table in [json!(null), json!(["network"])] {
            let message = refused_table(table);
            let expected = "expected log_count_drop as a table of family, log_name, components, \
                            ratio, min_reference, window_minutes and min_points, and an \
                            optional gate";
            assert!(message.ends_with(expected), "{message}");
        }
    }

    // The gate's table.

    fn gate_table() -> Json {
        json!({"log_name": TOMCAT_LOG, "components": [TOMCAT, TOMCAT02], "ratio": 0.5})
    }

    /// The rule's table with `gate`.
    fn gated_table(gate: Json) -> Json {
        with_key("gate", Some(gate))
    }

    fn with_gate_key(key: &str, value: Option<Json>) -> Json {
        let mut gate = gate_table();
        match value {
            Some(value) => gate[key] = value,
            None => drop(gate.as_object_mut().unwrap().remove(key)),
        }
        gated_table(gate)
    }

    #[test]
    fn the_gate_is_read_with_its_values_and_its_components_need_not_be_the_rule_s() {
        let section = section(&[("log_count_drop", Some(gated_table(gate_table())))]);
        assert_eq!(read_rule(&section), Some(gated_params()));
        assert_eq!(
            read_rule(&section).unwrap().components,
            [APACHE01, APACHE02]
        );
        assert_eq!(
            read_rule(&crate::robust_z::tests::section(&[(
                "log_count_drop",
                Some(table())
            )]))
            .unwrap()
            .gate,
            None
        );
    }

    #[test]
    fn each_invalid_gate_value_is_refused_naming_its_key() {
        let invalid = [
            ("log_name", vec![json!(""), json!(3), json!([TOMCAT_LOG])]),
            (
                "ratio",
                vec![json!(0), json!(1), json!(1.5), json!(-0.5), json!("0.5")],
            ),
            (
                "components",
                vec![
                    json!([]),
                    json!(TOMCAT),
                    json!([TOMCAT, ""]),
                    json!([TOMCAT, 2]),
                ],
            ),
        ];
        let cases = invalid
            .into_iter()
            .flat_map(|(key, values)| values.into_iter().map(move |value| (key, value)));
        for (key, value) in cases {
            let message = refused_table(with_gate_key(key, Some(value.clone())));
            let expected = format!("log_count_drop.gate.{key} = {value}: expected");
            assert!(message.starts_with(&expected), "{message}");
        }
    }

    #[test]
    fn a_gate_component_listed_twice_is_refused_naming_it() {
        let twice = with_gate_key("components", Some(json!([TOMCAT, TOMCAT02, TOMCAT])));
        let message = refused_table(twice);
        assert!(
            message.starts_with(
                "log_count_drop.gate.components names Tomcat01 twice: expected each component \
                 once"
            ),
            "{message}"
        );
    }

    #[test]
    fn the_extreme_gate_ratios_allowed_are_accepted() {
        for ratio in [0.001, 0.999] {
            let gate = with_gate_key("ratio", Some(json!(ratio)));
            let read = read_rule(&section(&[("log_count_drop", Some(gate))]));
            assert_eq!(
                read.and_then(|rule| rule.gate).map(|gate| gate.ratio),
                Some(ratio)
            );
        }
    }

    #[test]
    fn an_unknown_or_missing_gate_key_or_a_gate_of_another_form_is_refused() {
        let message = refused_table(with_gate_key("min_points", Some(json!(10))));
        assert!(message.contains("unknown field `min_points`"), "{message}");
        for key in ["log_name", "components", "ratio"] {
            let message = refused_table(with_gate_key(key, None));
            assert!(
                message.contains(&format!("missing field `{key}`")),
                "{message}"
            );
        }
        for gate in [json!(null), json!([TOMCAT]), json!(0.5)] {
            let message = refused_table(gated_table(gate));
            let expected = "expected log_count_drop.gate as a table of log_name, components and \
                            ratio";
            assert!(message.ends_with(expected), "{message}");
        }
    }

    #[test]
    fn a_log_count_drop_family_of_families_or_of_the_rise_rule_is_refused() {
        let message = refused_table(with_key("family", Some(json!("cpu"))));
        assert!(
            message.starts_with(
                "log_count_drop.family = cpu is the name of a family of families: expected \
                 another name"
            ),
            "{message}"
        );
        let rise = json!({"family": "disk_fill", "suffix": "_FSFree", "rise_min": 5.0,
                          "within_minutes": 5});
        let taken = with_key("family", Some(json!("disk_fill")));
        let message = refused(&[
            ("rise", Some(rise.clone())),
            ("log_count_drop", Some(taken.clone())),
        ]);
        assert!(
            message.starts_with(
                "log_count_drop.family = disk_fill is the family of the rise rule: expected \
                 another name"
            ),
            "{message}"
        );
        // The second rule of an array, as the first.
        let rises = json!([{"family": "disk_io", "suffix": "_DSKReadWrite", "rise_min": 20000.0,
                           "within_minutes": 5}, rise]);
        let second = refused(&[("rise", Some(rises)), ("log_count_drop", Some(taken))]);
        assert_eq!(second, message);
    }

    #[test]
    fn the_three_network_rules_may_share_their_family() {
        let edge_gap = json!({"family": "network", "limit_ms": 500.0, "min_calls": 10,
                              "min_edges": 2, "pairing_minutes": 10});
        let tier_share = json!({"family": "network", "z_min": 10.0, "window_minutes": 30,
                                "min_points": 10, "min_tier_spans": 20,
                                "tiers": {"tomcat": [TOMCAT, TOMCAT02]}});
        let all = section(&[
            ("edge_gap", Some(edge_gap)),
            ("tier_share", Some(tier_share)),
            ("log_count_drop", Some(table())),
        ]);
        let read = match config_of(&all) {
            Ok(Some(DetectorConfig::RobustZ(read))) => read,
            other => panic!("expected robust_z, got {other:?}"),
        };
        let families = [
            read.edge_gap.map(|rule| rule.family),
            read.tier_share.map(|rule| rule.family),
            read.log_count_drop.map(|rule| rule.family),
        ];
        assert_eq!(
            families,
            [
                Some("network".to_owned()),
                Some("network".to_owned()),
                Some("network".to_owned())
            ]
        );
    }

    // Lines in production shape: a log id, a source timestamp in seconds (the request's start,
    // cut to the second), available at the request's end, a synthetic line.

    /// Line `n` of `log_name` of `component`, available at `available_ms`.
    pub(crate) fn line(
        component: &str,
        log_name: &str,
        n: usize,
        available_ms: i64,
    ) -> ReplayMessage {
        let event_ms = (available_ms - 42).div_euclid(SECOND) * SECOND;
        let row = LogService {
            log_id: format!("log-{n}"),
            timestamp: event_ms / SECOND,
            cmdb_id: component.into(),
            log_name: log_name.into(),
            value: r#"IPAddress "POST /svc/api/op1.do HTTP/1.1" 200 64 "-" "Client2/1.2.3 (api_url 42000 0"#
                .into(),
        };
        let mut message = metric(component, USER_TIME, event_ms, 0.0);
        message.available_time_ms = available_ms;
        message.payload = Payload::Row(Row::LogService(row));
        message
    }

    /// The access-log lines of `counts` (component, lines) in the minute from `minute`, a tenth
    /// of a second apart from its first second, numbered from `first`.
    pub(crate) fn written(minute: i64, first: usize, counts: &[(&str, u32)]) -> Vec<ReplayMessage> {
        let components = counts
            .iter()
            .flat_map(|(component, lines)| std::iter::repeat_n(*component, *lines as usize));
        (0..)
            .zip(components)
            .map(|(index, component)| {
                let available = minute + SECOND + index as i64 * 100;
                line(component, ACCESS_LOG, first + index, available)
            })
            .collect()
    }

    /// The start of minute `index` from T.
    fn after(index: usize) -> i64 {
        T + index as i64 * MINUTE
    }

    /// `minutes` minutes from T in which each Apache writes `cycle`'s counts in turn.
    fn baseline_of(minutes: usize, cycle: &[u32]) -> Vec<ReplayMessage> {
        (0..minutes)
            .flat_map(|index| {
                let lines = cycle[index % cycle.len()];
                written(
                    after(index),
                    index * 100,
                    &[(APACHE01, lines), (APACHE02, lines)],
                )
            })
            .collect()
    }

    /// `minutes` minutes of 20 lines a minute from each Apache.
    fn baseline(minutes: usize) -> Vec<ReplayMessage> {
        baseline_of(minutes, &[20])
    }

    fn rule() -> LogCountDrop {
        LogCountDrop::new(&log_count_drop_params())
    }

    /// What `rule` decides on `messages`, each read at its available time, as the method
    /// hands it a log line or a span.
    fn drive(rule: &mut LogCountDrop, messages: &[ReplayMessage]) -> Vec<Decision> {
        let mut decisions = Vec::new();
        for message in messages {
            decisions.extend(rule.advance(message.available_time_ms));
            hand(rule, message);
        }
        decisions
    }

    /// `message`, read by `rule` when it is a log line or a span.
    fn hand(rule: &mut LogCountDrop, message: &ReplayMessage) {
        match &message.payload {
            Payload::Row(Row::LogService(line)) => rule.read(line),
            Payload::Row(Row::TraceSpan(span)) => rule.read_span(span),
            _ => {}
        }
    }

    /// (minute, component) of each of `decisions`.
    fn decided(decisions: &[Decision]) -> Vec<(String, String)> {
        decisions
            .iter()
            .map(|decision| {
                let minute = decision.evidence["minute"]
                    .as_str()
                    .unwrap_or("")
                    .to_owned();
                (minute, decision.component.clone())
            })
            .collect()
    }

    /// The components `rule` decides on the minute of `counts` after `messages`, when the
    /// clock reaches its end.
    fn decided_on(
        rule: &mut LogCountDrop,
        messages: &[ReplayMessage],
        minute: usize,
        counts: &[(&str, u32)],
    ) -> Vec<String> {
        assert_eq!(decided(&drive(rule, messages)), []);
        assert_eq!(
            decided(&drive(rule, &written(after(minute), 10_000, counts))),
            []
        );
        rule.advance(after(minute + 1))
            .into_iter()
            .map(|decision| decision.component)
            .collect()
    }

    #[test]
    fn only_lines_of_the_log_of_a_listed_component_count() {
        let mut rule = rule();
        let messages = [
            line(APACHE01, ACCESS_LOG, 1, T + SECOND),
            line(APACHE01, "error", 2, T + SECOND),
            line(TOMCAT, ACCESS_LOG, 3, T + SECOND),
            line(APACHE02, ACCESS_LOG, 4, T + 2 * SECOND),
            line(APACHE02, ACCESS_LOG, 5, T + 3 * SECOND),
            metric(APACHE01, USER_TIME, T + 4 * SECOND, 40.0),
        ];
        drive(&mut rule, &messages);
        assert_eq!(
            rule.open_lines(),
            (Some(T), vec![(APACHE01, 1), (APACHE02, 2)])
        );
    }

    #[test]
    fn a_minute_is_judged_once_when_the_clock_passes_its_end() {
        let mut rule = rule();
        drive(&mut rule, &baseline(12));
        drive(
            &mut rule,
            &written(after(12), 10_000, &[(APACHE01, 2), (APACHE02, 20)]),
        );
        assert_eq!(decided(&rule.advance(after(13) - 1)), [], "not yet");
        let expected = [("2021-03-04T02:12:00.000Z".to_owned(), APACHE01.to_owned())];
        assert_eq!(decided(&rule.advance(after(13))), expected);
        assert_eq!(decided(&rule.advance(after(13))), [], "judged");
        assert_eq!(
            decided(&rule.advance(after(13) + 59 * SECOND)),
            [],
            "judged"
        );
        assert_eq!(rule.history(APACHE01).last(), Some(&(after(12), 2)));
    }

    #[test]
    fn a_minute_without_a_line_counts_0_and_can_be_decided() {
        let mut rule = rule();
        drive(&mut rule, &baseline(12));
        let decisions = rule.advance(after(13));
        assert_eq!(
            decisions
                .iter()
                .map(|decision| decision.component.as_str())
                .collect::<Vec<_>>(),
            [APACHE01, APACHE02]
        );
        assert_eq!(decisions[0].evidence["count"], json!(0));
        assert_eq!(rule.history(APACHE02).last(), Some(&(after(12), 0)));
    }

    #[test]
    fn every_minute_a_jump_of_the_clock_passes_is_judged_in_order() {
        let mut rule = rule();
        drive(&mut rule, &baseline(12));
        drive(
            &mut rule,
            &written(after(12), 10_000, &[(APACHE01, 2), (APACHE02, 20)]),
        );
        let decisions = rule.advance(after(15) + 10 * SECOND);
        let at = |minute: &str, component: &str| {
            (
                format!("2021-03-04T02:{minute}:00.000Z"),
                component.to_owned(),
            )
        };
        let expected = [
            at("12", APACHE01),
            at("13", APACHE01),
            at("13", APACHE02),
            at("14", APACHE01),
            at("14", APACHE02),
        ];
        assert_eq!(decided(&decisions), expected);
        let judged: Vec<i64> = rule.history(APACHE02).iter().map(|(at, _)| *at).collect();
        assert_eq!(
            judged[10..],
            [after(10), after(11), after(12), after(13), after(14)]
        );
        assert_eq!(rule.open_lines(), (Some(after(15)), vec![]));
    }

    #[test]
    fn the_run_covers_the_minutes_from_the_one_of_its_first_message() {
        let mut rule = rule();
        assert_eq!(rule.open_lines(), (None, vec![]));
        // The first message of the run, of another signal, half a minute in.
        let first = metric(MG01, USER_TIME, T + 30 * SECOND, 40.0);
        drive(&mut rule, &[first]);
        assert_eq!(rule.open_lines(), (Some(T), vec![]));
        assert_eq!(rule.advance(after(2)), []);
        assert_eq!(rule.history(APACHE01), [(T, 0), (after(1), 0)]);
    }

    #[test]
    fn minutes_before_the_run_s_first_message_are_not_values() {
        // Nine minutes covered: the window of 30 reaches before T, and that is no point.
        let mut rule = rule();
        drive(&mut rule, &baseline(9));
        assert_eq!(rule.advance(after(10)), []);
        assert_eq!(rule.history(APACHE01).len(), 10);
    }

    #[test]
    fn a_count_is_tested_on_min_points_covered_minutes_and_not_fewer() {
        let none = decided_on(&mut rule(), &baseline(9), 9, &[]);
        assert_eq!(none, Vec::<String>::new());
        let both = decided_on(&mut rule(), &baseline(10), 10, &[]);
        assert_eq!(both, [APACHE01, APACHE02]);
    }

    #[test]
    fn a_median_exactly_at_min_reference_is_tested_and_one_under_it_is_not() {
        let at = decided_on(&mut rule(), &baseline_of(12, &[10]), 12, &[]);
        assert_eq!(at, [APACHE01, APACHE02]);
        // Six minutes of 9 and six of 10: a median of 9.5.
        let under = decided_on(&mut rule(), &baseline_of(12, &[9, 10]), 12, &[]);
        assert_eq!(under, Vec::<String>::new());
    }

    #[test]
    fn a_count_exactly_at_ratio_times_the_median_deviates_and_one_more_does_not() {
        let counts = [(APACHE01, 10), (APACHE02, 11)];
        assert_eq!(
            decided_on(&mut rule(), &baseline(12), 12, &counts),
            [APACHE01]
        );
    }

    #[test]
    fn a_count_is_tested_against_the_minutes_before_it_then_joins_them() {
        let mut params = log_count_drop_params();
        (params.min_points, params.min_reference) = (1, 15.0);
        let mut rule = LogCountDrop::new(&params);
        // Against 20 alone: decided; with itself the median would be 10, under 15.
        let decisions = decided_on(&mut rule, &written(T, 0, &[(APACHE01, 20)]), 1, &[]);
        assert_eq!(decisions, [APACHE01]);
        assert_eq!(rule.history(APACHE01), [(T, 20), (after(1), 0)]);
        // In the reference of the next minute, deviating as it was: a median of 10.
        assert_eq!(rule.advance(after(3)), []);
    }

    #[test]
    fn the_reference_is_the_window_before_the_minute_its_first_minute_included() {
        let mut params = log_count_drop_params();
        (params.window_minutes, params.min_points) = (3, 3);
        let mut rule = LogCountDrop::new(&params);
        let decisions = decided_on(&mut rule, &baseline(3), 3, &[]);
        assert_eq!(decisions, [APACHE01, APACHE02]);
        assert_eq!(rule.advance(after(5)).len(), 2, "against 20, 20 and 0");
        let kept: Vec<i64> = rule.history(APACHE01).iter().map(|(at, _)| *at).collect();
        assert_eq!(kept, [after(1), after(2), after(3), after(4)]);
    }

    #[test]
    fn a_silence_longer_than_the_window_is_judged_as_minute_by_minute() {
        let mut short = log_count_drop_params();
        (short.window_minutes, short.min_points) = (1, 1);
        let mut gated_short = gated_params();
        (gated_short.window_minutes, gated_short.min_points) = (1, 1);
        let gated_baseline = gated_minutes(0..12, (20, (10, 10), (10, 10)));
        let runs = [
            (log_count_drop_params(), baseline(12)),
            (short, baseline(12)),
            (gated_params(), gated_baseline.clone()),
            (gated_short, gated_baseline),
        ];
        for (params, baseline) in runs {
            let mut stepped = LogCountDrop::new(&params);
            drive(&mut stepped, &baseline);
            let drop = written(after(12), 10_000, &[(APACHE01, 2), (APACHE02, 20)]);
            drive(&mut stepped, &drop);
            let mut jumped = stepped.clone();
            let end = after(200) + 30 * SECOND;
            let mut by_minute: Vec<Decision> = (13..=200)
                .flat_map(|minute| stepped.advance(after(minute)))
                .collect();
            by_minute.extend(stepped.advance(end));
            let at_once = jumped.advance(end);
            assert!(!at_once.is_empty(), "{params:?}");
            assert_eq!(decided(&at_once), decided(&by_minute), "{params:?}");
            assert_eq!(jumped, stepped, "{params:?}");
        }
    }

    #[test]
    fn a_stopped_log_is_decided_until_the_median_falls_under_min_reference() {
        let mut rule = rule();
        drive(&mut rule, &baseline(30));
        let decisions: Vec<Decision> = (31..=120)
            .flat_map(|minute| rule.advance(after(minute)))
            .collect();
        let of_one: Vec<&Decision> = decisions
            .iter()
            .filter(|decision| decision.component == APACHE01)
            .collect();
        // Up to 15 zeros among the 30 minutes, the median is 20 or, at 15, 10: 16 minutes.
        assert_eq!(of_one.len(), 16);
        assert_eq!(of_one[15].evidence["minute"], "2021-03-04T02:45:00.000Z");
        assert_eq!(of_one[15].evidence["median"], json!(10.0));
        assert_eq!(decisions.len(), 32);
    }

    // The gate.

    /// The counts of a minute for the gated rule: the lines of each Apache's access log, the
    /// Tomcat access-log lines of Tomcat01 and Tomcat02, their server spans.
    type GatedCounts = (u32, (u32, u32), (u32, u32));

    /// Minute `index` from T with `counts`, in the order available: the Apache lines from its
    /// first second, the server spans from the same second, the Tomcat lines from its 30th.
    fn gated_minute(index: usize, counts: GatedCounts) -> Vec<ReplayMessage> {
        let (apaches, (lines01, lines02), (spans01, spans02)) = counts;
        let minute = after(index);
        let first = index * 1_000;
        let mut messages = written(minute, first, &[(APACHE01, apaches), (APACHE02, apaches)]);
        messages.extend(served(
            minute,
            first,
            &[(TOMCAT, spans01), (TOMCAT02, spans02)],
        ));
        let tomcats = std::iter::repeat_n(TOMCAT, lines01 as usize)
            .chain(std::iter::repeat_n(TOMCAT02, lines02 as usize));
        let start = minute + 30 * SECOND;
        messages.extend((0..).zip(tomcats).map(|(n, component)| {
            line(
                component,
                TOMCAT_LOG,
                first + 500 + n,
                start + n as i64 * 100,
            )
        }));
        in_order(messages)
    }

    /// The minutes of `indices` from T, each with `counts`.
    fn gated_minutes(indices: std::ops::Range<usize>, counts: GatedCounts) -> Vec<ReplayMessage> {
        indices
            .flat_map(|index| gated_minute(index, counts))
            .collect()
    }

    /// Twelve minutes of 20 lines from each Apache, 10 Tomcat lines and 10 server spans from
    /// each of Tomcat01 and Tomcat02 (20 lines and 20 spans for the gate), then minute 12 with
    /// `counts`.
    fn after_gated_baseline(counts: GatedCounts) -> Vec<ReplayMessage> {
        let mut messages = gated_minutes(0..12, (20, (10, 10), (10, 10)));
        messages.extend(gated_minute(12, counts));
        messages
    }

    /// The components the rule of `params` decides on `messages`, the clock then at the end
    /// of minute 12.
    fn decided_with(params: &LogCountDropParams, messages: &[ReplayMessage]) -> Vec<String> {
        let mut rule = LogCountDrop::new(params);
        let mut decisions = drive(&mut rule, messages);
        decisions.extend(rule.advance(after(13)));
        decisions
            .into_iter()
            .map(|decision| decision.component)
            .collect()
    }

    const BOTH: [&str; 2] = [APACHE01, APACHE02];

    #[test]
    fn the_gate_counts_its_log_s_lines_and_the_server_spans_of_its_components_only() {
        use crate::edge_gap::tests::{numbered, span_message};
        let mut rule = LogCountDrop::new(&gated_params());
        let messages = [
            line(TOMCAT, TOMCAT_LOG, 1, T + SECOND),
            line(TOMCAT02, TOMCAT_LOG, 2, T + SECOND),
            line(TOMCAT, "gc", 3, T + SECOND),
            line(APACHE01, TOMCAT_LOG, 4, T + SECOND),
            // A server span (a callee's), a root, a span inside a component, another
            // component's server span.
            served(T + SECOND, 5, &[(TOMCAT02, 1)]).remove(0),
            span_message(TOMCAT, (&numbered(6), &numbered(6)), T + 2 * SECOND, 5),
            span_message(TOMCAT, (&numbered(7), &numbered(8)), T + 2 * SECOND, 5),
            served(T + 3 * SECOND, 9, &[(MG01, 1)]).remove(0),
        ];
        drive(&mut rule, &messages);
        assert_eq!(rule.gate_open(), Some((2, 2)));
        assert_eq!(
            rule.open_lines(),
            (Some(T), vec![]),
            "the rule counts its own log"
        );
        assert_eq!(
            LogCountDrop::new(&log_count_drop_params()).gate_open(),
            None
        );
    }

    #[test]
    fn every_log_stopping_while_the_spans_go_on_decides_nothing() {
        // Every day's 23:55 and 03-04 19:06: the Apache and the Tomcat lines stop, the spans
        // go on.
        let messages = after_gated_baseline((0, (0, 0), (10, 10)));
        assert_eq!(
            decided_with(&gated_params(), &messages),
            Vec::<String>::new()
        );
        assert_eq!(decided_with(&log_count_drop_params(), &messages), BOTH);
    }

    #[test]
    fn every_log_stopping_decides_nothing_through_the_whole_stop() {
        let mut rule = LogCountDrop::new(&gated_params());
        let mut messages = gated_minutes(0..30, (20, (10, 10), (10, 10)));
        messages.extend(gated_minutes(30..120, (0, (0, 0), (10, 10))));
        let mut decisions = drive(&mut rule, &messages);
        decisions.extend(rule.advance(after(120)));
        assert_eq!(decided(&decisions), []);
    }

    #[test]
    fn an_apache_drop_while_the_tomcat_lines_and_spans_go_on_is_decided() {
        let messages = after_gated_baseline((2, (10, 10), (10, 10)));
        assert_eq!(decided_with(&gated_params(), &messages), BOTH);
    }

    #[test]
    fn a_system_wide_drop_of_the_tomcat_lines_and_spans_together_is_decided() {
        // Lines and spans at a tenth of their medians: both quotients 0.1.
        let messages = after_gated_baseline((2, (1, 1), (1, 1)));
        assert_eq!(decided_with(&gated_params(), &messages), BOTH);
    }

    #[test]
    fn a_lines_quotient_exactly_at_ratio_times_the_spans_one_judges_and_one_under_does_not() {
        // 10 lines against a median of 20: 0.5, against 20 spans out of 20: 0.5 times 1.
        let at = after_gated_baseline((0, (5, 5), (10, 10)));
        assert_eq!(decided_with(&gated_params(), &at), BOTH);
        let under = after_gated_baseline((0, (5, 4), (10, 10)));
        assert_eq!(decided_with(&gated_params(), &under), Vec::<String>::new());
    }

    #[test]
    fn a_zero_median_of_the_lines_or_of_the_spans_does_not_hold_the_rule_back() {
        // No Tomcat line in the reference: the lines quotient has no value.
        let mut messages = gated_minutes(0..12, (20, (0, 0), (10, 10)));
        messages.extend(gated_minute(12, (0, (0, 0), (10, 10))));
        assert_eq!(decided_with(&gated_params(), &messages), BOTH);
        // No span in the reference: the spans quotient has no value, the spans of the minute
        // nothing to compare with.
        let mut messages = gated_minutes(0..12, (20, (10, 10), (0, 0)));
        messages.extend(gated_minute(12, (0, (0, 0), (1, 0))));
        assert_eq!(decided_with(&gated_params(), &messages), BOTH);
    }

    #[test]
    fn a_minute_without_line_or_span_is_judged() {
        // Every telemetry of the gate stops: both quotients 0, not under 0.5 times 0.
        let messages = after_gated_baseline((0, (0, 0), (0, 0)));
        assert_eq!(decided_with(&gated_params(), &messages), BOTH);
    }

    #[test]
    fn the_gate_s_reference_has_the_rule_s_minutes_and_no_quotient_short_of_min_points() {
        let mut rule = LogCountDrop::new(&gated_params());
        drive(&mut rule, &gated_minutes(0..9, (20, (10, 10), (10, 10))));
        drive(&mut rule, &gated_minute(9, (0, (0, 0), (10, 10))));
        // Minute 9, open, has 9 minutes before it: under min_points, no quotient.
        assert_eq!(rule.gate_reading(), Some((None, None)));
        drive(&mut rule, &gated_minute(10, (20, (5, 5), (10, 10))));
        // Minute 10 has 10: lines 10 against a median of 20, spans 20 against 20.
        assert_eq!(rule.gate_reading(), Some((Some(0.5), Some(1.0))));
        let [lines, spans] = rule.gate_history();
        let expected: Vec<(i64, u32)> = (0..10)
            .map(|index| (after(index), if index < 9 { 20 } else { 0 }))
            .collect();
        assert_eq!(lines, expected);
        let minutes =
            |history: &[(i64, u32)]| -> Vec<i64> { history.iter().map(|(at, _)| *at).collect() };
        assert_eq!(minutes(&spans), minutes(&rule.history(APACHE01)));
        assert_eq!(minutes(&lines), minutes(&rule.history(APACHE01)));
    }

    #[test]
    fn the_counts_of_a_minute_the_gate_holds_join_every_history() {
        let mut rule = LogCountDrop::new(&gated_params());
        let messages = after_gated_baseline((0, (0, 0), (10, 10)));
        assert_eq!(decided(&drive(&mut rule, &messages)), []);
        assert_eq!(decided(&rule.advance(after(13))), [], "held");
        let [lines, spans] = rule.gate_history();
        assert_eq!(
            (lines.last(), spans.last()),
            (Some(&(after(12), 0)), Some(&(after(12), 20)))
        );
        assert_eq!(rule.history(APACHE01).last(), Some(&(after(12), 0)));
        assert_eq!(rule.gate_open(), Some((0, 0)));
    }

    #[test]
    fn each_minute_a_jump_of_the_clock_closes_is_gated_on_its_own_counts() {
        let mut rule = LogCountDrop::new(&gated_params());
        // Minute 12: lines stopped, spans going on; minute 13: nothing at all.
        let messages = after_gated_baseline((0, (0, 0), (10, 10)));
        assert_eq!(decided(&drive(&mut rule, &messages)), []);
        let decisions = rule.advance(after(14) + 10 * SECOND);
        let at_13 = |component: &str| ("2021-03-04T02:13:00.000Z".to_owned(), component.to_owned());
        assert_eq!(decided(&decisions), [at_13(APACHE01), at_13(APACHE02)]);
    }

    #[test]
    fn without_the_gate_spans_change_nothing() {
        let messages = after_gated_baseline((0, (0, 0), (10, 10)));
        let lines: Vec<ReplayMessage> = messages
            .iter()
            .filter(|message| matches!(message.payload, Payload::Row(Row::LogService(_))))
            .cloned()
            .collect();
        let run = |messages: &[ReplayMessage]| {
            let mut rule = rule();
            let mut decisions = drive(&mut rule, messages);
            decisions.extend(rule.advance(after(13)));
            (decided(&decisions), rule)
        };
        let (with_spans, lines_only) = (run(&messages), run(&lines));
        assert_eq!(with_spans.0.len(), 2);
        assert_eq!(with_spans, lines_only);
    }

    // Through the method.

    /// The test parameters with the log count drop, grouped by component and family.
    fn method_params() -> RobustZParams {
        let mut params = params();
        params.episode_key = EpisodeKey::ComponentFamily;
        params.log_count_drop = Some(log_count_drop_params());
        params
    }

    #[test]
    fn a_stopped_log_is_one_detection_per_component_and_then_no_more() {
        let mut method = RobustZ::new(&method_params());
        assert_eq!(feed(&mut method, &baseline(30)), []);
        // The log stops; the clock moves on, a row of another signal each minute for 3 hours.
        let rows: Vec<ReplayMessage> = (30..210)
            .map(|minute| metric(MG01, USER_TIME, after(minute) + 250, 40.0))
            .collect();
        let fired = feed(&mut method, &rows);
        let expected = [
            (after(31) + 250, Some(APACHE01)),
            (after(31) + 250, Some(APACHE02)),
        ];
        assert_eq!(when_and_where(&fired), expected);
    }

    #[test]
    fn a_row_of_another_signal_closes_the_minute_at_its_clock() {
        let mut method = RobustZ::new(&method_params());
        let mut messages = baseline(12);
        messages.extend(written(after(12), 10_000, &[(APACHE01, 2), (APACHE02, 20)]));
        messages.push(metric(MG01, USER_TIME, after(13) - 1, 40.0));
        assert_eq!(feed(&mut method, &messages), []);
        let closing = metric(MG01, USER_TIME, after(13) + 95 * SECOND, 40.0);
        let fired = feed(&mut method, &[closing]);
        let expected = [
            (after(13) + 95 * SECOND, Some(APACHE01)),
            (after(13) + 95 * SECOND, Some(APACHE02)),
        ];
        assert_eq!(when_and_where(&fired), expected, "minute 13 is silent too");
        assert_eq!(fired[0].evidence["minute"], "2021-03-04T02:12:00.000Z");
        assert_eq!(fired[1].evidence["minute"], "2021-03-04T02:13:00.000Z");
    }

    #[test]
    fn log_count_drop_evidence_names_the_rule_the_minute_the_count_its_reference_and_the_parameters()
     {
        let mut method = RobustZ::new(&method_params());
        // 18, 20 and 24 lines in turn: a median of 20, a mean of 20.67.
        let mut messages = baseline_of(12, &[20, 24, 18]);
        messages.extend(written(after(12), 10_000, &[(APACHE01, 3), (APACHE02, 20)]));
        messages.push(metric(MG01, USER_TIME, after(13) + 250, 40.0));
        let fired = feed(&mut method, &messages);
        assert_eq!(when_and_where(&fired), [(after(13) + 250, Some(APACHE01))]);
        let expected = json!({
            "family": "network",
            "rule": "log_count_drop",
            "episode_key": "component_family",
            "minute": "2021-03-04T02:12:00.000Z",
            "log_name": "apache_access_log",
            "count": 3,
            "median": 20.0,
            "ratio": 0.5,
            "min_reference": 10.0,
            "reference_minutes": 12,
        });
        assert_eq!(fired[0].evidence, expected);
    }

    #[test]
    fn the_same_lines_give_the_same_detections_byte_for_byte() {
        let mut messages = baseline_of(40, &[20, 24, 18]);
        messages.retain(|message| {
            let quiet = (after(15)..after(17)).contains(&message.available_time_ms);
            !(quiet || message.available_time_ms >= after(35))
        });
        messages.extend(written(after(36), 50_000, &[(APACHE02, 30)]));
        let mut messages = in_order(messages);
        messages.push(metric(MG01, USER_TIME, after(60), 40.0));
        let first = feed(&mut RobustZ::new(&method_params()), &messages);
        // Minutes 15 and 16 silent: one episode each; 35 on, closed by the line of 36, then
        // 36 to 59 closed at once at minute 60, a whole quiet period later: one more each.
        assert_eq!(first.len(), 6, "{first:?}");
        let again = feed(&mut RobustZ::new(&method_params()), &messages);
        assert_eq!(as_text(&again), as_text(&first));
    }

    /// The test parameters with the gated log count drop, grouped by component and family.
    fn gated_method_params() -> RobustZParams {
        let mut params = method_params();
        params.log_count_drop = Some(gated_params());
        params
    }

    #[test]
    fn gated_evidence_adds_the_gate_s_two_quotients_and_its_ratio() {
        let mut method = RobustZ::new(&gated_method_params());
        // 19 Tomcat lines against a median of 20, 21 spans against 20.
        let mut messages = after_gated_baseline((3, (9, 10), (10, 11)));
        messages.push(metric(MG01, USER_TIME, after(13) + 250, 40.0));
        let fired = feed(&mut method, &messages);
        let expected = json!({
            "family": "network",
            "rule": "log_count_drop",
            "episode_key": "component_family",
            "minute": "2021-03-04T02:12:00.000Z",
            "log_name": "apache_access_log",
            "count": 3,
            "median": 20.0,
            "ratio": 0.5,
            "min_reference": 10.0,
            "reference_minutes": 12,
            "gate_log_quotient": 0.95,
            "gate_span_quotient": 1.05,
            "gate_ratio": 0.5,
        });
        assert_eq!(when_and_where(&fired).len(), 2);
        assert_eq!(fired[0].evidence, expected);
    }

    #[test]
    fn gated_evidence_writes_a_quotient_without_a_value_as_null() {
        let mut method = RobustZ::new(&gated_method_params());
        let mut messages = gated_minutes(0..12, (20, (0, 0), (10, 10)));
        messages.extend(gated_minute(12, (0, (0, 0), (10, 10))));
        messages.push(metric(MG01, USER_TIME, after(13) + 250, 40.0));
        let fired = feed(&mut method, &messages);
        let gate = |fired: &Fired| {
            let evidence = &fired.evidence;
            [
                evidence["gate_log_quotient"].clone(),
                evidence["gate_span_quotient"].clone(),
            ]
        };
        assert_eq!(fired.len(), 2);
        assert_eq!(gate(&fired[0]), [Json::Null, json!(1.0)]);
        assert!(
            fired[0]
                .evidence
                .as_object()
                .unwrap()
                .contains_key("gate_log_quotient")
        );
    }

    #[test]
    fn the_same_gated_stream_gives_the_same_detections_byte_for_byte() {
        // Held at minute 12, an Apache drop at 13, everything silent at 14 then closed at 40.
        let mut messages = gated_minutes(0..12, (20, (10, 10), (10, 10)));
        messages.extend(gated_minute(12, (0, (0, 0), (10, 10))));
        messages.extend(gated_minute(13, (2, (10, 10), (10, 10))));
        messages.push(metric(MG01, USER_TIME, after(40), 40.0));
        let first = feed(&mut RobustZ::new(&gated_method_params()), &messages);
        let minutes: Vec<&Json> = first.iter().map(|one| &one.evidence["minute"]).collect();
        assert_eq!(
            minutes,
            ["2021-03-04T02:13:00.000Z", "2021-03-04T02:13:00.000Z"],
            "{first:?}"
        );
        let again = feed(&mut RobustZ::new(&gated_method_params()), &messages);
        assert_eq!(as_text(&again), as_text(&first));
    }

    /// Each of `fired` as the bytes written: its clock, its component and its evidence.
    fn as_text(fired: &[Fired]) -> Vec<String> {
        let text = |one: &Fired| {
            let evidence = one.evidence.to_string();
            format!("{} {:?} {evidence}", one.detected_at_ms, one.component)
        };
        fired.iter().map(text).collect()
    }

    /// Spans of Tomcat01 and Tomcat02 for a minute of a three-minute cycle: shares of Tomcat01
    /// of 0.5, 11/21 and 10/21.
    const SHARES: [(u32, u32); 3] = [(10, 10), (11, 10), (10, 11)];

    /// Minute `index` from T of the two Tomcats: the spans of the cycle, and 20 lines of the
    /// access log of Tomcat01 from its 30th second.
    fn tomcat_minute(index: usize) -> Vec<ReplayMessage> {
        let (one, two) = SHARES[index % SHARES.len()];
        let mut minute = served(after(index), index * 100, &[(TOMCAT, one), (TOMCAT02, two)]);
        let start = after(index) + 30 * SECOND;
        let lines = (0..20).map(|n| line(TOMCAT, TOMCAT_LOG, index * 100 + n, start + n as i64));
        minute.extend(lines);
        minute
    }

    #[test]
    fn the_log_count_drop_and_the_tier_share_of_one_component_and_family_share_an_episode() {
        let mut params = method_params();
        params.tier_share = Some(tier_share_params());
        let mut log = log_count_drop_params();
        (log.log_name, log.components) = (TOMCAT_LOG.into(), vec![TOMCAT.into()]);
        params.log_count_drop = Some(log);
        let mut messages: Vec<ReplayMessage> = (0..12).flat_map(tomcat_minute).collect();
        // In minute 12, Tomcat01 serves nothing and writes no line: both rules decide it.
        messages.extend(served(after(12), 10_000, &[(TOMCAT02, 20)]));
        // In minute 13, its share is back, its log is not: the log alone decides it.
        messages.extend(served(after(13), 20_000, &[(TOMCAT, 10), (TOMCAT02, 10)]));
        let mut messages = in_order(messages);
        messages.push(metric(MG01, USER_TIME, after(14) + 250, 40.0));
        let mut method = RobustZ::new(&params);
        let fired = feed(&mut method, &messages);
        // Minute 12 is closed by the first span of minute 13.
        assert_eq!(when_and_where(&fired), [(after(13) + SECOND, Some(TOMCAT))]);
        assert_eq!(fired[0].evidence["rule"], "tier_share", "judged first");
        assert_eq!(fired[0].evidence["family"], "network");
    }

    // The experiment files.

    const BASE: &str = include_str!("../../experiments/robust-z-floor1-gap1000-share20.toml");
    /// Each file of the Apache rule with its ratio.
    const APACHE: [(&str, f64); 2] = [
        (
            include_str!("../../experiments/robust-z-floor1-gap1000-share20-apache03.toml"),
            0.3,
        ),
        (
            include_str!("../../experiments/robust-z-floor1-gap1000-share20-apache05.toml"),
            0.5,
        ),
    ];

    #[test]
    fn the_apache_experiments_are_the_gap1000_share20_one_with_the_log_count_drop() {
        for (text, ratio) in APACHE {
            let mut expected = detector_section(BASE);
            expected["log_count_drop"] = json!({"family": "network",
                "log_name": "apache_access_log", "components": ["apache01", "apache02"],
                "ratio": ratio, "min_reference": 100.0, "window_minutes": 30, "min_points": 10});
            assert_eq!(detector_section(text), expected, "{ratio}");
            let rule = parsed(text).log_count_drop.unwrap();
            assert_eq!(rule.ratio, ratio);
            assert_eq!(rule.gate, None);
        }
        assert_eq!(parsed(BASE).log_count_drop, None);
    }

    /// Each file of the gate with the file it derives from.
    const GATED: [(&str, &str); 2] = [
        (
            include_str!(
                "../../experiments/robust-z-floor1-gap1000-share20-apache03-rw20k-gate.toml"
            ),
            include_str!("../../experiments/robust-z-floor1-gap1000-share20-apache03-rw20k.toml"),
        ),
        (
            include_str!(
                "../../experiments/robust-z-floor1-gap1000-share20-apache03-rw50k-gate.toml"
            ),
            include_str!("../../experiments/robust-z-floor1-gap1000-share20-apache03-rw50k.toml"),
        ),
    ];

    #[test]
    fn the_gate_experiments_are_their_disk_io_base_with_the_gate_on_the_tomcats() {
        for (text, base) in GATED {
            let mut expected = detector_section(base);
            expected["log_count_drop"]["gate"] = json!({"log_name": "localhost_access_log",
                "components": ["Tomcat01", "Tomcat02", "Tomcat03", "Tomcat04"], "ratio": 0.5});
            assert_eq!(detector_section(text), expected);
            let gate = LogCountDropGate {
                log_name: "localhost_access_log".into(),
                components: ["Tomcat01", "Tomcat02", "Tomcat03", "Tomcat04"]
                    .map(String::from)
                    .into(),
                ratio: 0.5,
            };
            let rule = parsed(text).log_count_drop.unwrap();
            assert_eq!(rule.gate, Some(gate));
            assert_eq!(parsed(base).log_count_drop.unwrap().gate, None);
        }
        assert_ne!(detector_section(GATED[0].0), detector_section(GATED[1].0));
    }

    #[test]
    fn an_experiment_without_the_log_rule_reads_log_lines_as_before_it() {
        let params = parsed(BASE);
        let row = metric(MG01, USER_TIME, after(14), 40.0);
        let mut with_lines = RobustZ::new(&params);
        let mut lines = baseline(12);
        lines.extend(written(after(12), 10_000, &[(APACHE02, 20)]));
        assert_eq!(feed(&mut with_lines, &lines), []);
        assert_eq!(feed(&mut with_lines, std::slice::from_ref(&row)), []);
        let mut row_alone = RobustZ::new(&params);
        assert_eq!(feed(&mut row_alone, &[row]), []);
        assert_eq!(with_lines, row_alone, "the lines kept nothing");
    }

    #[test]
    fn with_the_log_rule_the_z_evidence_is_the_one_written_before_it_byte_for_byte() {
        let mut params = params();
        params.log_count_drop = Some(log_count_drop_params());
        let fired = cpu_fault_evidence_with(RobustZ::new(&params));
        assert_eq!(fired.evidence.to_string(), CPU_FAULT_EVIDENCE);
    }

    // The parity fixture, written by `tests/fixtures/generate_log_count_drop.py` from the
    // Python form the explainer uses (`ml.rule_features.log_count_decisions`).

    /// The message of `run` numbered `n`, available at `available_ms`.
    fn fixture_message(run: &Json, n: usize, available_ms: i64) -> ReplayMessage {
        use crate::edge_gap::tests::{client_id, numbered, span_message};
        let component = run[1].as_str().unwrap();
        match run[0].as_str().unwrap() {
            "line" => line(component, run[2].as_str().unwrap(), n, available_ms),
            "server_span" => {
                span_message(component, (&numbered(n), &client_id(n)), available_ms, 12)
            }
            _ => span_message(
                component,
                (&numbered(n), &numbered(n + 5_000_000)),
                available_ms,
                12,
            ),
        }
    }

    /// The fixture's runs as messages, in the order of their times, runs in order on a tie.
    fn fixture_messages(fixture: &Json) -> Vec<ReplayMessage> {
        let start = fixture["start_ms"].as_i64().unwrap();
        let mut timed: Vec<(i64, usize, &Json)> = fixture["runs"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .flat_map(|(index, run)| {
                let field = |at: usize| run[at].as_i64().unwrap();
                (0..field(5)).map(move |i| (field(3) + i * field(4), index, run))
            })
            .collect();
        timed.sort_by_key(|(at, index, _)| (*at, *index));
        timed
            .into_iter()
            .enumerate()
            .map(|(n, (at, _, run))| fixture_message(run, n, start + at))
            .collect()
    }

    #[test]
    fn the_log_count_drop_decides_the_minutes_of_the_parity_fixture() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/log_count_drop.json"
        );
        let fixture: Json = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let raw: RawLogCountDrop =
            serde_json::from_value(fixture["log_count_drop"].clone()).unwrap();
        let mut rule = LogCountDrop::new(&LogCountDropParams::try_from(raw).unwrap());
        let found = decided(&drive(&mut rule, &fixture_messages(&fixture)));
        let expected: Vec<(String, String)> = fixture["decisions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                let text = |key: &str| row[key].as_str().unwrap().to_owned();
                (text("minute"), text("component"))
            })
            .collect();
        assert!(!expected.is_empty());
        assert_eq!(found, expected);
    }
}
