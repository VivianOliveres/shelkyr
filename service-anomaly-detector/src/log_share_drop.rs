//! The log share drop rule of the `robust_z` method (`.claude/decisions/architecture.md`,
//! 2026-12-17, "The detector gets one last pass (`rule-levels-v4`)..."; the reference is
//! `LogShareDrop`, `log_share_lines`, `log_share_readings` and `log_share_decisions` in
//! `pipelines/src/ml/rule_features.py`): of twins behind one balancer, the one whose network
//! fails takes a smaller share of the lines of their access log. Not a rule of the table: no
//! level is fitted and the normal state holds no row of it.
//!
//! - `[detector.log_share_drop]`, every key required, none other: `family` and `log_name`,
//!   strings, not empty; `components`, two names or more, none empty nor twice; `min_lines`,
//!   `hold_readings` and `prior_minutes`, whole numbers, at least 1; `min_prior_readings`, a
//!   whole number from 1 to `prior_minutes`; `prior_level`, a number above 0 and at most 1;
//!   `level`, a number at or above 0 and under `prior_level`.
//! - A `log_service` row counts when its `log_name` is the rule's and its `cmdb_id` one of
//!   `components`, in the UTC minute of the replay clock when it is read, which in a replay is
//!   the minute of its available time: a line at a minute's start belongs to that minute.
//! - A minute is judged once, when the replay clock passes its end, whatever the row that
//!   brings it there. When its components hold at least `min_lines` lines together, each gets
//!   one reading at the minute's end, its lines over theirs, 0 for a component without a line;
//!   another minute gives no reading and breaks no hold. The end marker judges nothing (the
//!   replay contract): the minute still open at the end of a run is never judged, as the other
//!   minute rules' is not.
//! - A reading decides when it and the `hold_readings - 1` readings of its series before it are
//!   all at or under `level`, whatever the time between them, and when, s being the time of
//!   the first of those, the readings of the series in `[s - prior_minutes, s)` are at least
//!   `min_prior_readings` with a median at or above `prior_level` (of an even count, the mean of
//!   the two middle values, `robust_z::median`): a twin that was taking its part and stops, not
//!   one out of the pool for long. It decides again at each reading while that holds.
//! - The decisions of a minute come in the order of `components`, at the clock that closed it,
//!   with the rule's `family`, series `log_share:<log_name>`.
//!
//! The decisions go through the episodes of the method (`robust_z.rs`). Nothing here reads the
//! wall clock; the maps are ordered.

use std::collections::{BTreeMap, VecDeque};

use serde::Deserialize;
use serde_json::{Value as Json, json};

use crate::consumer::rfc3339;
use crate::log_count_drop::components;
use crate::message::LogService;
use crate::robust_z::{Decision, MS_PER_MINUTE, ParamsError, count, median, minute_of, name};

/// The rule of the log share drop decisions, in their evidence.
pub(crate) const RULE: &str = "log_share_drop";
/// The prefix of its series name, before the log's name.
const SERIES_PREFIX: &str = "log_share:";

/// The `[detector.log_share_drop]` table of a `robust_z` experiment.
#[derive(Clone, Debug, PartialEq)]
pub struct LogShareDropParams {
    /// The family its decisions carry; neither a family of `families` nor a rise rule's.
    pub family: String,
    /// The `log_name` of the lines counted.
    pub log_name: String,
    /// The components whose lines are counted, two or more, each once.
    pub components: Vec<String>,
    /// Lines of the components together for a minute to give readings; at least 1.
    pub min_lines: u32,
    /// A share holds at or under it; at or above 0, under `prior_level`.
    pub level: f64,
    /// The readings, the latest included, that must hold; at least 1.
    pub hold_readings: u32,
    /// The minutes before the first reading held whose readings make the prior; at least 1.
    pub prior_minutes: u32,
    /// The median of the prior must be at or above it; above `level`, at most 1.
    pub prior_level: f64,
    /// Readings of the prior needed; from 1 to `prior_minutes`.
    pub min_prior_readings: u32,
}

/// The table as written, every value checked by `TryFrom` so that a refusal names its key.
#[derive(Deserialize)]
#[serde(
    deny_unknown_fields,
    expecting = "log_share_drop as a table of family, log_name, components, min_lines, level, \
                 hold_readings, prior_minutes, prior_level and min_prior_readings"
)]
pub(crate) struct RawLogShareDrop {
    family: Json,
    log_name: Json,
    components: Json,
    min_lines: Json,
    level: Json,
    hold_readings: Json,
    prior_minutes: Json,
    prior_level: Json,
    min_prior_readings: Json,
}

impl TryFrom<RawLogShareDrop> for LogShareDropParams {
    type Error = ParamsError;

    fn try_from(raw: RawLogShareDrop) -> Result<Self, ParamsError> {
        let prior_level = prior_level(&raw.prior_level)?;
        let prior_minutes = count(&raw.prior_minutes, "log_share_drop.prior_minutes", 1)?;
        Ok(Self {
            family: name(&raw.family, "log_share_drop.family")?,
            log_name: name(&raw.log_name, "log_share_drop.log_name")?,
            components: pair(&raw.components)?,
            min_lines: count(&raw.min_lines, "log_share_drop.min_lines", 1)?,
            level: level(&raw.level, prior_level)?,
            hold_readings: count(&raw.hold_readings, "log_share_drop.hold_readings", 1)?,
            prior_minutes,
            prior_level,
            min_prior_readings: prior_readings(&raw.min_prior_readings, prior_minutes)?,
        })
    }
}

/// The components as written: those of `log_count_drop::components`, two at least.
fn pair(value: &Json) -> Result<Vec<String>, ParamsError> {
    let key = "log_share_drop.components";
    let names = components(value, key)?;
    if names.len() < 2 {
        return Err(ParamsError::LogShareComponents(value.to_string()));
    }
    Ok(names)
}

/// A number above 0 and at most 1: a share.
fn prior_level(value: &Json) -> Result<f64, ParamsError> {
    value
        .as_f64()
        .filter(|level| *level > 0.0 && *level <= 1.0)
        .ok_or_else(|| ParamsError::LogSharePriorLevel(value.to_string()))
}

/// A number at or above 0 and under `prior_level`: a drop from the prior.
fn level(value: &Json, prior_level: f64) -> Result<f64, ParamsError> {
    value
        .as_f64()
        .filter(|level| *level >= 0.0 && *level < prior_level)
        .ok_or_else(|| ParamsError::LogShareLevel {
            found: value.to_string(),
            prior_level,
        })
}

/// A whole number from 1 to `prior_minutes`: the prior holds one reading a minute.
fn prior_readings(value: &Json, prior_minutes: u32) -> Result<u32, ParamsError> {
    let readings = count(value, "log_share_drop.min_prior_readings", 1)?;
    if readings > prior_minutes {
        return Err(ParamsError::LogSharePriorReadings {
            found: readings,
            prior_minutes,
        });
    }
    Ok(readings)
}

/// One reading of a component's share.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ShareReading {
    pub(crate) component: String,
    /// The end of its minute.
    pub(crate) at_ms: i64,
    pub(crate) value: f64,
    pub(crate) decision: Option<Decision>,
}

/// A component's share of a minute: the minute's start, its lines, theirs, and the share.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Share {
    minute: i64,
    lines: u32,
    total_lines: u32,
    value: f64,
}

/// What a reading that decides holds of its series: a fall of its share.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Fall {
    held_since_ms: i64,
    prior_median: f64,
    prior_readings: usize,
}

/// The rule, with the lines of the open minute and the readings of each component.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LogShareDrop {
    params: LogShareDropParams,
    prior_ms: i64,
    hold: usize,
    min_prior: usize,
    index_of: BTreeMap<String, usize>,
    /// The start of the minute the lines are counted in; None before the run's first message.
    open: Option<i64>,
    /// The lines of each component in the open minute, in the order of `components`.
    lines: Vec<u32>,
    /// (time, share) of each component's readings, in increasing time: its latest
    /// `hold_readings` and those of the prior minutes before the first of them.
    readings: Vec<VecDeque<(i64, f64)>>,
}

impl LogShareDrop {
    pub(crate) fn new(params: &LogShareDropParams) -> Self {
        let index_of = params
            .components
            .iter()
            .enumerate()
            .map(|(index, component)| (component.clone(), index))
            .collect();
        // A u32 fits a usize on every target this service builds for.
        let size = |count: u32| usize::try_from(count).unwrap_or(usize::MAX);
        Self {
            params: params.clone(),
            prior_ms: i64::from(params.prior_minutes) * MS_PER_MINUTE,
            hold: size(params.hold_readings),
            min_prior: size(params.min_prior_readings),
            index_of,
            open: None,
            lines: vec![0; params.components.len()],
            readings: vec![VecDeque::new(); params.components.len()],
        }
    }

    /// The decisions on the minute whose end `clock_ms` has passed, if any; the minute of the
    /// clock is then the open one.
    pub(crate) fn advance(&mut self, clock_ms: i64) -> Vec<Decision> {
        let Some((minute, lines)) = self.close(clock_ms) else {
            return Vec::new();
        };
        self.read_minute(minute, &lines)
            .into_iter()
            .filter_map(|reading| reading.decision)
            .collect()
    }

    /// The minute whose end `clock_ms` has passed and the lines of each component in it; the
    /// minute of the clock is then the open one. The minutes passed after it held no line.
    pub(crate) fn close(&mut self, clock_ms: i64) -> Option<(i64, Vec<u32>)> {
        let open = *self.open.get_or_insert(minute_of(clock_ms));
        if clock_ms < open.saturating_add(MS_PER_MINUTE) {
            return None;
        }
        self.open = Some(minute_of(clock_ms));
        let lines = std::mem::replace(&mut self.lines, vec![0; self.params.components.len()]);
        Some((open, lines))
    }

    /// `line`, counted into the open minute when it is of the log and of a listed component.
    pub(crate) fn read(&mut self, line: &LogService) {
        if line.log_name != self.params.log_name {
            return;
        }
        let counted = self
            .index_of
            .get(&line.cmdb_id)
            .and_then(|index| self.lines.get_mut(*index));
        if let Some(lines) = counted {
            *lines = lines.saturating_add(1);
        }
    }

    /// The readings of `minute`, whose components hold `lines`, each with its decision: none
    /// under `min_lines` lines together.
    pub(crate) fn read_minute(&mut self, minute: i64, lines: &[u32]) -> Vec<ShareReading> {
        let total = lines
            .iter()
            .fold(0_u32, |sum, lines| sum.saturating_add(*lines));
        if total < self.params.min_lines {
            return Vec::new();
        }
        let at_ms = minute.saturating_add(MS_PER_MINUTE);
        (0..lines.len())
            .filter_map(|index| {
                let count = *lines.get(index)?;
                let share = Share {
                    minute,
                    lines: count,
                    total_lines: total,
                    value: f64::from(count) / f64::from(total),
                };
                let fall = self.joined(index, at_ms, share.value);
                let component = self.params.components.get(index)?.clone();
                let decision = fall.map(|fall| self.decision(&component, share, fall));
                Some(ShareReading {
                    component,
                    at_ms,
                    value: share.value,
                    decision,
                })
            })
            .collect()
    }

    /// The reading `(at_ms, value)` joined to component `index`'s series; what it holds when it
    /// decides. The readings no later decision can read are dropped.
    fn joined(&mut self, index: usize, at_ms: i64, value: f64) -> Option<Fall> {
        let (hold, prior_ms) = (self.hold, self.prior_ms);
        let series = self.readings.get_mut(index)?;
        series.push_back((at_ms, value));
        let first = series.len().checked_sub(hold)?;
        let held_since_ms = series.get(first)?.0;
        let oldest = held_since_ms.saturating_sub(prior_ms);
        while series.front().is_some_and(|(at, _)| *at < oldest) {
            series.pop_front();
        }
        let first = series.len().checked_sub(hold)?;
        let level = self.params.level;
        if !series.iter().skip(first).all(|(_, share)| *share <= level) {
            return None;
        }
        let mut prior: Vec<f64> = series.iter().take(first).map(|(_, share)| *share).collect();
        let prior_readings = prior.len();
        let prior_median = median(&mut prior)?;
        let enough = prior_readings >= self.min_prior && prior_median >= self.params.prior_level;
        enough.then_some(Fall {
            held_since_ms,
            prior_median,
            prior_readings,
        })
    }

    /// The decision on `component`, whose `share` holds `fall`.
    fn decision(&self, component: &str, share: Share, fall: Fall) -> Decision {
        let params = &self.params;
        Decision {
            component: component.to_owned(),
            family: params.family.clone(),
            evidence: json!({
                "family": params.family,
                "rule": RULE,
                "series": self.series(),
                "minute": rfc3339(share.minute),
                "log_name": params.log_name,
                "lines": share.lines,
                "total_lines": share.total_lines,
                "share": share.value,
                "level": params.level,
                "held_since": rfc3339(fall.held_since_ms),
                "hold_readings": params.hold_readings,
                "prior_median": fall.prior_median,
                "prior_readings": fall.prior_readings,
                "prior_minutes": params.prior_minutes,
                "prior_level": params.prior_level,
                "min_prior_readings": params.min_prior_readings,
                "min_lines": params.min_lines,
            }),
        }
    }

    /// Its series name: `log_share:` and the log's name.
    pub(crate) fn series(&self) -> String {
        format!("{SERIES_PREFIX}{}", self.params.log_name)
    }

    /// The readings a component keeps, in order; empty for a component not listed.
    #[cfg(test)]
    fn kept(&self, component: &str) -> Vec<(i64, f64)> {
        let index = self.index_of.get(component).copied();
        let series = index.and_then(|index| self.readings.get(index));
        series
            .map(|series| series.iter().copied().collect())
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::detector::{DetectorConfig, Fired};
    use crate::log_count_drop::tests::{APACHE01, APACHE02, line, written};
    use crate::message::{Payload, ReplayMessage, Row};
    use crate::robust_z::tests::{MINUTE, SECOND, T, config_of, feed, refused, section};
    use crate::robust_z::{EpisodeKey, RobustZ};
    use crate::rule_readings::tests::{fixture, fixture_stream};

    const ACCESS_LOG: &str = "apache_access_log";

    // The parity with the reference.

    /// The fixture's rule, read as an experiment's table is.
    fn fixture_params() -> LogShareDropParams {
        let table = fixture()["parameters"]["log_share_drop"].clone();
        read_rule(&section(&[("log_share_drop", Some(table))])).unwrap()
    }

    /// What the rule reads on the fixture's stream, the clock being each message's available
    /// time, then a clock past the last minute: the lines of each minute holding any, as
    /// (component, minute, lines, total), and the readings with their decisions.
    fn on_fixture() -> (Vec<Json>, Vec<ShareReading>) {
        let stream = fixture_stream(&fixture());
        let mut rule = LogShareDrop::new(&fixture_params());
        let last = stream.last().unwrap().available_time_ms;
        let clocks = stream
            .iter()
            .map(|message| (message.available_time_ms, Some(message)));
        let end = minute_of(last) + 2 * MINUTE;
        // Closing a minute and reading it touch separate state: they may be done in two passes.
        let closed: Vec<(i64, Vec<u32>)> = clocks
            .chain([(end, None)])
            .filter_map(|(clock, message)| step(&mut rule, clock, message))
            .collect();
        let (mut lines, mut readings) = (Vec::new(), Vec::new());
        for (minute, counts) in closed {
            lines.extend(lines_rows(&rule, minute, &counts));
            readings.extend(rule.read_minute(minute, &counts));
        }
        (lines, readings)
    }

    /// The minute `clock_ms` closes and its lines, if any; then `message`'s line, read into
    /// the open minute, as the method does.
    fn step(
        rule: &mut LogShareDrop,
        clock_ms: i64,
        message: Option<&ReplayMessage>,
    ) -> Option<(i64, Vec<u32>)> {
        let closed = rule.close(clock_ms);
        let payload = message.map(|message| &message.payload);
        if let Some(Payload::Row(Row::LogService(line))) = payload {
            rule.read(line);
        }
        closed
    }

    /// The rows of `log_share_lines` of `minute`: none for a minute without a line.
    fn lines_rows(rule: &LogShareDrop, minute: i64, counts: &[u32]) -> Vec<Json> {
        let total: u32 = counts.iter().sum();
        let components = rule.params.components.iter().zip(counts);
        let rows = components.map(|(component, lines)| {
            json!({"component": component, "minute_ms": minute, "lines": lines,
                   "total_lines": total})
        });
        rows.filter(|_| total > 0).collect()
    }

    fn sorted(mut rows: Vec<Json>, key: impl Fn(&Json) -> (String, i64)) -> Vec<Json> {
        rows.sort_by_key(key);
        rows
    }

    fn by_component(at: &'static str) -> impl Fn(&Json) -> (String, i64) {
        move |row| {
            (
                row["component"].as_str().unwrap().to_owned(),
                row[at].as_i64().unwrap(),
            )
        }
    }

    #[test]
    fn the_lines_of_each_minute_are_the_reference_s() {
        let (lines, _) = on_fixture();
        let expected = fixture()["log_share_lines"].as_array().unwrap().clone();
        assert!(!expected.is_empty());
        let key = by_component("minute_ms");
        assert_eq!(sorted(lines, &key), sorted(expected, &key));
    }

    #[test]
    fn the_readings_are_the_reference_s() {
        let (_, readings) = on_fixture();
        let rule = LogShareDrop::new(&fixture_params());
        let found: Vec<Json> = readings
            .iter()
            .map(|reading| {
                json!({"rule": RULE, "component": reading.component, "series": rule.series(),
                       "at_ms": reading.at_ms, "value": reading.value})
            })
            .collect();
        let expected = fixture()["log_share_readings"].as_array().unwrap().clone();
        let key = by_component("at_ms");
        let (found, expected) = (sorted(found, &key), sorted(expected, &key));
        assert_eq!(found.len(), expected.len(), "{found:?}");
        let tolerance = fixture()["parameters"]["relative_tolerance"]
            .as_f64()
            .unwrap();
        for (found, expected) in found.iter().zip(&expected) {
            assert!(
                same_reading(found, expected, tolerance),
                "{found} {expected}"
            );
        }
    }

    /// Whether two readings have the same keys, and values within `tolerance`, relative.
    fn same_reading(found: &Json, expected: &Json, tolerance: f64) -> bool {
        let value = |row: &Json| row["value"].as_f64().unwrap();
        let (a, b) = (value(found), value(expected));
        let without = |row: &Json| {
            let mut row = row.clone();
            row.as_object_mut().unwrap().remove("value");
            row
        };
        (a - b).abs() <= tolerance * a.abs().max(b.abs()) && without(found) == without(expected)
    }

    #[test]
    fn the_decisions_are_the_reference_s() {
        let (_, readings) = on_fixture();
        let rule = LogShareDrop::new(&fixture_params());
        let found: Vec<Json> = readings
            .into_iter()
            .filter_map(|reading| {
                let decision = reading.decision?;
                Some(json!({"rule": RULE, "family": decision.family,
                            "component": decision.component, "series": rule.series(),
                            "at_ms": reading.at_ms}))
            })
            .collect();
        let expected = fixture()["log_share_decisions"].as_array().unwrap().clone();
        assert!(!expected.is_empty());
        assert_eq!(found, expected);
    }

    // The table.

    fn table() -> Json {
        json!({"family": "network", "log_name": ACCESS_LOG, "components": [APACHE01, APACHE02],
               "min_lines": 20, "level": 0.2, "hold_readings": 3, "prior_minutes": 30,
               "prior_level": 0.25, "min_prior_readings": 10})
    }

    fn params() -> LogShareDropParams {
        LogShareDropParams {
            family: "network".into(),
            log_name: ACCESS_LOG.into(),
            components: vec![APACHE01.into(), APACHE02.into()],
            min_lines: 20,
            level: 0.2,
            hold_readings: 3,
            prior_minutes: 30,
            prior_level: 0.25,
            min_prior_readings: 10,
        }
    }

    fn with_key(key: &str, value: Option<Json>) -> Json {
        let mut table = table();
        match value {
            Some(value) => table[key] = value,
            None => drop(table.as_object_mut().unwrap().remove(key)),
        }
        table
    }

    fn read_rule(section: &Json) -> Option<LogShareDropParams> {
        match config_of(section) {
            Ok(Some(DetectorConfig::RobustZ(read))) => read.log_share_drop,
            other => panic!("{section}: expected robust_z, got {other:?}"),
        }
    }

    fn refused_table(table: Json) -> String {
        refused(&[("log_share_drop", Some(table))])
    }

    #[test]
    fn the_log_share_drop_table_is_read_with_its_values_and_is_optional() {
        let read = read_rule(&section(&[("log_share_drop", Some(table()))]));
        assert_eq!(read, Some(params()));
        assert_eq!(read_rule(&section(&[])), None);
    }

    /// Values each key refuses.
    fn invalid_values() -> [(&'static str, Vec<Json>); 9] {
        [
            ("family", vec![json!(""), json!(3), json!(null)]),
            ("log_name", vec![json!(""), json!([ACCESS_LOG])]),
            (
                "min_lines",
                vec![json!(0), json!(2.5), json!("20"), json!(true)],
            ),
            ("hold_readings", vec![json!(0), json!(-3), json!(3.0)]),
            ("prior_minutes", vec![json!(0), json!(null)]),
            ("min_prior_readings", vec![json!(0), json!(1.5)]),
            (
                "prior_level",
                vec![json!(0), json!(-0.25), json!(1.01), json!("0.25")],
            ),
            (
                "level",
                vec![json!(-0.01), json!(0.25), json!(0.3), json!(true)],
            ),
            (
                "components",
                vec![
                    json!([]),
                    json!([APACHE01]),
                    json!(APACHE01),
                    json!([APACHE01, ""]),
                ],
            ),
        ]
    }

    #[test]
    fn each_invalid_log_share_drop_value_is_refused_naming_its_key() {
        let cases = invalid_values()
            .into_iter()
            .flat_map(|(key, values)| values.into_iter().map(move |value| (key, value)));
        for (key, value) in cases {
            let message = refused_table(with_key(key, Some(value.clone())));
            let expected = format!("log_share_drop.{key} = {value}: expected");
            assert!(message.starts_with(&expected), "{message}");
        }
    }

    #[test]
    fn the_messages_name_the_form_expected() {
        let cases = [
            (
                "components",
                json!([APACHE01]),
                "expected two components or more, the share of one alone being always 1",
            ),
            (
                "prior_level",
                json!(0),
                "expected a number above 0 and at most 1",
            ),
            (
                "level",
                json!(0.25),
                "expected a number at or above 0 and under prior_level (0.25)",
            ),
            (
                "min_prior_readings",
                json!(31),
                "expected at most prior_minutes (30), since the prior holds one reading a minute",
            ),
        ];
        for (key, value, expected) in cases {
            let message = refused_table(with_key(key, Some(value.clone())));
            assert_eq!(
                message,
                format!("log_share_drop.{key} = {value}: {expected}")
            );
        }
    }

    #[test]
    fn a_component_listed_twice_is_refused_naming_it() {
        let message = refused_table(with_key("components", Some(json!([APACHE01, APACHE01]))));
        assert_eq!(
            message,
            "log_share_drop.components names apache01 twice: expected each component once"
        );
    }

    #[test]
    fn the_extreme_values_allowed_are_accepted() {
        let mut table = table();
        for (key, value) in [
            ("min_lines", json!(1)),
            ("hold_readings", json!(1)),
            ("prior_minutes", json!(1)),
            ("min_prior_readings", json!(1)),
            ("level", json!(0)),
            ("prior_level", json!(1)),
        ] {
            table[key] = value;
        }
        let read = read_rule(&section(&[("log_share_drop", Some(table.clone()))])).unwrap();
        let counts = (read.min_lines, read.hold_readings, read.prior_minutes);
        assert_eq!((counts, read.min_prior_readings), ((1, 1, 1), 1));
        assert_eq!((read.level, read.prior_level), (0.0, 1.0));
        table["level"] = json!(0.999);
        table["min_prior_readings"] = json!(1);
        table["prior_minutes"] = json!(5);
        table["components"] = json!(["a1", "a2", "a3"]);
        let read = read_rule(&section(&[("log_share_drop", Some(table))])).unwrap();
        assert_eq!((read.level, read.components.len()), (0.999, 3));
    }

    #[test]
    fn an_unknown_or_missing_key_or_a_table_of_another_form_is_refused() {
        let message = refused_table(with_key("prior_minute", Some(json!(30))));
        assert!(
            message.contains("unknown field `prior_minute`"),
            "{message}"
        );
        for key in [
            "family",
            "log_name",
            "components",
            "min_lines",
            "level",
            "hold_readings",
            "prior_minutes",
            "prior_level",
            "min_prior_readings",
        ] {
            let message = refused_table(with_key(key, None));
            assert!(
                message.contains(&format!("missing field `{key}`")),
                "{message}"
            );
        }
        for table in [json!(null), json!([ACCESS_LOG])] {
            let message = refused_table(table);
            let expected = "expected log_share_drop as a table of family, log_name, components, \
                            min_lines, level, hold_readings, prior_minutes, prior_level and \
                            min_prior_readings";
            assert!(message.ends_with(expected), "{message}");
        }
    }

    #[test]
    fn a_log_share_drop_family_of_families_or_of_a_rise_rule_is_refused() {
        let message = refused(&[(
            "log_share_drop",
            Some(with_key("family", Some(json!("cpu")))),
        )]);
        assert_eq!(
            message,
            "log_share_drop.family = cpu is the name of a family of families: expected another \
             name, so that a detection's family says which rule decided it"
        );
        let rise = json!({"family": "network", "suffix": "_FSCapacity", "rise_min": 5.0,
                          "within_minutes": 5});
        let families = json!({"cpu": ["_JVM_CPULoad"]});
        let message = refused(&[
            ("families", Some(families)),
            ("rise", Some(rise)),
            ("log_share_drop", Some(table())),
        ]);
        assert!(
            message.starts_with("log_share_drop.family = network is the family of the rise rule"),
            "{message}"
        );
    }

    // The behaviours, one by one.

    /// The rule of `params` with a hold of `hold`, a prior of 6 minutes and 4 readings, no
    /// floor of lines but 5.
    fn small_rule(hold: u32) -> LogShareDrop {
        LogShareDrop::new(&LogShareDropParams {
            min_lines: 5,
            hold_readings: hold,
            prior_minutes: 6,
            min_prior_readings: 4,
            ..params()
        })
    }

    /// The lines of each minute of `minutes` (apache01, apache02), the n-th minute from T.
    fn minutes(pairs: &[(u32, u32)]) -> Vec<ReplayMessage> {
        let messages = pairs
            .iter()
            .enumerate()
            .flat_map(|(index, (first, second))| {
                let minute = T + index as i64 * MINUTE;
                written(
                    minute,
                    index * 100,
                    &[(APACHE01, *first), (APACHE02, *second)],
                )
            });
        messages.collect()
    }

    /// The readings of `rule` on `messages` then a clock past their last minute.
    fn read_all(rule: &mut LogShareDrop, messages: &[ReplayMessage]) -> Vec<ShareReading> {
        let end = minute_of(messages.last().unwrap().available_time_ms) + 2 * MINUTE;
        let clocks = messages
            .iter()
            .map(|message| (message.available_time_ms, Some(message)));
        let mut readings = Vec::new();
        for (clock, message) in clocks.chain([(end, None)]) {
            let closed = step(rule, clock, message);
            readings.extend(closed.map(|(minute, lines)| rule.read_minute(minute, &lines)));
        }
        readings.into_iter().flatten().collect()
    }

    /// (minute index from T, at which the reading is) of apache02's decisions.
    fn decided(readings: &[ShareReading]) -> Vec<i64> {
        let decides = readings.iter().filter(|reading| reading.decision.is_some());
        decides
            .map(|reading| (reading.at_ms - T) / MINUTE)
            .collect()
    }

    #[test]
    fn a_line_at_a_minute_s_start_belongs_to_that_minute_and_other_lines_do_not_count() {
        let mut rule = small_rule(3);
        let messages = [
            line(APACHE01, ACCESS_LOG, 0, T + 59 * SECOND),
            line(APACHE02, ACCESS_LOG, 1, T + MINUTE),
            line(APACHE02, "apache_error_log", 2, T + MINUTE + SECOND),
            line("Tomcat01", ACCESS_LOG, 3, T + MINUTE + SECOND),
        ];
        assert_eq!(rule.close(T), None);
        let closed: Vec<Option<(i64, Vec<u32>)>> = messages
            .iter()
            .map(|message| step(&mut rule, message.available_time_ms, Some(message)))
            .collect();
        assert_eq!(closed, [None, Some((T, vec![1, 0])), None, None]);
        assert_eq!(rule.close(T + 3 * MINUTE), Some((T + MINUTE, vec![0, 1])));
        assert_eq!(rule.close(T + 3 * MINUTE + 1), None, "judged once");
    }

    #[test]
    fn a_minute_under_min_lines_gives_no_reading_and_breaks_no_hold() {
        let mut rule = small_rule(3);
        let mut pairs = vec![(3, 2); 6];
        pairs.extend([(4, 1), (4, 1), (3, 1), (5, 0)]);
        let readings = read_all(&mut rule, &minutes(&pairs));
        let at: Vec<i64> = readings
            .iter()
            .filter(|reading| reading.component == APACHE02)
            .map(|reading| (reading.at_ms - T) / MINUTE)
            .collect();
        assert_eq!(at, [1, 2, 3, 4, 5, 6, 7, 8, 10], "minute 8 holds 4 lines");
        assert_eq!(
            readings.last().unwrap().value,
            0.0,
            "a component without a line"
        );
        assert_eq!(decided(&readings), [10]);
    }

    #[test]
    fn a_share_at_the_level_holds_and_one_above_it_breaks_the_hold() {
        let mut rule = small_rule(2);
        // apache02 at 0.4 for 6 minutes, then 0.2 (the level), then 0.25, then 0.2 twice.
        let mut pairs = vec![(3, 2); 6];
        pairs.extend([(4, 1), (6, 2), (4, 1), (4, 1)]);
        let readings = read_all(&mut rule, &minutes(&pairs));
        assert_eq!(decided(&readings), [10]);
    }

    #[test]
    fn the_prior_is_the_readings_of_the_minutes_before_the_first_reading_held() {
        // apache02 at 0.4 in the readings at 1 to 4, then 0.2: with a hold of 3, the first held
        // reading of the one at k is at k - 2, its prior the readings of [k - 8, k - 2). At 7,
        // 4 of 0.4; at 8, 4 and one of 0.2; at 9, 4 and 2, median 0.4; at 10, 3 and 3, median
        // (0.2 + 0.4) / 2; at 11, 2 and 4, median 0.2: no more.
        let mut rule = small_rule(3);
        let mut pairs = vec![(3, 2); 4];
        pairs.extend([(4, 1); 8]);
        let readings = read_all(&mut rule, &minutes(&pairs));
        assert_eq!(decided(&readings), [7, 8, 9, 10]);
        let evidence = &readings
            .iter()
            .rev()
            .find_map(|reading| reading.decision.as_ref())
            .unwrap()
            .evidence;
        assert_eq!(evidence["prior_median"], json!(0.30000000000000004));
        assert_eq!(evidence["prior_readings"], json!(6));
    }

    #[test]
    fn a_prior_short_of_min_prior_readings_or_under_prior_level_decides_nothing() {
        // Three readings of 0.4 before the drop: one short of the 4 needed.
        let mut rule = small_rule(3);
        let mut pairs = vec![(3, 2); 3];
        pairs.extend([(4, 1); 3]);
        assert_eq!(
            decided(&read_all(&mut rule, &minutes(&pairs))),
            Vec::<i64>::new()
        );
        // Six readings of 0.24, under the prior level of 0.25; then of 0.28.
        let decided_after = |share_of_25: u32| {
            let mut rule = LogShareDrop::new(&LogShareDropParams {
                min_lines: 25,
                hold_readings: 3,
                prior_minutes: 6,
                min_prior_readings: 4,
                ..params()
            });
            let mut pairs = vec![(25 - share_of_25, share_of_25); 6];
            pairs.extend([(24, 1); 3]);
            decided(&read_all(&mut rule, &minutes(&pairs)))
        };
        assert_eq!(decided_after(6), Vec::<i64>::new());
        assert_eq!(decided_after(7), [9], "0.28 is enough");
    }

    #[test]
    fn a_series_keeps_its_held_readings_and_the_prior_before_them_only() {
        let mut rule = small_rule(3);
        let readings = read_all(&mut rule, &minutes(&[(3, 2); 20]));
        assert_eq!(readings.len(), 40);
        let kept = rule.kept(APACHE02);
        let at: Vec<i64> = kept.iter().map(|(at, _)| (at - T) / MINUTE).collect();
        assert_eq!(
            at,
            (12..=20).collect::<Vec<_>>(),
            "6 prior minutes and 3 held"
        );
        assert_eq!(rule.kept("apache03"), []);
    }

    #[test]
    fn a_decision_s_evidence_names_its_share_its_hold_and_its_prior() {
        let mut rule = small_rule(3);
        let mut pairs = vec![(3, 2); 6];
        pairs.extend([(4, 1); 3]);
        let readings = read_all(&mut rule, &minutes(&pairs));
        let decision = readings
            .iter()
            .find_map(|reading| reading.decision.clone())
            .unwrap();
        assert_eq!(
            (decision.component.as_str(), decision.family.as_str()),
            (APACHE02, "network")
        );
        let expected = json!({
            "family": "network", "rule": "log_share_drop", "series": "log_share:apache_access_log",
            "minute": "2021-03-04T02:08:00.000Z", "log_name": ACCESS_LOG, "lines": 1,
            "total_lines": 5, "share": 0.2, "level": 0.2, "held_since": "2021-03-04T02:07:00.000Z",
            "hold_readings": 3, "prior_median": 0.4, "prior_readings": 6, "prior_minutes": 6,
            "prior_level": 0.25, "min_prior_readings": 4, "min_lines": 5,
        });
        assert_eq!(decision.evidence, expected);
    }

    // Through the method.

    /// A method with one z family, the log count drop of window 1 (unless `without_count`) and
    /// the log share drop of `small_rule(1)`, under `episode_key`.
    fn method(episode_key: EpisodeKey, without_count: bool) -> RobustZ {
        let count = crate::log_count_drop::tests::LOG_COUNT_DROP_EXPERIMENT;
        let mut config: Json = serde_json::from_str(count).unwrap();
        config["detector"]["log_share_drop"] = json!({
            "family": "network", "log_name": ACCESS_LOG, "components": [APACHE01, APACHE02],
            "min_lines": 5, "level": 0.2, "hold_readings": 1, "prior_minutes": 6,
            "prior_level": 0.25, "min_prior_readings": 4,
        });
        config["detector"]["episode_key"] = json!(episode_key.name());
        if without_count {
            config["detector"]
                .as_object_mut()
                .unwrap()
                .remove("log_count_drop");
        }
        match crate::detector::parse_config(&config.to_string()) {
            Ok(Some(DetectorConfig::RobustZ(params))) => RobustZ::new(&params),
            other => panic!("expected robust_z, got {other:?}"),
        }
    }

    /// (minute from T, component, rule) of each detection.
    fn fired_rules(fired: &[Fired]) -> Vec<(i64, String, String)> {
        let rows = fired.iter().map(|fired| {
            let rule = fired.evidence["rule"].as_str().unwrap().to_owned();
            (
                (fired.detected_at_ms - T) / MINUTE,
                fired.component.clone().unwrap(),
                rule,
            )
        });
        rows.collect()
    }

    #[test]
    fn the_log_count_drop_opens_the_episode_when_both_log_rules_decide_at_one_clock() {
        // apache02 writes 4 lines in 6 minutes, then none: its count falls under half the minute
        // before, and its share to 0, in one minute.
        let mut pairs = vec![(6, 4); 6];
        pairs.push((10, 0));
        pairs.push((6, 4));
        let fired = feed(&mut method(EpisodeKey::Component, false), &minutes(&pairs));
        let expected = vec![(7, APACHE02.to_owned(), "log_count_drop".to_owned())];
        assert_eq!(fired_rules(&fired), expected);
        let fired = feed(
            &mut method(EpisodeKey::ComponentFamily, false),
            &minutes(&pairs),
        );
        assert_eq!(fired_rules(&fired), expected, "one family, network");
        let fired = feed(&mut method(EpisodeKey::Component, true), &minutes(&pairs));
        let expected = vec![(7, APACHE02.to_owned(), "log_share_drop".to_owned())];
        assert_eq!(fired_rules(&fired), expected);
    }
}
