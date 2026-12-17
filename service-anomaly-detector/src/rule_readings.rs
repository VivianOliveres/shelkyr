//! The readings and the decisions of the rule table of the `robust_z` method
//! (`rule_levels.rs`; the contract `rule_level.v1` is the docstring of
//! `pipelines/src/steps/fit_rule_levels.py`, the reference `pipelines/src/ml/rule_features.py`).
//! Only the rules the experiment enables read anything.
//!
//! - KPI readings: a `metric_container` row whose `kpi_name` ends with a rule's suffix, of a
//!   component of the rule's types, is a reading of the series (`cmdb_id`, `kpi_name`), at the
//!   envelope's event time. A non-finite value is no reading, nor is a point whose event time is
//!   not after its series' last reading (in a replay the stream is in that order).
//! - Trace readings, by UTC minute of the replay clock, a minute judged once when the clock
//!   reaches its end, its readings at that end; the end marker judges nothing. The inbound gap
//!   (`trace:inbound_gap`) of a component of the rule's types is the mean of `client duration -
//!   server duration` over the calls it is the callee of in the minute, whatever the caller, a
//!   reading with at least `min_calls` calls: the calls and their minute are the edge gap's
//!   (`edge_gap.rs`, `Pairing`). The tier share (`trace:tier_share`) of a member of `tiers` is
//!   its server spans over its tier's in the minute, 0 for a member without any, a reading for
//!   every member when the tier holds at least `min_tier_spans`: the count is the tier share
//!   rule's (`tier_share.rs`, `TierCounts`). A minute that gives no reading is skipped.
//! - Statistic: a value rule's is the reading; a rise rule's is the reading minus the lowest
//!   reading of its series in `[t - rise_within_minutes, t)`, none without one (`rise.rs`,
//!   `read_rise_point`).
//! - Level: a fitted rule's is its series' row of the normal state; a rule the table marks not
//!   `fitted` has one level for every series, the experiment's static level (`static_levels`),
//!   and its evidence says so in place of the normal state and the quantile.
//! - Decision, at the reading, with the rule's family: the statistic holds when it is at or
//!   above the level (`above`), at or under it (`below`); a rule with a floor (`floors`,
//!   above only) compares with the larger of the level and the floor, and its evidence names
//!   the floor. A value rule decides when its reading and the `hold_readings - 1` readings of
//!   its series before it all hold, whatever the time between them, and again at each later
//!   reading while they do; a rise rule decides on one reading. A series of a fitted rule
//!   without a level decides nothing; it is still read.
//! - With `restart_silence_minutes`, the container points of the JVM uptimes are read for
//!   restarts, and a decision of a rule silenced after a restart is held until the clock passes
//!   its instant, then dropped or released (`restart_silence.rs`): `observe` returns its
//!   reading without it, `release` returns it.
//! - Order: the trace minutes a clock closes come first, inbound gap then tier share, each in
//!   the order of components and of tiers and members as listed; then the row's own reading.
//!
//! The decisions go through the episodes of the method (`robust_z.rs`). The levels are a normal
//! state read by the consumer before the first row of the run (`store.rs`); this module holds
//! them and reads nothing. Nothing here reads the wall clock; the maps are ordered.

use std::collections::{BTreeMap, VecDeque};

use serde_json::{Value as Json, json};

use crate::consumer::rfc3339;
use crate::edge_gap::{Calls, Pairing};
use crate::message::{MetricContainer, Payload, ReplayMessage, Row, TraceSpan};
use crate::restart_silence::RestartSilence;
use crate::rise::read_rise_point;
use crate::robust_z::{Decision, MS_PER_MINUTE};
use crate::rule_levels::{
    INBOUND_GAP, Level, LevelTable, Reads, Rule, RuleLevelsParams, RuleLevelsRequest, RuleName,
    Statistic, TIER_SHARE,
};
use crate::tier_share::{TierCounts, TierMinute};

/// The statistic of a point and, for a rise, the lowest earlier point of its window.
type PointStatistic = (Option<f64>, Option<(i64, f64)>);

/// What a reading was computed from, beyond its value: what its evidence names.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Basis {
    /// A container point; for a rise rule, the lowest earlier point of the window (event time,
    /// value), None when there is none.
    Point { lowest: Option<(i64, f64)> },
    /// The calls of a minute to a component.
    Inbound { calls: u32 },
    /// The server spans of a member of a tier, and of the tier, in a minute.
    Tier {
        tier: String,
        spans: u32,
        tier_spans: u32,
    },
}

/// One reading of one series of a rule.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Reading {
    pub(crate) rule: RuleName,
    pub(crate) component: String,
    pub(crate) series: String,
    /// A point's event time, a minute's end.
    pub(crate) at_ms: i64,
    pub(crate) value: f64,
    /// What is compared with the level: the value, or the rise, None without an earlier
    /// reading in the window.
    pub(crate) statistic: Option<f64>,
    pub(crate) basis: Basis,
}

/// What a reading is compared with: its series' fitted level, or its rule's static level.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Threshold {
    Fitted(Level),
    Static(f64),
}

impl Threshold {
    fn level(self) -> f64 {
        match self {
            Threshold::Fitted(level) => level.level,
            Threshold::Static(level) => level,
        }
    }
}

/// A reading and the decision it makes, if any.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Judged {
    pub(crate) reading: Reading,
    pub(crate) decision: Option<Decision>,
}

/// The state of one series.
#[derive(Clone, Debug, Default, PartialEq)]
struct SeriesState {
    /// A value rule: the time of its last reading.
    last_ms: Option<i64>,
    /// A rise rule: its points in the window (`read_rise_point`).
    points: VecDeque<(i64, f64)>,
    /// Its latest readings that hold, in a row, and the time of the first of them.
    held: u32,
    held_since_ms: i64,
}

/// The rule table of a run: its parameters, its levels once loaded, its series.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RuleLevels {
    params: RuleLevelsParams,
    within_ms: i64,
    /// None until the consumer hands the version over.
    levels: Option<LevelTable>,
    series: BTreeMap<(RuleName, String, String), SeriesState>,
    /// The calls, when the inbound gap is enabled.
    pairing: Option<Pairing<()>>,
    /// The tier counts, when the tier share is enabled.
    tiers: Option<TierCounts>,
    /// The restarts and the decisions held, with `restart_silence_minutes`.
    silence: Option<RestartSilence>,
}

/// The inbound calls of each callee component of a closed minute, by `cmdb_id`.
type InboundCalls = BTreeMap<String, Calls>;

impl RuleLevels {
    pub(crate) fn new(params: &RuleLevelsParams) -> Self {
        let enabled = |rule: RuleName| params.rules.contains(&rule);
        Self {
            params: params.clone(),
            within_ms: i64::from(params.rise_within_minutes) * MS_PER_MINUTE,
            levels: None,
            series: BTreeMap::new(),
            pairing: enabled(RuleName::InboundGapHigh)
                .then(|| Pairing::calls_only(params.pairing_minutes)),
            tiers: enabled(RuleName::TierShareLow).then(|| TierCounts::new(&params.tiers)),
            silence: params.restart_silence_minutes.map(RestartSilence::new),
        }
    }

    /// The version to read and the fitted rules it must hold, until it is loaded.
    pub(crate) fn needed(&self) -> Option<RuleLevelsRequest> {
        self.levels.is_none().then(|| RuleLevelsRequest {
            version: self.params.normal_state.clone(),
            rules: self.params.fitted_rules(),
        })
    }

    pub(crate) fn load(&mut self, levels: LevelTable) {
        self.levels = Some(levels);
    }

    /// The spans the inbound gap dropped without their pair in this run; None without it.
    pub(crate) fn unpaired_spans(&self) -> Option<u64> {
        self.pairing.as_ref().map(Pairing::unpaired_spans)
    }

    /// The readings at `clock_ms`, the replay clock after `message`, each with its decision:
    /// those of the trace minutes the clock closes, then `message`'s, a container point. A span
    /// is read into the open minute. A decision of a rule silenced after a restart is held,
    /// with a restart silence: its reading is returned without it (`release`).
    pub(crate) fn observe(&mut self, clock_ms: i64, message: &ReplayMessage) -> Vec<Judged> {
        let mut readings = self.minute_readings(clock_ms);
        match &message.payload {
            Payload::Row(Row::TraceSpan(span)) => self.read_span(span, clock_ms),
            Payload::Row(Row::MetricContainer(row)) => {
                self.read_restart(row, message.available_time_ms);
                readings.extend(self.read_point(row, message.event_time_ms));
            }
            _ => {}
        }
        readings
            .into_iter()
            .map(|reading| {
                let judged = self.judge(reading, clock_ms);
                self.held_back(judged, clock_ms)
            })
            .collect()
    }

    /// The decisions held that `clock_ms` has passed and that no restart silences, in the
    /// order taken: called before the row of that clock is read. None without a silence.
    pub(crate) fn release(&mut self, clock_ms: i64) -> Vec<Judged> {
        self.silence
            .as_mut()
            .map(|silence| silence.release(clock_ms))
            .unwrap_or_default()
    }

    /// The container point `row`, available at `available_ms`, read for a restart, with a
    /// restart silence.
    fn read_restart(&mut self, row: &MetricContainer, available_ms: i64) {
        if let Some(silence) = self.silence.as_mut() {
            silence.read(row, available_ms);
        }
    }

    /// `judged`, its decision taken out and held when it has one, its rule is silenced after a
    /// restart and the run has a silence.
    fn held_back(&mut self, mut judged: Judged, clock_ms: i64) -> Judged {
        let silenced = judged.reading.rule.rule().silent_after_restart;
        let holds = silenced && judged.decision.is_some();
        if let Some(silence) = self.silence.as_mut().filter(|_| holds) {
            silence.hold(clock_ms, judged.clone());
            judged.decision = None;
        }
        judged
    }

    /// The readings of the trace minutes `clock_ms` closes: inbound gap, then tier share.
    fn minute_readings(&mut self, clock_ms: i64) -> Vec<Reading> {
        let mut readings = self.inbound_readings(clock_ms);
        readings.extend(self.tier_readings(clock_ms));
        readings
    }

    fn read_span(&mut self, span: &TraceSpan, clock_ms: i64) {
        if let Some(pairing) = self.pairing.as_mut() {
            pairing.read(span, clock_ms);
        }
        if let Some(tiers) = self.tiers.as_mut() {
            tiers.read(span, clock_ms);
        }
    }

    /// The minute the clock closes and the calls of each callee of the inbound gap's types.
    fn close_inbound(&mut self, clock_ms: i64) -> Option<(i64, InboundCalls)> {
        let pairing = self.pairing.as_mut()?;
        let (minute, calls) = pairing.close(clock_ms)?;
        let rule = RuleName::InboundGapHigh.rule();
        let callees = calls.into_iter().filter_map(|((_, callee), calls)| {
            let name = pairing.component_name(callee)?;
            rule.reads_component(name).then(|| (name.to_owned(), calls))
        });
        let mut inbound = InboundCalls::new();
        for (name, calls) in callees {
            let total = inbound.entry(name).or_default();
            total.gap_sum_ms = total.gap_sum_ms.saturating_add(calls.gap_sum_ms);
            total.count = total.count.saturating_add(calls.count);
        }
        Some((minute, inbound))
    }

    fn inbound_readings(&mut self, clock_ms: i64) -> Vec<Reading> {
        let Some((minute, inbound)) = self.close_inbound(clock_ms) else {
            return Vec::new();
        };
        let at_ms = minute.saturating_add(MS_PER_MINUTE);
        inbound
            .into_iter()
            .filter(|(_, calls)| calls.count >= self.params.min_calls)
            .map(|(component, calls)| Reading {
                rule: RuleName::InboundGapHigh,
                component,
                series: INBOUND_GAP.to_owned(),
                at_ms,
                value: calls.gap_sum_ms as f64 / f64::from(calls.count),
                statistic: Some(calls.gap_sum_ms as f64 / f64::from(calls.count)),
                basis: Basis::Inbound { calls: calls.count },
            })
            .collect()
    }

    fn close_tiers(&mut self, clock_ms: i64) -> Option<(i64, Vec<TierMinute>)> {
        self.tiers.as_mut()?.close(clock_ms)
    }

    fn tier_readings(&mut self, clock_ms: i64) -> Vec<Reading> {
        let Some((minute, closed)) = self.close_tiers(clock_ms) else {
            return Vec::new();
        };
        let Some(tiers) = self.tiers.as_ref() else {
            return Vec::new();
        };
        let at_ms = minute.saturating_add(MS_PER_MINUTE);
        closed
            .iter()
            .filter(|tier| tier.tier_spans >= self.params.min_tier_spans)
            .flat_map(|tier| tier_shares(tiers, tier, at_ms))
            .collect()
    }

    /// The reading of the container point `row` at `event_ms`, when an enabled rule reads it.
    fn read_point(&mut self, row: &MetricContainer, event_ms: i64) -> Option<Reading> {
        if !row.value.is_finite() {
            return None;
        }
        let rule = self.rule_of_point(row)?;
        let key = (rule.name, row.cmdb_id.clone(), row.kpi_name.clone());
        let state = self.series.entry(key).or_default();
        let point = (event_ms, row.value);
        let (statistic, lowest) = match rule.statistic {
            Statistic::Value => state.read_value(point)?,
            Statistic::Rise => state.read_rise(self.within_ms, point)?,
        };
        Some(Reading {
            rule: rule.name,
            component: row.cmdb_id.clone(),
            series: row.kpi_name.clone(),
            at_ms: event_ms,
            value: row.value,
            statistic,
            basis: Basis::Point { lowest },
        })
    }

    /// The enabled rule that reads the container point `row`, if any.
    fn rule_of_point(&self, row: &MetricContainer) -> Option<&'static Rule> {
        self.params
            .rules
            .iter()
            .map(|rule| rule.rule())
            .find(|rule| {
                matches!(rule.reads, Reads::Kpi(suffix) if row.kpi_name.ends_with(suffix))
                    && rule.reads_component(&row.cmdb_id)
            })
    }

    /// `reading` and its decision at `clock_ms`: its series' run of readings that hold moves
    /// on, and it decides when its rule says it does.
    fn judge(&mut self, reading: Reading, clock_ms: i64) -> Judged {
        let rule = reading.rule.rule();
        let level = self.threshold_of(&reading);
        let holds = level
            .zip(reading.statistic)
            .is_some_and(|(level, statistic)| {
                let threshold = self.params.threshold(rule.name, level.level());
                rule.direction.holds(statistic, threshold)
            });
        let key = (
            reading.rule,
            reading.component.clone(),
            reading.series.clone(),
        );
        let held = self
            .series
            .entry(key)
            .or_default()
            .hold(holds, reading.at_ms);
        let decides = match rule.statistic {
            Statistic::Value => held.0 >= self.params.hold_readings,
            Statistic::Rise => holds,
        };
        let decision = level
            .filter(|_| decides)
            .map(|level| self.decision(&reading, (level, held), clock_ms));
        Judged { reading, decision }
    }

    /// What `reading` is compared with: its rule's static level, or its series' level once
    /// loaded; None for a series of a fitted rule without one.
    fn threshold_of(&self, reading: &Reading) -> Option<Threshold> {
        if !reading.rule.rule().fitted {
            let level = self.params.static_levels.get(&reading.rule);
            return level.copied().map(Threshold::Static);
        }
        let key = (reading.component.clone(), reading.series.clone());
        let level = self.levels.as_ref()?.get(&key);
        level.copied().map(Threshold::Fitted)
    }

    /// The decision of `reading` against `level` at `clock_ms`, `held` its series' run of
    /// readings that hold (how many, since when).
    fn decision(
        &self,
        reading: &Reading,
        (level, held): (Threshold, (u32, i64)),
        clock_ms: i64,
    ) -> Decision {
        let rule = reading.rule.rule();
        let mut evidence = json!({
            "family": rule.family,
            "rule": rule.name.name(),
            "series": reading.series,
            "statistic": rule.statistic.name(),
            "direction": rule.direction.name(),
            "level": level.level(),
            "value": reading.value,
            "decided_at": rfc3339(clock_ms),
        });
        let [held, floor] = self.rule_evidence(rule, held);
        let extra = [
            Some(self.level_evidence(level)),
            Some(self.basis_evidence(reading)),
            held,
            floor,
        ];
        if let Some(fields) = evidence.as_object_mut() {
            fields.extend(extra.into_iter().flatten().filter_map(object).flatten());
        }
        Decision {
            component: reading.component.clone(),
            family: rule.family.to_owned(),
            evidence,
        }
    }

    /// What the evidence names of where `level` comes from: the normal state and the quantile
    /// of a fitted level, the experiment's static levels.
    fn level_evidence(&self, level: Threshold) -> Json {
        match level {
            Threshold::Fitted(level) => json!({
                "normal_state": self.params.normal_state,
                "quantile": level.quantile,
            }),
            Threshold::Static(_) => json!({"level_source": "static_levels"}),
        }
    }

    /// What the evidence of a decision of `rule` names of the rule's parameters: for a value
    /// rule, `held` its series' run of readings that hold (how many, since when) and the
    /// readings it must hold; for a rule with a floor, the floor.
    fn rule_evidence(&self, rule: &Rule, held: (u32, i64)) -> [Option<Json>; 2] {
        let held = (rule.statistic == Statistic::Value).then(|| {
            json!({
                "held_readings": held.0,
                "held_since": rfc3339(held.1),
                "hold_readings": self.params.hold_readings,
            })
        });
        let floor = self.params.floors.get(&rule.name);
        [held, floor.map(|floor| json!({"floor": floor}))]
    }

    /// What the evidence names of what `reading` was computed from.
    fn basis_evidence(&self, reading: &Reading) -> Json {
        let minute = rfc3339(reading.at_ms.saturating_sub(MS_PER_MINUTE));
        match &reading.basis {
            Basis::Point { lowest: None } => json!({"event_time": rfc3339(reading.at_ms)}),
            Basis::Point {
                lowest: Some((lowest_ms, lowest)),
            } => json!({
                "event_time": rfc3339(reading.at_ms),
                "rise": reading.statistic,
                "lowest": lowest,
                "lowest_event_time": rfc3339(*lowest_ms),
                "within_minutes": self.params.rise_within_minutes,
            }),
            Basis::Inbound { calls } => json!({"minute": minute, "calls": calls}),
            Basis::Tier {
                tier,
                spans,
                tier_spans,
            } => json!({"minute": minute, "tier": tier, "spans": spans, "tier_spans": tier_spans}),
        }
    }
}

/// The fields of `value`, when it is an object.
fn object(value: Json) -> Option<serde_json::Map<String, Json>> {
    match value {
        Json::Object(fields) => Some(fields),
        _ => None,
    }
}

impl SeriesState {
    /// The statistic of the point `(event_ms, value)` of a value rule, its value; None when the
    /// point is not after the series' last.
    fn read_value(&mut self, (event_ms, value): (i64, f64)) -> Option<PointStatistic> {
        if self.last_ms.is_some_and(|last| last >= event_ms) {
            return None;
        }
        self.last_ms = Some(event_ms);
        Some((Some(value), None))
    }

    /// The statistic of the point `(event_ms, value)` of a rise rule, its rise over the lowest
    /// point of the `within_ms` before it, and that point; None when the point is not after the
    /// series' last.
    fn read_rise(
        &mut self,
        within_ms: i64,
        (event_ms, value): (i64, f64),
    ) -> Option<PointStatistic> {
        let lowest = read_rise_point(&mut self.points, within_ms, (event_ms, value))?;
        Some((lowest.map(|(_, low)| value - low), lowest))
    }

    /// The run of readings that hold after a reading at `at_ms` that `holds` or not: how many,
    /// since when.
    fn hold(&mut self, holds: bool, at_ms: i64) -> (u32, i64) {
        if !holds {
            self.held = 0;
        } else if self.held == 0 {
            (self.held, self.held_since_ms) = (1, at_ms);
        } else {
            self.held = self.held.saturating_add(1);
        }
        (self.held, self.held_since_ms)
    }
}

/// The share of each member of `tier`, a valid tier of a closed minute, read at `at_ms`.
fn tier_shares(tiers: &TierCounts, tier: &TierMinute, at_ms: i64) -> Vec<Reading> {
    tier.members
        .iter()
        .map(|(member, spans)| Reading {
            rule: RuleName::TierShareLow,
            component: tiers.member_name(*member).to_owned(),
            series: TIER_SHARE.to_owned(),
            at_ms,
            value: f64::from(*spans) / f64::from(tier.tier_spans),
            statistic: Some(f64::from(*spans) / f64::from(tier.tier_spans)),
            basis: Basis::Tier {
                tier: tiers.tier_name(tier.tier).to_owned(),
                spans: *spans,
                tier_spans: tier.tier_spans,
            },
        })
        .collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::edge_gap::tests::span_of;
    use crate::message::LogService;
    use crate::message::Row;
    use crate::restart_silence::RESTART_SERIES;
    use crate::rule_levels::{RULES, floors, level_of, restart_silence, static_levels};

    /// The parity fixture of the contract, written by the Python reference
    /// (`tests/fixtures/generate_rule_levels.py`).
    pub(crate) fn fixture() -> Json {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/rule_levels.json"
        );
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    fn integer(value: &Json) -> u32 {
        u32::try_from(value.as_u64().unwrap()).unwrap()
    }

    /// The parameters of the fixture, every rule enabled.
    pub(crate) fn fixture_params(fixture: &Json) -> RuleLevelsParams {
        let parameters = &fixture["parameters"];
        RuleLevelsParams {
            normal_state: "rule-levels-fixture".into(),
            rules: RULES.map(|rule| rule.name).to_vec(),
            hold_readings: integer(&parameters["readings"]),
            rise_within_minutes: integer(&parameters["rise_within_minutes"]),
            min_calls: integer(&parameters["min_calls"]),
            pairing_minutes: integer(&parameters["pairing_minutes"]),
            min_tier_spans: integer(&parameters["min_tier_spans"]),
            tiers: serde_json::from_value(parameters["tiers"].clone()).unwrap(),
            // Read as an experiment's are, so that the fixture's pass their checks.
            floors: floors(Some(&parameters["floors"]), &RULES.map(|rule| rule.name)).unwrap(),
            static_levels: static_levels(
                Some(&parameters["static_levels"]),
                &RULES.map(|rule| rule.name),
            )
            .unwrap(),
            restart_silence_minutes: restart_silence(
                Some(&parameters["restart_silence_minutes"]),
                &RULES.map(|rule| rule.name),
            )
            .unwrap(),
        }
    }

    /// The levels of the fixture's normal state, each row read as the store reads it.
    pub(crate) fn fixture_levels(fixture: &Json) -> LevelTable {
        let rows = fixture["normal_state"].as_array().unwrap();
        rows.iter()
            .map(|row| {
                let key = (
                    row["component"].as_str().unwrap(),
                    row["series"].as_str().unwrap(),
                );
                let payload = row["payload"].to_string();
                let level = level_of(key, row["payload_kind"].as_str().unwrap(), &payload);
                ((key.0.to_owned(), key.1.to_owned()), level.unwrap())
            })
            .collect()
    }

    fn message(row: &Json, payload: Row) -> ReplayMessage {
        ReplayMessage {
            experiment_id: "8704edb991a5ef24".into(),
            replay_run_id: "run-a".into(),
            event_time_ms: row["event_time_ms"].as_i64().unwrap(),
            available_time_ms: row["available_time_ms"].as_i64().unwrap(),
            payload: Payload::Row(payload),
        }
    }

    fn text(row: &Json, key: &str) -> String {
        row[key].as_str().unwrap().to_owned()
    }

    /// The fixture's container points, log lines and spans as the replay publishes them: in
    /// available time, then in the order of the signals (`contract.SIGNALS`), each list being
    /// in the stream's order already.
    pub(crate) fn fixture_stream(fixture: &Json) -> Vec<ReplayMessage> {
        let points = fixture["container"].as_array().unwrap().iter().map(|row| {
            let point = MetricContainer {
                timestamp: row["timestamp"].as_i64().unwrap(),
                cmdb_id: text(row, "cmdb_id"),
                kpi_name: text(row, "kpi_name"),
                value: row["value"].as_f64().unwrap(),
            };
            message(row, Row::MetricContainer(point))
        });
        let spans = fixture["spans"].as_array().unwrap().iter().map(|row| {
            let span = TraceSpan {
                timestamp: row["timestamp"].as_i64().unwrap(),
                cmdb_id: text(row, "cmdb_id"),
                parent_id: text(row, "parent_id"),
                span_id: text(row, "span_id"),
                trace_id: text(row, "trace_id"),
                duration: row["duration"].as_i64().unwrap(),
            };
            message(row, Row::TraceSpan(span))
        });
        let lines = fixture["logs"].as_array().unwrap().iter().map(log_line);
        let mut stream: Vec<ReplayMessage> = points.chain(lines).chain(spans).collect();
        stream.sort_by_key(|message| message.available_time_ms);
        stream
    }

    /// The fixture's log line `row` as the replay publishes it.
    fn log_line(row: &Json) -> ReplayMessage {
        let line = LogService {
            log_id: text(row, "log_id"),
            timestamp: row["timestamp"].as_i64().unwrap(),
            cmdb_id: text(row, "cmdb_id"),
            log_name: text(row, "log_name"),
            value: text(row, "value"),
        };
        message(row, Row::LogService(line))
    }

    /// The end of the last minute of `stream`, and one minute more: every trace minute is
    /// closed at that clock.
    fn after_the_last_minute(stream: &[ReplayMessage]) -> i64 {
        let last = stream
            .iter()
            .map(|message| message.available_time_ms)
            .max()
            .unwrap();
        crate::robust_z::minute_of(last) + 2 * MS_PER_MINUTE
    }

    /// A reading judged, or a decision held then released (`released` true).
    struct Seen {
        released: bool,
        judged: Judged,
    }

    /// What `rules`, holding the fixture's levels, judges on `stream`, the clock being each
    /// message's available time, then a clock past the last minute: the decisions held are
    /// released before each message is read, as the method does.
    fn judged_on(rules: &mut RuleLevels, stream: &[ReplayMessage]) -> Vec<Seen> {
        let seen = |released: bool| move |judged: Judged| Seen { released, judged };
        let mut judged: Vec<Seen> = Vec::new();
        for message in stream {
            let clock = message.available_time_ms;
            judged.extend(rules.release(clock).into_iter().map(seen(true)));
            judged.extend(rules.observe(clock, message).into_iter().map(seen(false)));
        }
        let end = after_the_last_minute(stream);
        judged.extend(rules.release(end).into_iter().map(seen(true)));
        let closed = rules.minute_readings(end);
        let closed = closed.into_iter().map(|reading| rules.judge(reading, end));
        judged.extend(closed.map(seen(false)));
        judged
    }

    fn fixture_judged() -> Vec<Seen> {
        let fixture = fixture();
        let mut rules = RuleLevels::new(&fixture_params(&fixture));
        rules.load(fixture_levels(&fixture));
        judged_on(&mut rules, &fixture_stream(&fixture))
    }

    fn close(expected: f64, found: f64, tolerance: f64) -> bool {
        expected == found || (expected - found).abs() <= tolerance * expected.abs().max(found.abs())
    }

    fn tolerance() -> f64 {
        fixture()["parameters"]["relative_tolerance"]
            .as_f64()
            .unwrap()
    }

    /// The per-minute calls and tier spans the trace readings are computed from.
    type Intermediates = (Vec<(String, i64, u32, f64)>, Vec<TierRow>);

    /// The calls of each callee in `minute`: (component, minute, calls, mean gap).
    fn inbound_rows(minute: i64, calls: InboundCalls) -> Vec<(String, i64, u32, f64)> {
        let row = |(component, calls): (String, Calls)| {
            let gap = calls.gap_sum_ms as f64 / f64::from(calls.count);
            (component, minute, calls.count, gap)
        };
        calls.into_iter().map(row).collect()
    }

    /// (rule, component, series, time) of a reading.
    type ReadingKey = (String, String, String, i64);

    /// (tier, component, minute, spans, tier spans).
    type TierRow = (String, String, i64, u32, u32);

    /// The spans of each member of each tier holding any in `minute`.
    fn tier_rows(counts: &TierCounts, minute: i64, closed: &[TierMinute]) -> Vec<TierRow> {
        let valid = closed.iter().filter(|tier| tier.tier_spans > 0);
        let members = valid.flat_map(|tier| tier.members.iter().map(move |member| (tier, member)));
        let row = |(tier, (member, spans)): (&TierMinute, &(usize, u32))| {
            let tier_name = counts.tier_name(tier.tier).to_owned();
            let member = counts.member_name(*member).to_owned();
            (tier_name, member, minute, *spans, tier.tier_spans)
        };
        members.map(row).collect()
    }

    /// The calls and tier spans of every minute of the fixture, the minutes closed as the
    /// readings close them, then at a clock past the last.
    fn intermediates() -> Intermediates {
        let fixture = fixture();
        let mut rules = RuleLevels::new(&fixture_params(&fixture));
        let stream = fixture_stream(&fixture);
        let clocks = stream
            .iter()
            .map(|message| (message.available_time_ms, Some(message)));
        let (mut inbound, mut tiers) = (Vec::new(), Vec::new());
        for (clock, message) in clocks.chain([(after_the_last_minute(&stream), None)]) {
            let calls = rules.close_inbound(clock);
            inbound.extend(
                calls
                    .map(|(minute, calls)| inbound_rows(minute, calls))
                    .unwrap_or_default(),
            );
            let closed = rules.close_tiers(clock).unwrap_or_default();
            tiers.extend(tier_rows(
                rules.tiers.as_ref().unwrap(),
                closed.0,
                &closed.1,
            ));
            let span = message.and_then(|message| span_of(message));
            span.into_iter()
                .for_each(|span| rules.read_span(span, clock));
        }
        (inbound, tiers)
    }

    /// The rule table as the fixture writes it.
    fn rule_table() -> Json {
        let table: Vec<Json> = RULES
            .iter()
            .map(|rule| {
                json!({
                    "name": rule.name.name(),
                    "family": rule.family,
                    "series": rule.series(),
                    "types": rule.types,
                    "statistic": rule.statistic.name(),
                    "direction": rule.direction.name(),
                    "fitted": rule.fitted,
                    "silent_after_restart": rule.silent_after_restart,
                })
            })
            .collect();
        Json::from(table)
    }

    #[test]
    fn the_rule_table_and_parameters_are_the_fixture_s() {
        let fixture = fixture();
        assert_eq!(rule_table(), fixture["rules"]);
        assert_eq!(fixture["restart_series"], RESTART_SERIES);
        assert_eq!(fixture["kind"], crate::rule_levels::KIND);
        let params = fixture_params(&fixture);
        assert_eq!(fixture["parameters"]["tiers"], json!(params.tiers));
        let keys: Vec<&String> = fixture["parameters"].as_object().unwrap().keys().collect();
        let expected = [
            "floors",
            "log_share_drop",
            "min_calls",
            "min_tier_spans",
            "pairing_minutes",
            "readings",
            "relative_tolerance",
            "restart_silence_minutes",
            "rise_within_minutes",
            "static_levels",
            "tiers",
        ];
        assert_eq!(keys, expected, "a parameter the fixture adds is read here");
    }

    #[test]
    fn the_static_levels_and_the_restart_silence_of_the_fixture_are_read() {
        let params = fixture_params(&fixture());
        let read = (params.static_levels, params.restart_silence_minutes);
        assert_eq!(read.0.len(), 1, "{read:?}");
        assert!(read.1.is_some(), "{read:?}");
    }

    #[test]
    fn the_inbound_calls_of_each_minute_are_the_reference_s() {
        let (inbound, _) = intermediates();
        let fixture = fixture();
        let expected: Vec<(String, i64, u32, f64)> = fixture["inbound_calls"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                let minute = row["minute_ms"].as_i64().unwrap();
                (
                    text(row, "component"),
                    minute,
                    integer(&row["calls"]),
                    row["gap"].as_f64().unwrap(),
                )
            })
            .collect();
        assert_eq!(inbound.len(), expected.len(), "{inbound:?}");
        for (found, expected) in inbound.iter().zip(&expected) {
            assert_eq!(
                (&found.0, found.1, found.2),
                (&expected.0, expected.1, expected.2)
            );
            assert!(
                close(expected.3, found.3, tolerance()),
                "{found:?} {expected:?}"
            );
        }
    }

    #[test]
    fn the_tier_spans_of_each_minute_are_the_reference_s() {
        let (_, mut tiers) = intermediates();
        let fixture = fixture();
        let mut expected: Vec<TierRow> = fixture["tier_spans"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                let (spans, tier_spans) = (integer(&row["spans"]), integer(&row["tier_spans"]));
                let minute = row["minute_ms"].as_i64().unwrap();
                (
                    text(row, "tier"),
                    text(row, "component"),
                    minute,
                    spans,
                    tier_spans,
                )
            })
            .collect();
        tiers.sort();
        expected.sort();
        assert_eq!(tiers, expected);
    }

    /// A reading as the parity compares it: its key, value and statistic.
    type ComparedReading = (ReadingKey, f64, Option<f64>);

    /// The readings Rust computes on the fixture, in key order.
    fn found_readings() -> Vec<ComparedReading> {
        let mut found: Vec<ComparedReading> = fixture_judged()
            .into_iter()
            .filter(|seen| !seen.released)
            .map(|seen| seen.judged.reading)
            .map(|read| {
                let key = (
                    read.rule.name().to_owned(),
                    read.component,
                    read.series,
                    read.at_ms,
                );
                (key, read.value, read.statistic)
            })
            .collect();
        found.sort_by(|a, b| a.0.cmp(&b.0));
        found
    }

    /// The readings of the reference, in key order.
    fn expected_readings() -> Vec<ComparedReading> {
        let fixture = fixture();
        let row = |row: &Json| {
            let at = row["at_ms"].as_i64().unwrap();
            let key = (
                text(row, "rule"),
                text(row, "component"),
                text(row, "series"),
                at,
            );
            (
                key,
                row["value"].as_f64().unwrap(),
                row["statistic"].as_f64(),
            )
        };
        let mut expected: Vec<ComparedReading> = fixture["readings"]
            .as_array()
            .unwrap()
            .iter()
            .map(row)
            .collect();
        expected.sort_by(|a, b| a.0.cmp(&b.0));
        expected
    }

    #[test]
    fn the_readings_and_statistics_are_the_reference_s() {
        let (found, expected) = (found_readings(), expected_readings());
        let keys =
            |rows: &[ComparedReading]| rows.iter().map(|row| row.0.clone()).collect::<Vec<_>>();
        assert_eq!(keys(&found), keys(&expected));
        for (found, expected) in found.iter().zip(&expected) {
            let value = close(expected.1, found.1, tolerance());
            let statistic = match (expected.2, found.2) {
                (Some(expected), Some(found)) => close(expected, found, tolerance()),
                (expected, found) => expected.is_none() && found.is_none(),
            };
            assert!(value && statistic, "{found:?} {expected:?}");
        }
    }

    #[test]
    fn the_decisions_are_the_reference_s() {
        let found: Vec<Json> = fixture_judged()
            .into_iter()
            .filter_map(|seen| {
                let decision = seen.judged.decision?;
                let reading = seen.judged.reading;
                Some(json!({
                    "rule": reading.rule.name(), "family": decision.family,
                    "component": decision.component, "series": reading.series,
                    "at_ms": reading.at_ms,
                }))
            })
            .collect();
        let at = |row: &Json| row["at_ms"].as_i64().unwrap();
        assert!(
            found.windows(2).all(|pair| at(&pair[0]) <= at(&pair[1])),
            "{found:?}"
        );
        // The order of the decisions of one instant is not the contract's: both sides are
        // compared in one.
        let key = |row: &Json| (at(row), text(row, "component"), text(row, "rule"));
        let mut expected = fixture()["decisions"].as_array().unwrap().clone();
        let mut found = found;
        found.sort_by_key(key);
        expected.sort_by_key(key);
        assert_eq!(found, expected);
    }

    #[test]
    fn the_restarts_are_the_reference_s() {
        let fixture = fixture();
        let mut silence = RestartSilence::new(60);
        let found: Vec<Json> = fixture_stream(&fixture)
            .iter()
            .filter_map(|message| match &message.payload {
                Payload::Row(Row::MetricContainer(row)) => Some((row, message.available_time_ms)),
                _ => None,
            })
            .filter(|(row, at)| silence.read(row, *at))
            .map(|(row, at)| json!({"component": row.cmdb_id, "series": row.kpi_name, "at_ms": at}))
            .collect();
        let expected = fixture["restarts"].as_array().unwrap();
        assert!(!expected.is_empty());
        assert_eq!(&found, expected);
    }

    // The behaviours, one by one.

    use crate::edge_gap::tests::{calls, in_order, server};
    use crate::robust_z::tests::{T, metric};
    use crate::rule_levels::tests::{CPU_UTIL, JVM_CPU, NOCACHE};
    use crate::tier_share::tests::served;

    const MINUTE: i64 = MS_PER_MINUTE;
    const SECOND: i64 = 1_000;

    /// The rules `enabled` of the fixture's parameters without a restart silence, holding
    /// `levels` (component, series, rule, level).
    fn rules_with(enabled: &[RuleName], levels: &[(&str, &str, RuleName, f64)]) -> RuleLevels {
        let mut params = fixture_params(&fixture());
        params.rules = enabled.to_vec();
        params.restart_silence_minutes = None;
        let mut rules = RuleLevels::new(&params);
        let table = levels.iter().map(|(component, series, rule, level)| {
            let level = Level {
                rule: *rule,
                level: *level,
                quantile: 0.999,
            };
            (((*component).to_owned(), (*series).to_owned()), level)
        });
        rules.load(table.collect());
        rules
    }

    fn feed(rules: &mut RuleLevels, messages: &[ReplayMessage]) -> Vec<Judged> {
        messages
            .iter()
            .flat_map(|message| rules.observe(message.available_time_ms, message))
            .collect()
    }

    /// (component, reading time, statistic) of each reading.
    fn readings(judged: &[Judged]) -> Vec<(&str, i64, Option<f64>)> {
        judged
            .iter()
            .map(|judged| {
                let read = &judged.reading;
                (read.component.as_str(), read.at_ms, read.statistic)
            })
            .collect()
    }

    /// The reading times of the decisions.
    fn decided(judged: &[Judged]) -> Vec<i64> {
        let decides = judged.iter().filter(|judged| judged.decision.is_some());
        decides.map(|judged| judged.reading.at_ms).collect()
    }

    /// The points of `kpi_name` on `component`, a minute apart from T.
    fn points(component: &str, kpi_name: &str, values: &[f64]) -> Vec<ReplayMessage> {
        (0..)
            .zip(values)
            .map(|(index, value)| metric(component, kpi_name, T + index * MINUTE, *value))
            .collect()
    }

    fn cpu_rule() -> RuleLevels {
        rules_with(
            &[RuleName::CpuHigh],
            &[("Tomcat01", CPU_UTIL, RuleName::CpuHigh, 80.0)],
        )
    }

    #[test]
    fn a_value_rule_decides_on_its_third_reading_that_holds_and_again_while_they_hold() {
        let values = [90.0, 80.0, 95.0, 81.0, 79.9, 90.0, 90.0, 90.0];
        let judged = feed(&mut cpu_rule(), &points("Tomcat01", CPU_UTIL, &values));
        assert_eq!(
            decided(&judged),
            [T + 2 * MINUTE, T + 3 * MINUTE, T + 7 * MINUTE]
        );
    }

    #[test]
    fn a_stale_or_non_finite_point_is_no_reading_and_breaks_no_run() {
        let mut messages = points("Tomcat01", CPU_UTIL, &[90.0, 90.0]);
        messages.push(metric("Tomcat01", CPU_UTIL, T + MINUTE, 10.0));
        messages.push(metric("Tomcat01", CPU_UTIL, T + MINUTE - 1, 10.0));
        messages.push(metric("Tomcat01", CPU_UTIL, T + 2 * MINUTE, f64::NAN));
        messages.push(metric("Tomcat01", CPU_UTIL, T + 3 * MINUTE, f64::INFINITY));
        messages.push(metric("Tomcat01", CPU_UTIL, T + 4 * MINUTE, 90.0));
        let judged = feed(&mut cpu_rule(), &messages);
        let times: Vec<i64> = judged.iter().map(|judged| judged.reading.at_ms).collect();
        assert_eq!(times, [T, T + MINUTE, T + 4 * MINUTE]);
        assert_eq!(decided(&judged), [T + 4 * MINUTE]);
    }

    fn memory_rule() -> RuleLevels {
        rules_with(
            &[RuleName::MemoryRise],
            &[("Redis01", NOCACHE, RuleName::MemoryRise, 5.0)],
        )
    }

    #[test]
    fn a_rise_is_over_the_lowest_reading_of_the_window_before_it_none_without_one() {
        let mut messages = points("Redis01", NOCACHE, &[10.0, 12.0]);
        messages.push(metric("Redis01", NOCACHE, T + 5 * MINUTE, 15.0));
        messages.push(metric("Redis01", NOCACHE, T + 6 * MINUTE, 16.0));
        messages.push(metric("Redis01", NOCACHE, T + 6 * MINUTE, 99.0));
        messages.push(metric("Redis01", NOCACHE, T + 12 * MINUTE, 30.0));
        let judged = feed(&mut memory_rule(), &messages);
        let expected = [
            ("Redis01", T, None),
            ("Redis01", T + MINUTE, Some(2.0)),
            ("Redis01", T + 5 * MINUTE, Some(5.0)),
            ("Redis01", T + 6 * MINUTE, Some(4.0)),
            ("Redis01", T + 12 * MINUTE, None),
        ];
        assert_eq!(readings(&judged), expected);
        assert_eq!(
            decided(&judged),
            [T + 5 * MINUTE],
            "a rise decides on one reading"
        );
    }

    #[test]
    fn a_series_without_a_level_is_read_and_decides_nothing() {
        let mut rules = cpu_rule();
        let judged = feed(
            &mut rules,
            &points("Tomcat02", CPU_UTIL, &[99.0, 99.0, 99.0]),
        );
        assert_eq!(judged.len(), 3);
        assert_eq!(decided(&judged), Vec::<i64>::new());
    }

    #[test]
    fn a_rule_reads_the_components_of_its_types_only_and_only_when_enabled() {
        let mut rules = rules_with(&[RuleName::CpuHigh, RuleName::JvmCpuHigh], &[]);
        let mut messages = points("Tomcat01", JVM_CPU, &[1.0]);
        messages.extend(points("dockerA1", CPU_UTIL, &[1.0]));
        messages.extend(points("Tomcat01", NOCACHE, &[1.0]));
        messages.extend(points("MG01", JVM_CPU, &[1.0]));
        let judged = feed(&mut rules, &messages);
        let read: Vec<(RuleName, &str)> = judged
            .iter()
            .map(|judged| (judged.reading.rule, judged.reading.component.as_str()))
            .collect();
        assert_eq!(read, [(RuleName::JvmCpuHigh, "MG01")]);
        assert_eq!(
            rules.unpaired_spans(),
            None,
            "no pairing without the inbound gap"
        );
        assert!(
            rules.tiers.is_none(),
            "no tier count without the tier share"
        );
    }

    fn inbound_rule() -> RuleLevels {
        let level = ("MG01", INBOUND_GAP, RuleName::InboundGapHigh, 300.0);
        rules_with(&[RuleName::InboundGapHigh], &[level])
    }

    #[test]
    fn the_inbound_gap_is_the_mean_over_the_calls_of_every_caller_at_min_calls() {
        let mut messages = calls(("Tomcat01", "MG01"), T, (0, 6), 600);
        messages.extend(calls(("Tomcat02", "MG01"), T, (100, 4), 100));
        messages.extend(calls(("Tomcat01", "MG02"), T, (200, 9), 900));
        messages.extend(calls(("apache01", "IG01"), T, (300, 12), 900));
        messages.push(server("Tomcat03", 400, T + MINUTE + SECOND, 10));
        let judged = feed(&mut inbound_rule(), &in_order(messages));
        assert_eq!(readings(&judged), [("MG01", T + MINUTE, Some(400.0))]);
        assert_eq!(judged[0].reading.basis, Basis::Inbound { calls: 10 });
        assert_eq!(
            decided(&judged),
            Vec::<i64>::new(),
            "a value rule holds 3 readings"
        );
    }

    #[test]
    fn a_trace_minute_is_judged_once_when_the_clock_reaches_its_end() {
        let mut rules = inbound_rule();
        let read = feed(
            &mut rules,
            &in_order(calls(("Tomcat01", "MG01"), T, (0, 10), 600)),
        );
        assert_eq!(read, []);
        assert_eq!(rules.minute_readings(T + MINUTE - 1), []);
        let closed = rules.minute_readings(T + MINUTE);
        assert_eq!(
            closed
                .iter()
                .map(|reading| reading.at_ms)
                .collect::<Vec<_>>(),
            [T + MINUTE]
        );
        assert_eq!(rules.minute_readings(T + 5 * MINUTE), []);
    }

    fn tier_rule() -> RuleLevels {
        let level = ("Tomcat04", TIER_SHARE, RuleName::TierShareLow, 0.0);
        rules_with(&[RuleName::TierShareLow], &[level])
    }

    #[test]
    fn every_member_of_a_tier_at_min_tier_spans_is_read_none_under_it() {
        let mut rules = tier_rule();
        let mut messages = served(T, 0, &[("Tomcat01", 15), ("Tomcat02", 5), ("MG01", 19)]);
        messages.extend(served(T + MINUTE, 100, &[("Tomcat01", 1)]));
        let judged = feed(&mut rules, &messages);
        let expected = [
            ("Tomcat01", T + MINUTE, Some(0.75)),
            ("Tomcat02", T + MINUTE, Some(0.25)),
            ("Tomcat03", T + MINUTE, Some(0.0)),
            ("Tomcat04", T + MINUTE, Some(0.0)),
        ];
        assert_eq!(readings(&judged), expected);
        let basis = Basis::Tier {
            tier: "Tomcat".into(),
            spans: 0,
            tier_spans: 20,
        };
        assert_eq!(judged[3].reading.basis, basis);
    }

    #[test]
    fn levels_are_needed_until_loaded() {
        let rules = RuleLevels::new(&fixture_params(&fixture()));
        let needed = rules.needed().unwrap();
        assert_eq!(needed.version, "rule-levels-fixture");
        let fitted: Vec<RuleName> = RULES
            .iter()
            .filter(|rule| rule.name != RuleName::TierShareLow)
            .map(|rule| rule.name)
            .collect();
        assert_eq!(needed.rules, fitted, "a static rule needs no row");
        assert_eq!(cpu_rule().needed(), None);
    }

    // The restart silence.

    const UPTIME: &str = "JVM-Runtime_7779_JVM_JVM_Uptime";

    /// The memory rise and cpu rules, MG02's memory and Tomcat01's cpu at the fixture's levels,
    /// with a restart silence of `minutes`.
    fn silenced_rules(minutes: u32) -> RuleLevels {
        let mut params = fixture_params(&fixture());
        params.rules = vec![RuleName::MemoryRise, RuleName::CpuHigh];
        params.restart_silence_minutes = Some(minutes);
        let mut rules = RuleLevels::new(&params);
        let level = |rule, level| Level {
            rule,
            level,
            quantile: 0.999,
        };
        rules.load(LevelTable::from([
            (
                ("MG02".to_owned(), NOCACHE.to_owned()),
                level(RuleName::MemoryRise, 1.0),
            ),
            (
                ("Tomcat01".to_owned(), CPU_UTIL.to_owned()),
                level(RuleName::CpuHigh, 80.0),
            ),
        ]));
        rules
    }

    /// (clock, reading time, rule) of each decision of `rules` on `messages`, the decisions
    /// held released before each message is read, as the method does.
    fn decisions_released(
        rules: &mut RuleLevels,
        messages: &[ReplayMessage],
    ) -> Vec<(i64, i64, RuleName)> {
        let mut decided = Vec::new();
        for message in messages {
            let clock = message.available_time_ms;
            let judged = rules.release(clock).into_iter();
            let judged = judged.chain(rules.observe(clock, message));
            let decides = judged.filter(|judged| judged.decision.is_some());
            decided
                .extend(decides.map(|judged| (clock, judged.reading.at_ms, judged.reading.rule)));
        }
        decided
    }

    #[test]
    fn a_silenced_rule_s_decision_is_held_until_the_clock_passes_its_instant() {
        let mut rules = silenced_rules(60);
        let mut messages = points("MG02", NOCACHE, &[10.0, 13.0]);
        messages.extend(points("Tomcat01", CPU_UTIL, &[90.0, 90.0, 90.0]));
        messages.sort_by_key(|message| message.available_time_ms);
        messages.push(metric("Redis01", CPU_UTIL, T + 2 * MINUTE + 1, 1.0));
        let decided = decisions_released(&mut rules, &messages);
        let expected = [
            (T + 2 * MINUTE, T + MINUTE, RuleName::MemoryRise),
            (T + 2 * MINUTE, T + 2 * MINUTE, RuleName::CpuHigh),
        ];
        assert_eq!(decided, expected, "the cpu rule is not silenced: not held");
    }

    #[test]
    fn a_restart_counts_before_a_decision_of_its_instant_whatever_their_order_in_the_stream() {
        let mut rules = silenced_rules(5);
        let messages = [
            metric("MG02", UPTIME, T, 1000.0),
            metric("MG02", NOCACHE, T, 10.0),
            // A rise of 3 at the restart's instant, read before it: dropped.
            metric("MG02", NOCACHE, T + 3 * MINUTE, 13.0),
            metric("MG02", UPTIME, T + 3 * MINUTE, 30.0),
            // A rise of 2 over the reading of 3, whose decision was dropped: dropped, 3 minutes
            // after the restart.
            metric("MG02", NOCACHE, T + 6 * MINUTE, 15.0),
            // A rise of 3 over the reading of 3 again, 5 minutes after the restart: decides.
            metric("MG02", NOCACHE, T + 8 * MINUTE, 16.0),
            metric("Redis01", CPU_UTIL, T + 9 * MINUTE, 1.0),
        ];
        let decided = decisions_released(&mut rules, &messages);
        assert_eq!(
            decided,
            [(T + 9 * MINUTE, T + 8 * MINUTE, RuleName::MemoryRise)]
        );
    }

    // The evidence.

    fn evidence_of(judged: &[Judged]) -> Json {
        let decision = judged
            .iter()
            .rev()
            .find_map(|judged| judged.decision.clone());
        decision.unwrap().evidence
    }

    #[test]
    fn a_value_rule_s_evidence_names_its_series_level_and_held_readings() {
        let judged = feed(
            &mut cpu_rule(),
            &points("Tomcat01", CPU_UTIL, &[90.0, 80.0, 95.0]),
        );
        let expected = json!({
            "family": "cpu", "rule": "cpu_high", "series": CPU_UTIL,
            "normal_state": "rule-levels-fixture", "statistic": "value", "direction": "above",
            "level": 80.0, "quantile": 0.999, "value": 95.0,
            "decided_at": "2021-03-04T02:02:00.000Z", "event_time": "2021-03-04T02:02:00.000Z",
            "held_readings": 3, "held_since": "2021-03-04T02:00:00.000Z", "hold_readings": 3,
        });
        assert_eq!(evidence_of(&judged), expected);
    }

    #[test]
    fn a_rise_rule_s_evidence_names_its_rise_and_the_lowest_reading() {
        let judged = feed(
            &mut memory_rule(),
            &points("Redis01", NOCACHE, &[10.0, 12.0, 16.5]),
        );
        let expected = json!({
            "family": "memory", "rule": "memory_rise", "series": NOCACHE,
            "normal_state": "rule-levels-fixture", "statistic": "rise", "direction": "above",
            "level": 5.0, "quantile": 0.999, "value": 16.5,
            "decided_at": "2021-03-04T02:02:00.000Z", "event_time": "2021-03-04T02:02:00.000Z",
            "rise": 6.5, "lowest": 10.0, "lowest_event_time": "2021-03-04T02:00:00.000Z",
            "within_minutes": 5, "floor": 2.0,
        });
        assert_eq!(evidence_of(&judged), expected);
    }

    #[test]
    fn a_trace_rule_s_evidence_names_its_minute_and_counts() {
        let mut messages = served(T, 0, &[("Tomcat01", 20)]);
        messages.extend(served(T + MINUTE, 100, &[("Tomcat01", 20)]));
        messages.extend(served(T + 2 * MINUTE, 200, &[("Tomcat01", 20)]));
        messages.extend(served(T + 3 * MINUTE, 300, &[("Tomcat01", 1)]));
        // The level is the static one: a row of the normal state of a static rule is not read.
        let expected = json!({
            "family": "network", "rule": "tier_share_low", "series": TIER_SHARE,
            "level_source": "static_levels", "statistic": "value", "direction": "below",
            "level": 0.05, "value": 0.0,
            "decided_at": "2021-03-04T02:03:01.000Z", "minute": "2021-03-04T02:02:00.000Z",
            "tier": "Tomcat", "spans": 0, "tier_spans": 20,
            "held_readings": 3, "held_since": "2021-03-04T02:01:00.000Z", "hold_readings": 3,
        });
        assert_eq!(evidence_of(&feed(&mut tier_rule(), &messages)), expected);
        let mut messages = calls(("Tomcat01", "MG01"), T, (0, 10), 600);
        messages.extend(calls(("Tomcat01", "MG01"), T + MINUTE, (100, 10), 600));
        messages.extend(calls(("Tomcat01", "MG01"), T + 2 * MINUTE, (200, 10), 600));
        messages.push(server("Tomcat01", 400, T + 3 * MINUTE + SECOND, 10));
        let evidence = evidence_of(&feed(&mut inbound_rule(), &in_order(messages)));
        assert_eq!(
            (&evidence["minute"], &evidence["calls"]),
            (&json!("2021-03-04T02:02:00.000Z"), &json!(10))
        );
        assert_eq!(evidence["value"], json!(600.0));
    }

    // Through the method.

    use crate::detector::Fired;
    use crate::robust_z::tests::params as method_base;
    use crate::robust_z::{EpisodeKey, RobustZ, RobustZParams};

    /// The method with no z family, the fixture's rule table and its levels.
    pub(crate) fn method_params() -> RobustZParams {
        RobustZParams {
            families: BTreeMap::new(),
            episode_key: EpisodeKey::ComponentFamily,
            rule_levels: Some(fixture_params(&fixture())),
            ..method_base()
        }
    }

    fn fixture_method() -> RobustZ {
        let mut method = RobustZ::new(&method_params());
        assert!(method.rule_levels_needed().is_some());
        method.load_rule_levels(fixture_levels(&fixture()));
        assert_eq!(method.rule_levels_needed(), None);
        method
    }

    fn fired_on_fixture() -> Vec<Fired> {
        let stream = fixture_stream(&fixture());
        crate::robust_z::tests::feed(&mut fixture_method(), &stream)
    }

    #[test]
    fn the_decisions_fire_through_episodes_of_a_component_and_a_family() {
        let mut stream = fixture_stream(&fixture());
        let last = stream.last().unwrap().available_time_ms;
        stream.push(metric("Redis01", CPU_UTIL, last + 7 * MINUTE, 1.0));
        let all = crate::robust_z::tests::feed(&mut fixture_method(), &stream);
        let mut fired: Vec<(i64, &str, &str, &str)> = Vec::new();
        for detection in &all {
            let evidence = &detection.evidence;
            fired.push((
                detection.detected_at_ms - T,
                detection.component.as_deref().unwrap(),
                evidence["family"].as_str().unwrap(),
                evidence["rule"].as_str().unwrap(),
            ));
            assert_eq!(evidence["episode_key"], "component_family");
        }
        // A point decides at its own clock, a trace minute at the first clock at or past its
        // end (here a point at that end, or a log line 100 ms after it); the decisions of
        // Redis01's memory and Tomcat01's cpu at 8 are in the episodes they extend. Tomcat01's
        // memory and cpu are two families. A memory decision is held until the clock passes its
        // instant, released by the next row, a log line 100 ms later, or the last row of the
        // stream, 7 minutes after MG02's rise at 63; MG02's decisions at 3 and 33 are silenced
        // by its restart at 3.
        let expected = [
            (MINUTE + 100, "MG02", "memory", "memory_rise"),
            (2 * MINUTE + 100, "Redis01", "memory", "memory_rise"),
            (2 * MINUTE + 100, "Tomcat01", "memory", "memory_rise"),
            (3 * MINUTE, "IG01", "cpu", "user_cpu_high"),
            (3 * MINUTE, "MG01", "cpu", "jvm_cpu_high"),
            (3 * MINUTE + 100, "IG01", "memory", "nonheap_rise"),
            (4 * MINUTE, "MG01", "network", "inbound_gap_high"),
            (5 * MINUTE + 100, "MG01", "memory", "memory_rise"),
            (7 * MINUTE, "Tomcat01", "cpu", "cpu_high"),
            (12 * MINUTE, "MG02", "cpu", "jvm_cpu_high"),
            (13 * MINUTE + 100, "Tomcat04", "network", "tier_share_low"),
            (70 * MINUTE, "MG02", "memory", "memory_rise"),
        ];
        assert_eq!(fired, expected);
    }

    #[test]
    fn two_runs_of_the_same_stream_give_the_same_detections() {
        let row = |fired: Fired| json!([fired.detected_at_ms, fired.component, fired.evidence]);
        let written = |fired: Vec<Fired>| {
            Json::from(fired.into_iter().map(row).collect::<Vec<_>>()).to_string()
        };
        let first = written(fired_on_fixture());
        assert!(first.len() > 2, "{first}");
        assert_eq!(first, written(fired_on_fixture()));
    }

    #[test]
    fn the_spans_left_unpaired_by_the_inbound_gap_are_counted_without_the_edge_gap() {
        let mut method = fixture_method();
        assert_eq!(method.unpaired_spans(), Some(0));
        let stream = fixture_stream(&fixture());
        crate::robust_z::tests::feed(&mut method, &stream);
        let late = metric("Tomcat01", CPU_UTIL, T + 40 * MINUTE, 1.0);
        method.observe(T + 40 * MINUTE, &late);
        assert!(
            method.unpaired_spans().unwrap() > 0,
            "the MG02 server spans expire"
        );
        assert_eq!(RobustZ::new(&method_base()).unpaired_spans(), None);
    }
}
