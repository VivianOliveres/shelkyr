//! The restart silence of the rule table (`.claude/decisions/architecture.md`, 2026-12-17, "The
//! detector gets one last pass (`rule-levels-v4`)..."; the reference is `restarts` and
//! `decisions` in `pipelines/src/ml/rule_features.py`): a JVM that restarts fills its memory
//! again, which the memory rules would read as a fault.
//!
//! - A restart: a `metric_container` point whose `kpi_name` ends with `RESTART_SERIES`, of any
//!   component, of a finite value lower than the previous point kept of its series (`cmdb_id`,
//!   `kpi_name`). Of several points at one available time in a series, the first is kept; a
//!   point before the last kept is not read. The restart is at the point's available time.
//! - A decision of a rule the table marks `silent_after_restart`, of a reading at t, is dropped
//!   when the last restart r of its component at or before t has `t - r` under the silence;
//!   one exactly the silence after r decides. Only the decision is dropped: its reading has
//!   counted in its series all the same (`rule_readings.rs`).
//! - A restart and a decision at one time: the restart counts first, whatever their order in
//!   the stream, which breaks ties by component and KPI name. So such a decision, taken at the
//!   clock c of its reading, is held until the clock passes c: every point of time c has then
//!   been read. It is then dropped or released, at the first row of a later clock, of any
//!   signal, before that row is read; its detection is at that clock, a delay of the time to
//!   the next row of the stream. The end marker releases nothing (the replay contract): a
//!   decision still held at the end of a run is dropped, as the trace minute still open then
//!   is never judged.
//!
//! Nothing here reads the wall clock; the maps are ordered.

use std::collections::BTreeMap;

use serde_json::json;

use crate::consumer::rfc3339;
use crate::message::MetricContainer;
use crate::robust_z::MS_PER_MINUTE;
use crate::rule_readings::Judged;

/// The KPI name suffix of a JVM's uptime: a point lower than the previous one is a restart.
pub(crate) const RESTART_SERIES: &str = "JVM_Uptime";

/// The restarts of a run and the decisions held until their instant is complete.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RestartSilence {
    minutes: u32,
    silence_ms: i64,
    /// The last point kept of each uptime series, (component, KPI name): (time, value).
    last_points: BTreeMap<(String, String), (i64, f64)>,
    /// The time of the last restart of each component.
    last_restart: BTreeMap<String, i64>,
    /// The decisions held, with the clock they were taken at, in the order taken.
    held: Vec<(i64, Judged)>,
}

impl RestartSilence {
    pub(crate) fn new(minutes: u32) -> Self {
        Self {
            minutes,
            silence_ms: i64::from(minutes) * MS_PER_MINUTE,
            last_points: BTreeMap::new(),
            last_restart: BTreeMap::new(),
            held: Vec::new(),
        }
    }

    /// The container point `row`, available at `available_ms`: true when it is a restart of
    /// its component, which is then recorded.
    pub(crate) fn read(&mut self, row: &MetricContainer, available_ms: i64) -> bool {
        if !row.value.is_finite() || !row.kpi_name.ends_with(RESTART_SERIES) {
            return false;
        }
        let key = (row.cmdb_id.clone(), row.kpi_name.clone());
        let previous = self.last_points.get(&key).copied();
        if previous.is_some_and(|(last_ms, _)| last_ms >= available_ms) {
            return false;
        }
        self.last_points.insert(key, (available_ms, row.value));
        let restarted = previous.is_some_and(|(_, last)| row.value < last);
        if restarted {
            self.last_restart.insert(row.cmdb_id.clone(), available_ms);
        }
        restarted
    }

    /// `judged`, a decision taken at `clock_ms`, held until the clock passes it.
    pub(crate) fn hold(&mut self, clock_ms: i64, judged: Judged) {
        self.held.push((clock_ms, judged));
    }

    /// The decisions held that `clock_ms` has passed, in the order taken, those of a component
    /// restarted less than the silence before their reading dropped. A decision released is
    /// at `clock_ms`; its evidence says so and names the silence and the last restart.
    pub(crate) fn release(&mut self, clock_ms: i64) -> Vec<Judged> {
        let (passed, kept) = std::mem::take(&mut self.held)
            .into_iter()
            .partition(|(taken_ms, _)| *taken_ms < clock_ms);
        self.held = kept;
        passed
            .into_iter()
            .filter_map(|(_, judged)| self.released(judged, clock_ms))
            .collect()
    }

    /// `judged` at `clock_ms`, None when its component restarted less than the silence before
    /// its reading.
    fn released(&self, mut judged: Judged, clock_ms: i64) -> Option<Judged> {
        let at_ms = judged.reading.at_ms;
        let restart = self
            .last_restart
            .get(&judged.reading.component)
            .copied()
            .filter(|restart| *restart <= at_ms);
        if restart.is_some_and(|restart| at_ms.saturating_sub(restart) < self.silence_ms) {
            return None;
        }
        let decision = judged.decision.as_mut()?;
        if let Some(fields) = decision.evidence.as_object_mut() {
            fields.insert("decided_at".into(), json!(rfc3339(clock_ms)));
            fields.insert("restart_silence_minutes".into(), json!(self.minutes));
            fields.insert("last_restart".into(), json!(restart.map(rfc3339)));
        }
        Some(judged)
    }

    /// The decisions held.
    #[cfg(test)]
    pub(crate) fn held(&self) -> usize {
        self.held.len()
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{Value as Json, json};

    use super::*;
    use crate::message::{Payload, ReplayMessage, Row};
    use crate::robust_z::Decision;
    use crate::robust_z::tests::{MINUTE, T, metric};
    use crate::rule_levels::RuleName;
    use crate::rule_readings::{Basis, Reading};

    const UPTIME: &str = "JVM-Runtime_7779_JVM_JVM_Uptime";

    fn point(message: &ReplayMessage) -> &MetricContainer {
        match &message.payload {
            Payload::Row(Row::MetricContainer(row)) => row,
            other => panic!("not a container point: {other:?}"),
        }
    }

    /// The times of the restarts among `messages`, read in order.
    fn restarts(silence: &mut RestartSilence, messages: &[ReplayMessage]) -> Vec<i64> {
        let restarted = messages
            .iter()
            .filter(|message| silence.read(point(message), message.available_time_ms));
        restarted.map(|message| message.available_time_ms).collect()
    }

    fn uptime(component: &str, kpi_name: &str, points: &[(i64, f64)]) -> Vec<ReplayMessage> {
        let messages = points.iter();
        messages
            .map(|(at, value)| metric(component, kpi_name, *at, *value))
            .collect()
    }

    #[test]
    fn a_restart_is_an_uptime_point_lower_than_the_previous_of_its_series() {
        let mut silence = RestartSilence::new(60);
        let mut messages = uptime(
            "MG02",
            UPTIME,
            &[(T, 1000.0), (T + MINUTE, 1060.0), (T + 2 * MINUTE, 30.0)],
        );
        messages.extend(uptime("MG02", UPTIME, &[(T + 3 * MINUTE, 30.0)]));
        messages.extend(uptime("MG02", UPTIME, &[(T + 4 * MINUTE, 29.0)]));
        assert_eq!(
            restarts(&mut silence, &messages),
            [T + 2 * MINUTE, T + 4 * MINUTE],
            "an equal value is no restart"
        );
        assert_eq!(silence.last_restart["MG02"], T + 4 * MINUTE);
    }

    #[test]
    fn the_first_point_of_an_instant_is_kept_and_another_series_or_kpi_is_its_own() {
        let mut silence = RestartSilence::new(60);
        let mut messages = uptime("IG01", UPTIME, &[(T, 500.0), (T + MINUTE, 600.0)]);
        // The second point of an instant, lower, is not read; nor one before the last kept.
        messages.extend(uptime("IG01", UPTIME, &[(T + MINUTE, 5.0), (T, 1.0)]));
        // Another series of the component starts its own history; a KPI of another name and a
        // non-finite value are not read.
        messages.extend(uptime(
            "IG01",
            "JVM-Runtime_7778_JVM_JVM_Uptime",
            &[(T + 2 * MINUTE, 7.0)],
        ));
        messages.extend(uptime(
            "IG01",
            "JVM-Runtime_7779_JVM_JVM_Uptime_x",
            &[(T + 3 * MINUTE, 1.0)],
        ));
        messages.extend(uptime("IG01", UPTIME, &[(T + 4 * MINUTE, f64::NAN)]));
        messages.extend(uptime("IG01", UPTIME, &[(T + 5 * MINUTE, 599.0)]));
        assert_eq!(restarts(&mut silence, &messages), [T + 5 * MINUTE]);
    }

    fn judged(component: &str, at_ms: i64) -> Judged {
        let reading = Reading {
            rule: RuleName::MemoryRise,
            component: component.into(),
            series: "OSLinux-OSLinux_MEMORY_MEMORY_NoCacheMemPerc".into(),
            at_ms,
            value: 13.0,
            statistic: Some(3.0),
            basis: Basis::Point { lowest: None },
        };
        let decision = Decision {
            component: component.into(),
            family: "memory".into(),
            evidence: json!({"rule": "memory_rise", "decided_at": rfc3339(at_ms)}),
        };
        Judged {
            reading,
            decision: Some(decision),
        }
    }

    /// The reading times of what `silence` releases at `clock_ms`.
    fn released_at(silence: &mut RestartSilence, clock_ms: i64) -> Vec<i64> {
        let released = silence.release(clock_ms).into_iter();
        released.map(|judged| judged.reading.at_ms).collect()
    }

    /// A silence of 60 minutes, MG02 restarted at T + 3 minutes.
    fn restarted() -> RestartSilence {
        let mut silence = RestartSilence::new(60);
        let messages = uptime("MG02", UPTIME, &[(T, 1000.0), (T + 3 * MINUTE, 30.0)]);
        assert_eq!(restarts(&mut silence, &messages), [T + 3 * MINUTE]);
        silence
    }

    #[test]
    fn a_decision_is_held_until_the_clock_passes_its_instant() {
        let mut silence = restarted();
        silence.hold(T + MINUTE, judged("MG02", T + MINUTE));
        assert_eq!(released_at(&mut silence, T + MINUTE), Vec::<i64>::new());
        assert_eq!(silence.held(), 1);
        assert_eq!(released_at(&mut silence, T + MINUTE + 1), [T + MINUTE]);
        assert_eq!(silence.held(), 0);
    }

    #[test]
    fn a_decision_is_dropped_from_its_component_s_restart_until_the_silence_has_passed() {
        let mut silence = restarted();
        let times = [3, 33, 62, 63, 64].map(|minute| T + minute * MINUTE);
        for at in times {
            silence.hold(at, judged("MG02", at));
        }
        silence.hold(T + 4 * MINUTE, judged("MG01", T + 4 * MINUTE));
        let released = released_at(&mut silence, T + 65 * MINUTE);
        assert_eq!(
            released,
            [T + 63 * MINUTE, T + 64 * MINUTE, T + 4 * MINUTE],
            "the restart's own time is silenced, 60 minutes after it is not"
        );
    }

    #[test]
    fn a_restart_after_a_decision_does_not_silence_it() {
        let mut silence = restarted();
        silence.hold(T + 2 * MINUTE, judged("MG02", T + 2 * MINUTE));
        assert_eq!(released_at(&mut silence, T + 4 * MINUTE), [T + 2 * MINUTE]);
    }

    #[test]
    fn a_released_decision_is_at_the_clock_that_released_it_and_names_the_restart() {
        let mut silence = restarted();
        let at = T + 63 * MINUTE;
        silence.hold(at, judged("MG02", at));
        silence.hold(at, judged("MG01", at));
        let evidence: Vec<Json> = silence
            .release(at + 250)
            .into_iter()
            .map(|judged| judged.decision.unwrap().evidence)
            .collect();
        let expected = |restart: Json| {
            json!({"rule": "memory_rise", "decided_at": "2021-03-04T03:03:00.250Z",
                   "restart_silence_minutes": 60, "last_restart": restart})
        };
        assert_eq!(
            evidence,
            [
                expected(json!("2021-03-04T02:03:00.000Z")),
                expected(Json::Null)
            ]
        );
    }
}
