//! The static threshold on the business KPIs (`docs/anomaly-detector.md`, 5.1): a service
//! breaches a minute when its success rate `sr` is under a fixed limit or its mean response
//! time `mrt` over one; the method decides that an incident is under way when one service has
//! breached a number of consecutive minutes. No history and no fitted state, on purpose.
//!
//! What a row means, and what it does not:
//! - A `metric_app` row describes one minute of one service and is published at its
//!   available time, the end of that minute (`.claude/decisions/storage-layout.md`,
//!   2026-11-27). Its minute is read from the envelope's `event_time`, never from the row's
//!   source `timestamp`, whose unit is the file's.
//! - **A missing minute is not a zero, and it breaks a run.** No row means no traffic for that
//!   service: it says nothing of `sr` or `mrt`, so it neither breaches nor clears, and the
//!   breaching minutes around it are not consecutive. Joining them would turn two breaching
//!   minutes hours apart into a run. A minute is known missing when the service's next row
//!   names a later minute: the test acts on rows only, never on the clock passing a minute
//!   with no row, so it never has to tell a missing row from a late one (the open point of
//!   `.claude/decisions/architecture.md`, 2026-11-27). The stream publishes every row at its
//!   available time, in order, so none is late; a row older than its service's last one is
//!   treated as a break too.
//! - The rows of the other signals only move the replay clock.
//!
//! The decisions go through the grouping layer (`grouping.rs`), one episode for the whole
//! system: on 2021-03-04 a failure seen on the business KPIs is seen on several services in
//! the same minutes (every service at once in the two largest), so a detection per service
//! would write one row per service for one failure.

use std::collections::{BTreeMap, VecDeque};
use std::num::NonZeroU32;

use serde::{Deserialize, Serialize};
use serde_json::{Value as Json, json};

use crate::consumer::rfc3339;
use crate::detector::Fired;
use crate::grouping::Episodes;
use crate::message::{MetricApp, Payload, ReplayMessage, Row};

const MS_PER_MINUTE: i64 = 60_000;
/// The largest `sr`: a percentage.
const SR_MAX: f64 = 100.0;

/// The limits of one minute. A limit left out of the experiment switches its KPI off.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Limits {
    /// Percent: a minute breaches when `sr` is strictly under it.
    pub sr_min: Option<f64>,
    /// Milliseconds: a minute breaches when `mrt` is strictly over it.
    pub mrt_max_ms: Option<f64>,
}

/// The parameters of `static_threshold` in the experiment's `[detector]` section.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(try_from = "RawParams")]
pub struct StaticThresholdParams {
    pub limits: Limits,
    /// Consecutive breaching minutes of one service before the method decides.
    pub consecutive_minutes: NonZeroU32,
    /// Replay minutes without a decision before the next decision is a new detection.
    pub quiet_minutes: NonZeroU32,
}

/// The section as written; `TryFrom` checks the values.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawParams {
    #[serde(default)]
    sr_min: Option<f64>,
    #[serde(default)]
    mrt_max_ms: Option<f64>,
    consecutive_minutes: NonZeroU32,
    quiet_minutes: NonZeroU32,
}

/// A value the parameters cannot hold, named with the form expected.
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum ParamsError {
    #[error("neither sr_min nor mrt_max_ms is set: expected at least one KPI limit")]
    NoLimit,
    #[error("sr_min = {0}: expected a success rate in percent, above 0 and at most 100")]
    SrMin(f64),
    #[error("mrt_max_ms = {0}: expected a finite response time in milliseconds, above 0")]
    MrtMax(f64),
}

impl TryFrom<RawParams> for StaticThresholdParams {
    type Error = ParamsError;

    fn try_from(raw: RawParams) -> Result<Self, ParamsError> {
        if raw.sr_min.is_none() && raw.mrt_max_ms.is_none() {
            return Err(ParamsError::NoLimit);
        }
        // Written so that NaN fails too.
        if let Some(sr) = raw.sr_min.filter(|sr| !(*sr > 0.0 && *sr <= SR_MAX)) {
            return Err(ParamsError::SrMin(sr));
        }
        if let Some(mrt) = raw
            .mrt_max_ms
            .filter(|mrt| !(*mrt > 0.0 && mrt.is_finite()))
        {
            return Err(ParamsError::MrtMax(mrt));
        }
        Ok(Self {
            limits: Limits {
                sr_min: raw.sr_min,
                mrt_max_ms: raw.mrt_max_ms,
            },
            consecutive_minutes: raw.consecutive_minutes,
            quiet_minutes: raw.quiet_minutes,
        })
    }
}

impl Limits {
    /// The KPIs of `row` past their limit, `sr` first.
    fn breached(&self, row: &MetricApp) -> Vec<&'static str> {
        let sr = self.sr_min.is_some_and(|limit| row.sr < limit);
        let mrt = self.mrt_max_ms.is_some_and(|limit| row.mrt > limit);
        [("sr", sr), ("mrt", mrt)]
            .into_iter()
            .filter_map(|(kpi, past)| past.then_some(kpi))
            .collect()
    }
}

/// One breaching minute of a service.
#[derive(Clone, Debug, PartialEq)]
struct Minute {
    /// Minutes since the epoch, from the event time: consecutive minutes differ by one.
    index: i64,
    sr: f64,
    mrt: f64,
    cnt: i64,
    breached: Vec<&'static str>,
}

impl Minute {
    fn evidence(&self) -> Json {
        json!({
            "minute": rfc3339(self.index.saturating_mul(MS_PER_MINUTE)),
            "sr": self.sr,
            "mrt": self.mrt,
            "cnt": self.cnt,
            "breached": self.breached,
        })
    }
}

/// The threshold test: per service, its run of consecutive breaching minutes.
#[derive(Clone, Debug, PartialEq)]
pub struct ThresholdTest {
    limits: Limits,
    consecutive: usize,
    /// The latest consecutive breaching minutes of each service whose latest minute breached,
    /// at most `consecutive` of them. Ordered by service: the evidence is the same every run.
    runs: BTreeMap<String, VecDeque<Minute>>,
}

impl ThresholdTest {
    pub fn new(limits: Limits, consecutive_minutes: NonZeroU32) -> Self {
        Self {
            limits,
            // A u32 fits a usize on every target this service builds for.
            consecutive: usize::try_from(consecutive_minutes.get()).unwrap_or(usize::MAX),
            runs: BTreeMap::new(),
        }
    }

    /// One message: the evidence of a decision when its row completes `consecutive` breaching
    /// minutes of its service, None otherwise. A run that goes on deciding at each further
    /// breaching minute is what keeps an episode open.
    pub fn observe(&mut self, message: &ReplayMessage) -> Option<Json> {
        let Payload::Row(Row::MetricApp(row)) = &message.payload else {
            return None;
        };
        let breached = self.limits.breached(row);
        if breached.is_empty() {
            self.runs.remove(&row.tc);
            return None;
        }
        let minute = Minute {
            index: message.event_time_ms.div_euclid(MS_PER_MINUTE),
            sr: row.sr,
            mrt: row.mrt,
            cnt: row.cnt,
            breached,
        };
        let run = self.runs.entry(row.tc.clone()).or_default();
        if run
            .back()
            .is_some_and(|last| last.index + 1 != minute.index)
        {
            run.clear();
        }
        let index = minute.index;
        run.push_back(minute);
        if run.len() > self.consecutive {
            run.pop_front();
        }
        (run.len() == self.consecutive).then(|| self.evidence(&row.tc, index))
    }

    /// The service that decided, its breaching minutes and the limits; and the other services
    /// breaching now: those whose latest row, of this minute or the one before (the rows of
    /// this minute of the services after it are not read yet), breached.
    fn evidence(&self, service: &str, index: i64) -> Json {
        let minutes: Vec<Json> = self
            .runs
            .get(service)
            .into_iter()
            .flatten()
            .map(Minute::evidence)
            .collect();
        let also_breaching: Vec<&str> = self
            .runs
            .iter()
            .filter(|(other, run)| {
                *other != service && run.back().is_some_and(|last| last.index + 1 >= index)
            })
            .map(|(other, _)| other.as_str())
            .collect();
        json!({
            "service": service,
            "minutes": minutes,
            "consecutive_minutes": self.consecutive,
            "limits": self.limits,
            "also_breaching": also_breaching,
        })
    }
}

/// The method of the experiment: the threshold test, then the grouping layer.
#[derive(Clone, Debug, PartialEq)]
pub struct StaticThreshold {
    test: ThresholdTest,
    episodes: Episodes,
}

impl StaticThreshold {
    pub fn new(params: StaticThresholdParams) -> Self {
        let quiet_ms = i64::from(params.quiet_minutes.get()) * MS_PER_MINUTE;
        Self {
            test: ThresholdTest::new(params.limits, params.consecutive_minutes),
            episodes: Episodes::new(quiet_ms),
        }
    }

    /// A detection at `clock_ms`, the replay clock after `message`, when the message completes
    /// a decision that opens a new episode.
    pub fn observe(&mut self, clock_ms: i64, message: &ReplayMessage) -> Option<Fired> {
        let evidence = self.test.observe(message)?;
        self.episodes.decide(clock_ms).then_some(Fired {
            detected_at_ms: clock_ms,
            component: None,
            evidence,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::TraceSpan;

    const MINUTE: i64 = 60_000;
    /// 2021-03-04T02:00:00Z, the start of a minute.
    const T: i64 = 1_614_823_200_000;
    const OK_SR: f64 = 100.0;
    const OK_MRT: f64 = 120.0;

    fn envelope(event_ms: i64, available_ms: i64, payload: Payload) -> ReplayMessage {
        ReplayMessage {
            experiment_id: "8704edb991a5ef24".into(),
            replay_run_id: "run-a".into(),
            event_time_ms: event_ms,
            available_time_ms: available_ms,
            payload,
        }
    }

    /// The row of `service` for the minute `minute` after T, as the stream carries it: the
    /// source timestamp in seconds, available at the end of its minute.
    fn app(service: &str, minute: i64, sr: f64, mrt: f64) -> ReplayMessage {
        let event = T + minute * MINUTE;
        let row = MetricApp {
            timestamp: event / 1000,
            rr: sr,
            sr,
            cnt: 40,
            mrt,
            tc: service.into(),
        };
        envelope(event, event + MINUTE, Payload::Row(Row::MetricApp(row)))
    }

    fn limits(sr_min: Option<f64>, mrt_max_ms: Option<f64>) -> Limits {
        Limits { sr_min, mrt_max_ms }
    }

    fn test_of(limits: Limits, consecutive: u32) -> ThresholdTest {
        ThresholdTest::new(limits, NonZeroU32::new(consecutive).unwrap())
    }

    /// The available times of the messages at which `test` decides.
    fn decided_at(test: &mut ThresholdTest, messages: &[ReplayMessage]) -> Vec<i64> {
        messages
            .iter()
            .filter(|message| test.observe(message).is_some())
            .map(|message| message.available_time_ms)
            .collect()
    }

    fn sr_test(consecutive: u32) -> ThresholdTest {
        test_of(limits(Some(95.0), None), consecutive)
    }

    #[test]
    fn sr_under_its_limit_for_n_consecutive_minutes_decides_at_the_nth_row() {
        let rows = [
            app("ServiceTest3", 0, OK_SR, OK_MRT),
            app("ServiceTest3", 1, 91.1, OK_MRT),
            app("ServiceTest3", 2, 88.0, OK_MRT),
            app("ServiceTest3", 3, 50.0, OK_MRT),
        ];
        assert_eq!(decided_at(&mut sr_test(3), &rows), [T + 4 * MINUTE]);
    }

    #[test]
    fn a_sustained_breach_decides_again_at_each_further_minute() {
        let rows = [
            app("ServiceTest3", 0, 50.0, OK_MRT),
            app("ServiceTest3", 1, 50.0, OK_MRT),
            app("ServiceTest3", 2, 50.0, OK_MRT),
        ];
        assert_eq!(
            decided_at(&mut sr_test(2), &rows),
            [T + 2 * MINUTE, T + 3 * MINUTE]
        );
    }

    #[test]
    fn mrt_over_its_limit_decides_and_a_minute_may_breach_on_either_kpi() {
        let both = limits(Some(95.0), Some(5_000.0));
        let rows = [
            app("ServiceTest1", 0, OK_SR, 5_000.5),
            app("ServiceTest1", 1, 60.0, OK_MRT),
        ];
        assert_eq!(decided_at(&mut test_of(both, 2), &rows), [T + 2 * MINUTE]);
        let mrt_only = [
            app("ServiceTest1", 0, OK_SR, 9_000.0),
            app("ServiceTest1", 1, OK_SR, 9_000.0),
        ];
        let mut test = test_of(limits(None, Some(5_000.0)), 2);
        assert_eq!(decided_at(&mut test, &mrt_only), [T + 2 * MINUTE]);
    }

    #[test]
    fn a_kpi_left_without_a_limit_never_breaches() {
        let rows = [
            app("ServiceTest1", 0, 0.0, OK_MRT),
            app("ServiceTest1", 1, 0.0, OK_MRT),
        ];
        let mut mrt_only = test_of(limits(None, Some(5_000.0)), 1);
        assert!(decided_at(&mut mrt_only, &rows).is_empty());
        let slow = [app("ServiceTest1", 0, OK_SR, 60_000.0)];
        assert!(decided_at(&mut sr_test(1), &slow).is_empty());
    }

    #[test]
    fn a_value_at_its_limit_does_not_breach() {
        let both = limits(Some(95.0), Some(5_000.0));
        let rows = [app("ServiceTest1", 0, 95.0, 5_000.0)];
        assert!(decided_at(&mut test_of(both, 1), &rows).is_empty());
    }

    #[test]
    fn a_minute_within_the_limits_ends_the_run() {
        let rows = [
            app("ServiceTest3", 0, 50.0, OK_MRT),
            app("ServiceTest3", 1, OK_SR, OK_MRT),
            app("ServiceTest3", 2, 50.0, OK_MRT),
            app("ServiceTest3", 3, 50.0, OK_MRT),
        ];
        assert_eq!(decided_at(&mut sr_test(2), &rows), [T + 4 * MINUTE]);
    }

    #[test]
    fn a_missing_minute_breaks_the_run_it_is_not_a_breach_nor_a_zero() {
        // Minute 1 has no row: no traffic. Minutes 0 and 2 are not consecutive.
        let rows = [
            app("ServiceTest3", 0, 50.0, OK_MRT),
            app("ServiceTest3", 2, 50.0, OK_MRT),
            app("ServiceTest3", 3, 50.0, OK_MRT),
        ];
        assert_eq!(decided_at(&mut sr_test(2), &rows), [T + 4 * MINUTE]);
    }

    #[test]
    fn a_row_older_than_or_as_old_as_its_service_s_last_breaks_the_run() {
        for older in [4, 5] {
            let rows = [
                app("ServiceTest3", 5, 50.0, OK_MRT),
                app("ServiceTest3", older, 50.0, OK_MRT),
            ];
            assert!(decided_at(&mut sr_test(2), &rows).is_empty(), "{older}");
        }
    }

    #[test]
    fn a_service_back_within_its_limits_is_not_breaching_now() {
        let mut test = sr_test(2);
        let rows = [
            app("ServiceTest2", 3, 50.0, OK_MRT),
            app("ServiceTest2", 4, OK_SR, OK_MRT),
            app("ServiceTest5", 3, 50.0, OK_MRT),
        ];
        rows.iter()
            .for_each(|row| assert_eq!(test.observe(row), None));
        let evidence = test.observe(&app("ServiceTest5", 4, 50.0, OK_MRT)).unwrap();
        assert_eq!(evidence["also_breaching"], json!([]));
    }

    #[test]
    fn each_service_has_its_own_run() {
        // Two services breach on alternate minutes: neither has two consecutive minutes.
        let rows = [
            app("ServiceTest1", 0, 50.0, OK_MRT),
            app("ServiceTest2", 0, OK_SR, OK_MRT),
            app("ServiceTest1", 1, OK_SR, OK_MRT),
            app("ServiceTest2", 1, 50.0, OK_MRT),
            app("ServiceTest1", 2, 50.0, OK_MRT),
            app("ServiceTest2", 2, OK_SR, OK_MRT),
        ];
        assert!(decided_at(&mut sr_test(2), &rows).is_empty());
    }

    #[test]
    fn the_minute_is_the_envelope_s_event_time_not_the_source_timestamp() {
        // A source timestamp in another unit, or wrong: the envelope is what counts.
        let rows = [
            with_source_timestamp(app("ServiceTest3", 0, 50.0, OK_MRT), 7),
            with_source_timestamp(app("ServiceTest3", 1, 50.0, OK_MRT), 7),
        ];
        assert_eq!(decided_at(&mut sr_test(2), &rows), [T + 2 * MINUTE]);
    }

    fn with_source_timestamp(mut message: ReplayMessage, timestamp: i64) -> ReplayMessage {
        let Payload::Row(Row::MetricApp(row)) = &mut message.payload else {
            panic!("expected a business KPI row, got {message:?}");
        };
        row.timestamp = timestamp;
        message
    }

    #[test]
    fn rows_of_other_signals_change_nothing() {
        let span = TraceSpan {
            timestamp: T,
            cmdb_id: "IG01".into(),
            parent_id: "f2c1b0e7a9d84c3b".into(),
            span_id: "1a2b3c4d5e6f7081".into(),
            trace_id: "9e8d7c6b5a493827".into(),
            duration: 250,
        };
        let span = envelope(T + MINUTE, T + MINUTE, Payload::Row(Row::TraceSpan(span)));
        let rows = [
            app("ServiceTest3", 0, 50.0, OK_MRT),
            span,
            app("ServiceTest3", 1, 50.0, OK_MRT),
        ];
        assert_eq!(decided_at(&mut sr_test(2), &rows), [T + 2 * MINUTE]);
    }

    #[test]
    fn evidence_names_the_service_its_minutes_the_limits_and_the_others_breaching() {
        let mut test = test_of(limits(Some(95.0), Some(5_000.0)), 2);
        let rows = [
            app("ServiceTest9", 0, 50.0, OK_MRT), // breaching long ago: not "now"
            app("ServiceTest2", 4, 70.0, OK_MRT), // the minute before: breaching now
            app("ServiceTest1", 4, 88.5, 7_000.0),
            app("ServiceTest4", 5, OK_SR, OK_MRT),
        ];
        rows.iter()
            .for_each(|row| assert_eq!(test.observe(row), None));
        let evidence = test
            .observe(&app("ServiceTest1", 5, OK_SR, 9_000.0))
            .unwrap();
        assert_eq!(
            evidence,
            json!({
                "service": "ServiceTest1",
                "minutes": [
                    {"minute": "2021-03-04T02:04:00.000Z", "sr": 88.5, "mrt": 7000.0, "cnt": 40,
                     "breached": ["sr", "mrt"]},
                    {"minute": "2021-03-04T02:05:00.000Z", "sr": 100.0, "mrt": 9000.0, "cnt": 40,
                     "breached": ["mrt"]},
                ],
                "consecutive_minutes": 2,
                "limits": {"sr_min": 95.0, "mrt_max_ms": 5000.0},
                "also_breaching": ["ServiceTest2"],
            })
        );
    }

    #[test]
    fn evidence_of_a_kpi_switched_off_shows_its_limit_as_null() {
        let mut test = sr_test(1);
        let evidence = test.observe(&app("ServiceTest1", 0, 10.0, OK_MRT)).unwrap();
        assert_eq!(
            evidence["limits"],
            json!({"sr_min": 95.0, "mrt_max_ms": null})
        );
        assert_eq!(evidence["minutes"].as_array().unwrap().len(), 1);
    }

    fn method(consecutive: u32, quiet: u32) -> StaticThreshold {
        StaticThreshold::new(StaticThresholdParams {
            limits: limits(Some(95.0), None),
            consecutive_minutes: NonZeroU32::new(consecutive).unwrap(),
            quiet_minutes: NonZeroU32::new(quiet).unwrap(),
        })
    }

    /// The clocks at which `method` fires, the clock being each message's available time.
    fn fired_at(method: &mut StaticThreshold, messages: &[ReplayMessage]) -> Vec<i64> {
        messages
            .iter()
            .filter_map(|message| method.observe(message.available_time_ms, message))
            .map(|fired| fired.detected_at_ms)
            .collect()
    }

    #[test]
    fn one_failure_on_several_services_is_one_detection() {
        // Every service breaches the same minutes, as on 2021-03-04 at 10:10 (UTC+8).
        let rows: Vec<ReplayMessage> = (0..4)
            .flat_map(|minute| {
                ["ServiceTest1", "ServiceTest2", "ServiceTest3"]
                    .map(|service| app(service, minute, 0.0, 60_000.0))
            })
            .collect();
        assert_eq!(fired_at(&mut method(2, 15), &rows), [T + 2 * MINUTE]);
    }

    #[test]
    fn a_decision_after_the_quiet_period_is_a_new_detection() {
        let rows = [
            app("ServiceTest1", 0, 50.0, OK_MRT),
            app("ServiceTest1", 1, 50.0, OK_MRT),
            app("ServiceTest2", 10, 50.0, OK_MRT),
            app("ServiceTest2", 11, 50.0, OK_MRT),
            app("ServiceTest1", 30, 50.0, OK_MRT),
            app("ServiceTest1", 31, 50.0, OK_MRT),
        ];
        assert_eq!(
            fired_at(&mut method(2, 15), &rows),
            [T + 2 * MINUTE, T + 32 * MINUTE]
        );
    }

    #[test]
    fn detection_is_stamped_with_the_replay_clock_given() {
        let mut method = method(1, 15);
        let row = app("ServiceTest1", 0, 50.0, OK_MRT);
        let fired = method.observe(T + 5 * MINUTE + 250, &row).unwrap();
        assert_eq!(fired.detected_at_ms, T + 5 * MINUTE + 250);
        assert_eq!(fired.evidence["service"], "ServiceTest1");
    }

    fn params_of(section: &str) -> Result<StaticThresholdParams, String> {
        serde_json::from_str(section).map_err(|error| error.to_string())
    }

    #[test]
    fn params_are_read_with_either_limit_left_out() {
        let read = params_of(r#"{"sr_min":95,"consecutive_minutes":2,"quiet_minutes":15}"#);
        let read = read.unwrap();
        assert_eq!(read.limits, limits(Some(95.0), None));
        assert_eq!(
            (read.consecutive_minutes.get(), read.quiet_minutes.get()),
            (2, 15)
        );
        let read = params_of(r#"{"mrt_max_ms":5000.5,"consecutive_minutes":1,"quiet_minutes":1}"#);
        assert_eq!(read.unwrap().limits, limits(None, Some(5_000.5)));
    }

    #[test]
    fn params_without_any_limit_are_refused() {
        let refused = params_of(r#"{"consecutive_minutes":2,"quiet_minutes":15}"#).unwrap_err();
        assert!(
            refused.contains("expected at least one KPI limit"),
            "{refused}"
        );
    }

    #[test]
    fn sr_min_outside_a_percentage_is_refused_naming_it() {
        for sr in ["0", "-5", "100.5"] {
            let section =
                format!(r#"{{"sr_min":{sr},"consecutive_minutes":2,"quiet_minutes":15}}"#);
            let refused = params_of(&section).unwrap_err();
            assert!(refused.starts_with("sr_min = "), "{sr}: {refused}");
            assert!(refused.contains("at most 100"), "{sr}: {refused}");
        }
        assert!(params_of(r#"{"sr_min":100,"consecutive_minutes":2,"quiet_minutes":1}"#).is_ok());
    }

    #[test]
    fn mrt_max_ms_not_above_zero_is_refused_naming_it() {
        for mrt in ["0", "-1"] {
            let section =
                format!(r#"{{"mrt_max_ms":{mrt},"consecutive_minutes":2,"quiet_minutes":15}}"#);
            let refused = params_of(&section).unwrap_err();
            assert!(refused.starts_with("mrt_max_ms = "), "{mrt}: {refused}");
        }
    }

    #[test]
    fn non_finite_limits_are_refused() {
        let raw = |sr_min: Option<f64>, mrt_max_ms: Option<f64>| {
            let section = json!({"sr_min": sr_min, "mrt_max_ms": mrt_max_ms,
                                 "consecutive_minutes": 1, "quiet_minutes": 1});
            let mut raw: RawParams = serde_json::from_value(section).unwrap();
            // JSON holds no NaN nor infinity; TOML does.
            (raw.sr_min, raw.mrt_max_ms) = (sr_min, mrt_max_ms);
            raw
        };
        let refused = StaticThresholdParams::try_from(raw(Some(f64::NAN), None));
        assert!(matches!(refused, Err(ParamsError::SrMin(sr)) if sr.is_nan()));
        let refused = StaticThresholdParams::try_from(raw(None, Some(f64::INFINITY)));
        assert_eq!(refused, Err(ParamsError::MrtMax(f64::INFINITY)));
        let refused = StaticThresholdParams::try_from(raw(None, Some(f64::NAN)));
        assert!(matches!(refused, Err(ParamsError::MrtMax(mrt)) if mrt.is_nan()));
    }

    #[test]
    fn zero_minutes_are_refused() {
        for (consecutive, quiet) in [(0, 15), (2, 0)] {
            let section = format!(
                r#"{{"sr_min":95,"consecutive_minutes":{consecutive},"quiet_minutes":{quiet}}}"#
            );
            let refused = params_of(&section).unwrap_err();
            assert!(refused.contains("expected a nonzero u32"), "{refused}");
        }
    }
}
