//! The detection algorithms and their selection from the experiment's configuration.
//!
//! The start-of-replay message carries the experiment as canonical JSON
//! (`pipelines/src/replayer/experiment.py`); its `detector` section names the algorithm and
//! holds its parameters, flat:
//!
//! ```toml
//! [detector]
//! algorithm = "fixed_rate"
//! period_s = 900
//! anchor = "epoch"
//! ```
//!
//! ```toml
//! [detector]
//! algorithm = "static_threshold"
//! sr_min = 95.0
//! mrt_max_ms = 5000.0
//! consecutive_minutes = 2
//! quiet_minutes = 15
//! ```
//!
//! ```toml
//! [detector]
//! algorithm = "robust_z"
//! z_min = 10.0
//! agreeing_series = 2
//! agreement_minutes = 3
//! window_minutes = 60
//! min_history_minutes = 30
//! min_points = 10
//! quiet_minutes = 15
//! episode_key = "component_family"
//!
//! [detector.families]
//! cpu = ["CPU_CPU_CPUUserTime", "_JVM_CPULoad"]
//!
//! [detector.rise]
//! family = "disk_space"
//! suffix = "_FSCapacity"
//! rise_min = 5.0
//! within_minutes = 5
//!
//! [detector.min_deviation]
//! families = ["cpu"]
//! spreads = 1.0
//! normal_state = "series-spread-train-v2"
//!
//! [detector.edge_gap]
//! family = "network"
//! limit_ms = 500.0
//! min_calls = 10
//! min_edges = 2
//! pairing_minutes = 10
//!
//! [detector.tier_share]
//! family = "network"
//! z_min = 10.0
//! window_minutes = 30
//! min_points = 10
//! min_tier_spans = 20
//!
//! [detector.tier_share.tiers]
//! Tomcat = ["Tomcat01", "Tomcat02", "Tomcat03", "Tomcat04"]
//! MG = ["MG01", "MG02"]
//!
//! [detector.log_count_drop]
//! family = "network"
//! log_name = "apache_access_log"
//! components = ["apache01", "apache02"]
//! ratio = 0.3
//! min_reference = 100.0
//! window_minutes = 30
//! min_points = 10
//!
//! [detector.log_count_drop.gate]
//! log_name = "localhost_access_log"
//! components = ["Tomcat01", "Tomcat02", "Tomcat03", "Tomcat04"]
//! ratio = 0.5
//!
//! [detector.rule_levels]
//! normal_state = "rule-levels-train-v4"
//! rules = ["cpu_high", "inbound_gap_high", "tier_share_low", "memory_rise"]
//! hold_readings = 3
//! rise_within_minutes = 5
//! min_calls = 10
//! pairing_minutes = 10
//! min_tier_spans = 20
//! restart_silence_minutes = 60
//!
//! [detector.rule_levels.tiers]
//! MG = ["MG01", "MG02"]
//! Tomcat = ["Tomcat01", "Tomcat02", "Tomcat03", "Tomcat04"]
//!
//! [detector.rule_levels.floors]
//! memory_rise = 2.0
//!
//! [detector.rule_levels.static_levels]
//! tier_share_low = 0.05
//!
//! [detector.log_share_drop]
//! family = "network"
//! log_name = "apache_access_log"
//! components = ["apache01", "apache02"]
//! min_lines = 20
//! level = 0.2
//! hold_readings = 3
//! prior_minutes = 30
//! prior_level = 0.25
//! min_prior_readings = 10
//! ```
//!
//! An unknown algorithm, a missing or invalid parameter and an unknown key are errors of the
//! run, never a default: a typo must not become another experiment silently. The one
//! exception is `robust_z`'s `episode_key`, which means `component` when left out, so that the
//! files replayed before it existed keep their behaviour (`robust_z.rs`); `[detector.rise]`,
//! `[detector.min_deviation]`, `[detector.edge_gap]`, `[detector.tier_share]` and
//! `[detector.log_count_drop]` are optional tables, not defaults, and so is the latter's
//! `[detector.log_count_drop.gate]`, `[detector.log_share_drop]` (`log_share_drop.rs`), and
//! `[detector.rule_levels]` (`rule_levels.rs`) with its `[detector.rule_levels.floors]` and
//! `[detector.rule_levels.static_levels]` and its key `restart_silence_minutes`, beside
//! which `families` may be an empty table: the experiment then has no z family. `rise` may also
//! be an array of such tables, `[[detector.rise]]`, one rule each (`rise.rs`).
//!
//! Pure logic: the replay clock is passed in, nothing here reads the wall clock or does I/O.
//! The normal state a detector needs is read by the consumer and handed to it
//! (`Detector::normal_state_needed`, `Detector::rule_levels_needed`).

use std::num::NonZeroU32;

use serde::{Deserialize, Serialize};
use serde_json::{Value as Json, json};

use crate::consumer::rfc3339;
use crate::message::ReplayMessage;
use crate::min_deviation::{NormalStateRequest, SeriesSpreads};
use crate::robust_z::{RobustZ, RobustZParams};
use crate::rule_levels::{LevelTable, RuleLevelsRequest};
use crate::static_threshold::{StaticThreshold, StaticThresholdParams};

/// The section of the experiment that configures this service.
pub const SECTION: &str = "detector";
const MS_PER_S: i64 = 1000;

/// The `detector` section, one variant per algorithm. The variant's name is the value of
/// `algorithm` and the stage name of its detections.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(tag = "algorithm", rename_all = "snake_case", deny_unknown_fields)]
pub enum DetectorConfig {
    /// Follows the replay and detects nothing (delivery C of
    /// `.claude/decisions/architecture.md`, 2026-11-27).
    Skeleton {},
    /// The fixed-rate detector (`docs/scoring.md`): fires on a schedule, whatever the
    /// data.
    FixedRate(FixedRateParams),
    /// A static threshold on the business KPIs (`static_threshold.rs`).
    StaticThreshold(StaticThresholdParams),
    /// A robust z-score on the resource KPIs of each component (`robust_z.rs`). Boxed: its
    /// parameters are far larger than the other algorithms'.
    RobustZ(Box<RobustZParams>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FixedRateParams {
    /// Seconds between two ticks; zero, a negative or a fractional value is refused.
    pub period_s: NonZeroU32,
    pub anchor: Anchor,
}

/// Where the ticks of the fixed rate are counted from. Its name, in the experiment and in
/// the evidence, is serde's: one definition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Anchor {
    /// The multiples of the period on the UTC epoch: the same instants whatever the replay.
    Epoch,
    /// The window's start plus a whole number of periods.
    Start,
}

/// The experiment does not configure a detector this service knows. The message is the
/// parser's: it names the offending key or value, and the experiment holds no secret.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum ConfigError {
    #[error("the experiment configuration is not a JSON object: {0}")]
    NotJson(String),
    #[error("the [{SECTION}] section of the experiment is invalid: {0}")]
    Invalid(String),
}

/// The `detector` section of an experiment's canonical JSON; None when it has none: this
/// service is then not under test (`pipelines/src/replayer/wait.py`, `sections_under_test`).
pub fn parse_config(experiment_config: &str) -> Result<Option<DetectorConfig>, ConfigError> {
    let parsed: Json = serde_json::from_str(experiment_config)
        .map_err(|error| ConfigError::NotJson(error.to_string()))?;
    let Json::Object(mut sections) = parsed else {
        return Err(ConfigError::NotJson(format!(
            "found {}",
            json_kind(&parsed)
        )));
    };
    sections
        .remove(SECTION)
        .map(|section| {
            DetectorConfig::deserialize(section)
                .map_err(|error| ConfigError::Invalid(error.to_string()))
        })
        .transpose()
}

fn json_kind(value: &Json) -> &'static str {
    match value {
        Json::Null => "null",
        Json::Bool(_) => "a boolean",
        Json::Number(_) => "a number",
        Json::String(_) => "a string",
        Json::Array(_) => "an array",
        Json::Object(_) => "an object",
    }
}

/// What an algorithm decided on one message: a detection.
#[derive(Clone, Debug, PartialEq)]
pub struct Fired {
    /// The replay clock when it fired, epoch ms UTC: the latest available time read, which is
    /// the message's in a replay.
    pub detected_at_ms: i64,
    /// The component it names (a `cmdb_id`); None for a system-level detection.
    pub component: Option<String>,
    pub evidence: Json,
}

/// The algorithm of the current run, with its state.
#[derive(Clone, Debug, PartialEq)]
pub enum Detector {
    /// The skeleton, or no `detector` section: nothing is ever detected.
    Silent,
    FixedRate(FixedRate),
    StaticThreshold(StaticThreshold),
    RobustZ(RobustZ),
}

impl Detector {
    /// The detector of a run whose start message is at `window_start_ms`.
    pub fn new(config: Option<&DetectorConfig>, window_start_ms: i64) -> Self {
        match config {
            None | Some(DetectorConfig::Skeleton {}) => Detector::Silent,
            Some(DetectorConfig::FixedRate(params)) => {
                Detector::FixedRate(FixedRate::new(*params, window_start_ms))
            }
            Some(DetectorConfig::StaticThreshold(params)) => {
                Detector::StaticThreshold(StaticThreshold::new(*params))
            }
            Some(DetectorConfig::RobustZ(params)) => Detector::RobustZ(RobustZ::new(params)),
        }
    }

    /// The stage name of its detections: the algorithm's name in the experiment.
    pub fn stage(&self) -> &'static str {
        match self {
            Detector::Silent => "skeleton",
            Detector::FixedRate(_) => "fixed_rate",
            Detector::StaticThreshold(_) => "static_threshold",
            Detector::RobustZ(_) => "robust_z",
        }
    }

    /// The normal state it must be handed before the first row of the run, until it is: the
    /// version a `robust_z` minimum deviation names. None for every other algorithm.
    pub fn normal_state_needed(&self) -> Option<NormalStateRequest> {
        match self {
            Detector::RobustZ(method) => method.normal_state_needed(),
            _ => None,
        }
    }

    /// The spreads of the version `normal_state_needed` named, read by the consumer.
    pub fn load_normal_state(&mut self, spreads: SeriesSpreads) {
        if let Detector::RobustZ(method) = self {
            method.load_normal_state(spreads);
        }
    }

    /// The levels it must be handed before the first row of the run, until it is: the version
    /// a `robust_z` rule table names. None for every other algorithm.
    pub fn rule_levels_needed(&self) -> Option<RuleLevelsRequest> {
        match self {
            Detector::RobustZ(method) => method.rule_levels_needed(),
            _ => None,
        }
    }

    /// The levels of the version `rule_levels_needed` named, read by the consumer.
    pub fn load_rule_levels(&mut self, levels: LevelTable) {
        if let Detector::RobustZ(method) = self {
            method.load_rule_levels(levels);
        }
    }

    /// The spans the detector dropped without their pair in this run: `robust_z`'s edge gap
    /// rule, or the inbound gap of its rule table; None for every other detector.
    pub fn unpaired_spans(&self) -> Option<u64> {
        match self {
            Detector::RobustZ(method) => method.unpaired_spans(),
            _ => None,
        }
    }

    /// Called once per telemetry row of the run, `message`, with the replay clock after it;
    /// never on the start message nor on the end marker. Its detections, in the order they
    /// are written: several when the clock it brings closes a minute that names several
    /// components (`robust_z`'s network rules), none most of the time.
    pub fn observe(&mut self, clock_ms: i64, message: &ReplayMessage) -> Vec<Fired> {
        match self {
            Detector::Silent => Vec::new(),
            Detector::FixedRate(fixed_rate) => fixed_rate.observe(clock_ms).into_iter().collect(),
            Detector::StaticThreshold(method) => {
                method.observe(clock_ms, message).into_iter().collect()
            }
            Detector::RobustZ(method) => method.observe(clock_ms, message),
        }
    }
}

/// Fires once when the clock first reaches or passes a tick. Ticks are `origin + k * period`;
/// only those strictly after the window's start count, since the start message sets the
/// clock and never fires. Several ticks passed between two messages give one detection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FixedRate {
    params: FixedRateParams,
    origin_ms: i64,
    period_ms: i64,
    /// The first tick not yet answered.
    next_tick_ms: i64,
}

impl FixedRate {
    pub fn new(params: FixedRateParams, window_start_ms: i64) -> Self {
        let origin_ms = match params.anchor {
            Anchor::Epoch => 0,
            Anchor::Start => window_start_ms,
        };
        // A u32 of seconds in milliseconds always fits an i64.
        let period_ms = i64::from(params.period_s.get()) * MS_PER_S;
        let next_tick_ms = first_tick_after(origin_ms, period_ms, window_start_ms);
        Self {
            params,
            origin_ms,
            period_ms,
            next_tick_ms,
        }
    }

    fn observe(&mut self, clock_ms: i64) -> Option<Fired> {
        if clock_ms < self.next_tick_ms {
            return None;
        }
        let following = first_tick_after(self.origin_ms, self.period_ms, clock_ms);
        // The latest tick the clock has passed: the one this detection answers.
        let tick_ms = following.saturating_sub(self.period_ms);
        self.next_tick_ms = following;
        Some(Fired {
            detected_at_ms: clock_ms,
            component: None,
            evidence: json!({
                "tick": rfc3339(tick_ms),
                "period_s": self.params.period_s.get(),
                "anchor": self.params.anchor,
            }),
        })
    }
}

/// The first `origin + k * period` strictly after `instant`, for any integer k. Saturates at
/// the end of i64 instead of wrapping: such a tick is never reached.
fn first_tick_after(origin_ms: i64, period_ms: i64, instant_ms: i64) -> i64 {
    let elapsed = instant_ms.saturating_sub(origin_ms);
    let periods = elapsed.div_euclid(period_ms).saturating_add(1);
    origin_ms.saturating_add(periods.saturating_mul(period_ms))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 2021-03-04T02:00:00Z, a multiple of 15 minutes and of an hour.
    const QUARTER: i64 = 1_614_823_200_000;
    const MINUTE: i64 = 60_000;

    fn params(period_s: u32, anchor: Anchor) -> FixedRateParams {
        FixedRateParams {
            period_s: NonZeroU32::new(period_s).unwrap(),
            anchor,
        }
    }

    fn fixed_rate(period_s: u32, anchor: Anchor, window_start_ms: i64) -> Detector {
        Detector::new(
            Some(&DetectorConfig::FixedRate(params(period_s, anchor))),
            window_start_ms,
        )
    }

    /// The clocks among `clocks` at which `detector` fires, in order.
    fn fired_at(detector: &mut Detector, clocks: &[i64]) -> Vec<i64> {
        clocks
            .iter()
            .flat_map(|clock| detector.observe(*clock, &any_row()))
            .map(|fired| fired.detected_at_ms)
            .collect()
    }

    /// A telemetry row: the fixed rate reads none of it.
    fn any_row() -> ReplayMessage {
        let row = crate::message::MetricContainer {
            timestamp: QUARTER / 1000,
            cmdb_id: "Tomcat01".into(),
            kpi_name: "OSLinux-CPU_CPU_CPUCpuUtil".into(),
            value: 37.5,
        };
        ReplayMessage {
            experiment_id: "8704edb991a5ef24".into(),
            replay_run_id: "run-a".into(),
            event_time_ms: QUARTER,
            available_time_ms: QUARTER,
            payload: crate::message::Payload::Row(crate::message::Row::MetricContainer(row)),
        }
    }

    /// The one detection of `detector` at `clock`.
    fn one(detector: &mut Detector, clock: i64) -> Fired {
        let mut fired = detector.observe(clock, &any_row());
        assert_eq!(fired.len(), 1, "{fired:?}");
        fired.remove(0)
    }

    fn config_of(section: &str) -> Result<Option<DetectorConfig>, ConfigError> {
        parse_config(&format!(r#"{{"name":"x","detector":{section}}}"#))
    }

    #[test]
    fn skeleton_is_selected_by_name() {
        assert_eq!(
            config_of(r#"{"algorithm":"skeleton"}"#),
            Ok(Some(DetectorConfig::Skeleton {}))
        );
    }

    #[test]
    fn fixed_rate_is_selected_with_its_parameters() {
        let config = config_of(r#"{"algorithm":"fixed_rate","period_s":900,"anchor":"epoch"}"#);
        assert_eq!(
            config,
            Ok(Some(DetectorConfig::FixedRate(params(900, Anchor::Epoch))))
        );
        let config = config_of(r#"{"algorithm":"fixed_rate","period_s":1800,"anchor":"start"}"#);
        assert_eq!(
            config,
            Ok(Some(DetectorConfig::FixedRate(params(1800, Anchor::Start))))
        );
    }

    #[test]
    fn static_threshold_is_selected_with_its_parameters_and_named_as_its_stage() {
        let config = config_of(
            r#"{"algorithm":"static_threshold","sr_min":95,"mrt_max_ms":5000,
                "consecutive_minutes":2,"quiet_minutes":15}"#,
        );
        let Ok(Some(DetectorConfig::StaticThreshold(params))) = config else {
            panic!("expected static_threshold, got {config:?}");
        };
        assert_eq!(params.limits.sr_min, Some(95.0));
        assert_eq!(params.limits.mrt_max_ms, Some(5000.0));
        assert_eq!(params.consecutive_minutes.get(), 2);
        assert_eq!(params.quiet_minutes.get(), 15);
        let detector = Detector::new(Some(&DetectorConfig::StaticThreshold(params)), QUARTER);
        assert_eq!(detector.stage(), "static_threshold");
    }

    #[test]
    fn unknown_key_of_static_threshold_is_refused_naming_it() {
        let message = invalid(
            r#"{"algorithm":"static_threshold","sr_min":95,"consecutive_minutes":2,
                "quiet_minutes":15,"quiet_minute":3}"#,
        );
        assert!(
            message.contains("unknown field `quiet_minute`"),
            "{message}"
        );
    }

    #[test]
    fn invalid_static_threshold_parameter_is_refused_naming_it() {
        let message = invalid(
            r#"{"algorithm":"static_threshold","mrt_max_ms":-1,"consecutive_minutes":2,
                "quiet_minutes":15}"#,
        );
        assert!(message.starts_with("mrt_max_ms = -1"), "{message}");
        let message = invalid(r#"{"algorithm":"static_threshold","sr_min":95,"quiet_minutes":15}"#);
        assert!(
            message.contains("missing field `consecutive_minutes`"),
            "{message}"
        );
    }

    #[test]
    fn experiment_without_a_detector_section_has_no_detector() {
        assert_eq!(parse_config(r#"{"name":"publish-only"}"#), Ok(None));
    }

    fn invalid(section: &str) -> String {
        match config_of(section) {
            Err(ConfigError::Invalid(message)) => message,
            other => panic!("{section}: expected Invalid, got {other:?}"),
        }
    }

    #[test]
    fn unknown_algorithm_is_refused_naming_it() {
        let message = invalid(r#"{"algorithm":"fixed_rte","period_s":900,"anchor":"epoch"}"#);
        assert!(message.contains("unknown variant `fixed_rte`"), "{message}");
    }

    #[test]
    fn missing_algorithm_is_refused() {
        let message = invalid(r#"{"period_s":900,"anchor":"epoch"}"#);
        assert!(message.contains("missing field `algorithm`"), "{message}");
    }

    #[test]
    fn unknown_key_of_fixed_rate_is_refused_naming_it() {
        let message =
            invalid(r#"{"algorithm":"fixed_rate","period_s":900,"anchor":"epoch","perod_s":60}"#);
        assert!(message.contains("unknown field `perod_s`"), "{message}");
    }

    #[test]
    fn unknown_key_of_the_skeleton_is_refused_naming_it() {
        let message = invalid(r#"{"algorithm":"skeleton","period_s":900}"#);
        assert!(message.contains("unknown field `period_s`"), "{message}");
    }

    #[test]
    fn missing_parameter_is_refused_naming_it() {
        let message = invalid(r#"{"algorithm":"fixed_rate","period_s":900}"#);
        assert!(message.contains("missing field `anchor`"), "{message}");
    }

    #[test]
    fn period_that_is_not_a_positive_integer_is_refused() {
        for period in ["0", "-900", "900.0", "\"900\"", "4294967296"] {
            let section =
                format!(r#"{{"algorithm":"fixed_rate","period_s":{period},"anchor":"epoch"}}"#);
            let message = invalid(&section);
            // serde names the value and the form, not the key: `period_s` is the only number.
            assert!(
                message.ends_with("expected a nonzero u32"),
                "{period}: {message}"
            );
            assert!(message.contains(period), "{period}: {message}");
        }
    }

    #[test]
    fn unknown_anchor_is_refused_naming_it() {
        let message = invalid(r#"{"algorithm":"fixed_rate","period_s":900,"anchor":"Epoch"}"#);
        assert!(message.contains("unknown variant `Epoch`"), "{message}");
    }

    #[test]
    fn section_that_is_not_a_table_is_refused() {
        let message = invalid(r#""fixed_rate""#);
        assert!(message.contains("expected"), "{message}");
    }

    #[test]
    fn configuration_that_is_not_a_json_object_is_refused() {
        assert!(matches!(parse_config("{"), Err(ConfigError::NotJson(_))));
        assert_eq!(
            parse_config("[]"),
            Err(ConfigError::NotJson("found an array".into()))
        );
    }

    #[test]
    fn silent_detector_never_fires() {
        let mut detector = Detector::new(Some(&DetectorConfig::Skeleton {}), QUARTER);
        assert!(fired_at(&mut detector, &[QUARTER, QUARTER + 3_600_000]).is_empty());
        let mut detector = Detector::new(None, QUARTER);
        assert!(fired_at(&mut detector, &[QUARTER + 3_600_000]).is_empty());
        assert_eq!(detector.stage(), "skeleton");
    }

    #[test]
    fn epoch_ticks_are_multiples_of_the_period_whatever_the_window_start() {
        let start = QUARTER - 7 * MINUTE;
        let mut detector = fixed_rate(900, Anchor::Epoch, start);
        let clocks = [
            start + MINUTE,
            QUARTER - 1,
            QUARTER + 1,
            QUARTER + 2,
            QUARTER + 15 * MINUTE + 5,
        ];
        assert_eq!(
            fired_at(&mut detector, &clocks),
            [QUARTER + 1, QUARTER + 15 * MINUTE + 5]
        );
    }

    #[test]
    fn start_ticks_count_from_the_window_start() {
        let start = QUARTER - 7 * MINUTE;
        let mut detector = fixed_rate(1800, Anchor::Start, start);
        let clocks = [
            QUARTER,
            start + 30 * MINUTE - 1,
            start + 30 * MINUTE,
            start + 59 * MINUTE,
            start + 60 * MINUTE,
        ];
        assert_eq!(
            fired_at(&mut detector, &clocks),
            [start + 30 * MINUTE, start + 60 * MINUTE]
        );
    }

    #[test]
    fn tick_exactly_on_a_message_time_fires_at_that_message() {
        let mut detector = fixed_rate(900, Anchor::Epoch, QUARTER - MINUTE);
        assert_eq!(fired_at(&mut detector, &[QUARTER]), [QUARTER]);
    }

    #[test]
    fn tick_at_the_window_start_is_not_answered() {
        // The start message is at the tick and must not fire; the first row there neither.
        let mut detector = fixed_rate(900, Anchor::Epoch, QUARTER);
        let clocks = [QUARTER, QUARTER + 15 * MINUTE - 1, QUARTER + 15 * MINUTE];
        assert_eq!(fired_at(&mut detector, &clocks), [QUARTER + 15 * MINUTE]);
        let mut detector = fixed_rate(900, Anchor::Start, QUARTER);
        assert_eq!(fired_at(&mut detector, &clocks), [QUARTER + 15 * MINUTE]);
    }

    #[test]
    fn several_ticks_passed_between_two_messages_fire_once_for_the_latest() {
        let mut detector = fixed_rate(900, Anchor::Epoch, QUARTER - MINUTE);
        let late = QUARTER + 47 * MINUTE;
        let fired = one(&mut detector, late);
        assert_eq!(fired.detected_at_ms, late);
        assert_eq!(fired.evidence["tick"], "2021-03-04T02:45:00.000Z");
        // The next tick is the first one after the late message, not one of those skipped.
        assert_eq!(detector.observe(QUARTER + 59 * MINUTE, &any_row()), []);
        let next = one(&mut detector, QUARTER + 60 * MINUTE);
        assert_eq!(next.evidence["tick"], "2021-03-04T03:00:00.000Z");
    }

    #[test]
    fn evidence_names_the_tick_the_period_and_the_anchor() {
        let mut detector = fixed_rate(3600, Anchor::Epoch, QUARTER - MINUTE);
        let fired = one(&mut detector, QUARTER + 250);
        assert_eq!(
            fired.evidence,
            json!({"tick": "2021-03-04T02:00:00.000Z", "period_s": 3600, "anchor": "epoch"})
        );
        let mut detector = fixed_rate(1800, Anchor::Start, QUARTER);
        let fired = one(&mut detector, QUARTER + 30 * MINUTE);
        assert_eq!(fired.evidence["anchor"], "start");
        assert_eq!(detector.stage(), "fixed_rate");
    }

    #[test]
    fn a_clock_that_does_not_move_fires_once() {
        let mut detector = fixed_rate(900, Anchor::Epoch, QUARTER - MINUTE);
        assert_eq!(
            fired_at(&mut detector, &[QUARTER, QUARTER, QUARTER]),
            [QUARTER]
        );
    }

    #[test]
    fn ticks_before_the_epoch_are_multiples_of_the_period_too() {
        let mut detector = fixed_rate(60, Anchor::Epoch, -90_000);
        assert_eq!(
            fired_at(&mut detector, &[-60_001, -60_000, 0]),
            [-60_000, 0]
        );
    }

    #[test]
    fn first_tick_after_is_strictly_after() {
        assert_eq!(first_tick_after(0, 900, 0), 900);
        assert_eq!(first_tick_after(0, 900, 899), 900);
        assert_eq!(first_tick_after(0, 900, 900), 1800);
        assert_eq!(first_tick_after(100, 900, 50), 100);
        assert_eq!(first_tick_after(0, 900, -1), 0);
    }

    #[test]
    fn first_tick_after_saturates_instead_of_wrapping() {
        assert_eq!(first_tick_after(0, 1000, i64::MAX - 10), i64::MAX);
        assert_eq!(first_tick_after(QUARTER, 1000, i64::MAX - 10), i64::MAX);
    }
}
