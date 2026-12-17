//! The robust z-score on the resource KPIs of the components (step 2 of
//! `docs/anomaly-detector.md`; the design is `.claude/decisions/architecture.md`, 2026-12-11):
//! a point of a series deviates when it is far from the recent past of that series, and a
//! component is decided faulty when several series of one family deviate together.
//!
//! What it reads, and how:
//! - `metric_container` rows, and `trace_span` and `log_service` rows for the network rules
//!   below; every other row only moves the replay clock. A series is (`cmdb_id`, `kpi_name`). It belongs to the
//!   family one of whose entries its `kpi_name` ends with; a name that ends with no entry is
//!   ignored and keeps no state. A name cannot end with entries of two families: the
//!   parameters refuse an entry that ends with an entry of another family, since both are
//!   then suffixes of one name.
//! - A point's time is the envelope's event time, never the row's source `timestamp`, whose
//!   unit is the file's. A point whose event time is not after its series' last point is
//!   ignored, neither scored nor stored: the stream is in available-time order, which for a
//!   container metric is its event time, so it does not happen in a replay. A non-finite
//!   value is not a point either.
//! - The reference of a point at event time t is the earlier points of its series in
//!   `[t - window, t)`: never the point itself, which joins the history after its test,
//!   deviating or not. Older points are dropped. The centre is the reference median, the
//!   scale `MAD_TO_SIGMA` x its median absolute deviation or, when that is 0,
//!   `MEAN_AD_TO_SIGMA` x its mean absolute deviation from the median; when that is 0 too,
//!   the reference is constant and the point is not scored. A median of an even count is
//!   the mean of the two middle values. All of it is the offline test of
//!   `pipelines/src/scoring/visibility.py` (`_reference_stats`), on a trailing window.
//! - A point is scored once its series was first seen in this run `min_history_minutes`
//!   before it, or longer, and its reference holds `min_points` points or more. It deviates
//!   when `|value - median| / scale >= z_min`.
//! - The decision time is the replay clock passed in. When a point deviates at clock c, c is
//!   its series' latest deviation, and the component is decided faulty when at least
//!   `agreeing_series` distinct series of that family on that component have a latest
//!   deviation at or after `c - agreement_minutes`: the bound is included.
//!
//! - With a `[detector.rise]` table, or an array of them, the KPI names ending with a rise
//!   rule's suffix are read by that rule instead (`rise.rs`, `.claude/decisions/architecture.md`,
//!   2026-12-15 and 2026-12-16): one reading rising far enough above the lowest of the minutes
//!   before it decides its component faulty, under the rule's own family. The parameters refuse
//!   a suffix that overlaps an entry of `families` or another rule's suffix, and two rules of
//!   one family, so a KPI name is read by one rule only; a row goes to the first rule of the
//!   array that reads it.
//! - With a `[detector.min_deviation]` table, a point of a series of a family it lists
//!   deviates only when its z reaches `z_min` AND its distance to the median reaches a floor
//!   of `spreads` times the series' spread in a normal state fitted offline
//!   (`min_deviation.rs`, `.claude/decisions/architecture.md`, 2026-12-15). A series of such
//!   a family with no spread never deviates; the agreement counts only the series that pass
//!   both tests. The evidence of a decision of such a family names the version, and each of
//!   its series carries its `spread` and its `min_deviation`; the evidence of every other
//!   decision is as without the table.
//!
//! - With a `[detector.edge_gap]` or a `[detector.tier_share]` table, the `trace_span` rows
//!   are read too, by two network rules (`.claude/decisions/architecture.md`, 2026-12-16):
//!   the gap of the calls between two components (`edge_gap.rs`) and the share of the server
//!   spans of a tier that each of its components serves (`tier_share.rs`).
//! - With a `[detector.log_count_drop]` table, the `log_service` rows are read too, by a third
//!   network rule (`log_count_drop.rs`, `.claude/decisions/architecture.md`, 2026-12-16): the
//!   number of lines of one log that each listed component writes in a minute, against the
//!   median of its trailing window. With its `[detector.log_count_drop.gate]`, it reads the
//!   `trace_span` rows too: a minute whose log lines fall well under its server spans decides
//!   nothing, the log collection looking stopped.
//! - With a `[detector.log_share_drop]` table, the same lines are read by a fourth network
//!   rule (`log_share_drop.rs`, `.claude/decisions/architecture.md`, 2026-12-17): the share
//!   of the lines of a pair of twins that each writes in a minute, falling from what it was.
//! - Each network rule judges a UTC minute when the replay clock reaches its end, so every
//!   row, of any signal, first closes the minutes behind the clock: their decisions come
//!   before the decision of the row itself, edge gap, then tier share, then log count drop,
//!   then log share drop. When the two log rules decide on one component at one clock, the
//!   log count drop's decision comes first, and opens the episode under the key `component`.
//!   Their families are neither one of `families` nor a rise rule's; the network rules may
//!   share one. Without the tables, a span or a log line changes nothing.
//! - With a restart silence in the rule table, the decisions it held until the clock passed
//!   their instant (`restart_silence.rs`) come before all of these, at the clock of the first
//!   row past it.
//!
//! The decisions of every rule go through the grouping layer (`grouping.rs`), one `Episodes`
//! per key of `episode_key` (`.claude/decisions/architecture.md`, 2026-12-15): per component,
//! a resource fault being local to its component, or per component and family, so that a
//! fault of another kind on a component already in an episode opens its own detection. Two
//! components open their own detections, and a fault sustained in one family of one
//! component writes one row. The row names the component; its evidence names the family,
//! the rule and the key. One row can close minutes that decide several components: each
//! decision that opens an episode is a detection, in the order decided.
//!
//! A run starts with empty state. The one thing fitted offline is the minimum deviation's
//! spread of each series, read from Postgres by the consumer at the start of the run and
//! handed to the method before its first row; without the table, nothing is. Nothing reads
//! the wall clock, and every map is ordered: two replays of one window decide and write the
//! same.

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Deserializer};
use serde_json::{Value as Json, json};

use crate::consumer::rfc3339;
use crate::detector::Fired;
use crate::edge_gap::{EdgeGap, EdgeGapParams, RawEdgeGap};
use crate::grouping::Episodes;
use crate::log_count_drop::{LogCountDrop, LogCountDropParams, RawLogCountDrop};
use crate::log_share_drop::{LogShareDrop, LogShareDropParams, RawLogShareDrop};
use crate::message::{LogService, MetricContainer, Payload, ReplayMessage, Row, TraceSpan};
use crate::min_deviation::{
    Floor, MinDeviation, MinDeviationParams, NormalStateRequest, RawMinDeviation, SeriesSpreads,
};
use crate::rise::{RawRises, Rise, RiseParams};
use crate::rule_levels::{LevelTable, RawRuleLevels, RuleLevelsParams, RuleLevelsRequest};
use crate::rule_readings::RuleLevels;
use crate::tier_share::{RawTierShare, TierShare, TierShareParams};

pub(crate) const MS_PER_MINUTE: i64 = 60_000;

/// The start of the UTC minute holding `ms`.
pub(crate) fn minute_of(ms: i64) -> i64 {
    ms.div_euclid(MS_PER_MINUTE) * MS_PER_MINUTE
}

/// The rule of the z decisions, in their evidence.
const RULE: &str = "robust_z";
/// The factors that make the MAD and the mean absolute deviation estimate the standard
/// deviation of normal data: the copies of `visibility.py`'s, held equal by
/// `tests/contract.rs`.
pub const MAD_TO_SIGMA: f64 = 1.4826;
pub const MEAN_AD_TO_SIGMA: f64 = 1.2533;

/// The parameters of `robust_z` in the experiment's `[detector]` section.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(try_from = "RawParams")]
pub struct RobustZParams {
    /// A point deviates when its robust z is at or above it; above 0.
    pub z_min: f64,
    /// Distinct series of one family on one component that must agree; at least 1.
    pub agreeing_series: u32,
    /// How far behind the clock a latest deviation still agrees, bound included; at least 1.
    pub agreement_minutes: u32,
    /// The trailing window of the reference, in event time; at least 1.
    pub window_minutes: u32,
    /// Since the series' first point, before it is scored; at most `window_minutes`.
    pub min_history_minutes: u32,
    /// Points of the reference, before it is scored; at least 2.
    pub min_points: u32,
    /// Replay minutes without a decision on an episode's key before its next is a new
    /// detection.
    pub quiet_minutes: u32,
    /// What one episode is kept for. Left out, it is `component`: the files replayed before
    /// the key existed (the grid of 2026-12-11) have replay runs, are not edited, and must keep
    /// configuring the grouping they were replayed with (`.claude/decisions/architecture.md`,
    /// 2026-12-15). That is the one default of the section, and its only reason: new files
    /// write the key.
    pub episode_key: EpisodeKey,
    /// Family name to the KPI name suffixes of its series.
    pub families: BTreeMap<String, Vec<String>>,
    /// The rise rules, `[detector.rise]` as one table or an array of tables, in its order;
    /// empty when the section has none.
    pub rise: Vec<RiseParams>,
    /// The minimum deviation, `[detector.min_deviation]`; None when the section has no such
    /// table.
    pub min_deviation: Option<MinDeviationParams>,
    /// The edge gap rule, `[detector.edge_gap]`; None when the section has no such table.
    pub edge_gap: Option<EdgeGapParams>,
    /// The tier share rule, `[detector.tier_share]`; None when the section has no such table.
    pub tier_share: Option<TierShareParams>,
    /// The log count drop rule, `[detector.log_count_drop]`; None when the section has no
    /// such table.
    pub log_count_drop: Option<LogCountDropParams>,
    /// The log share drop rule, `[detector.log_share_drop]`; None when the section has no
    /// such table.
    pub log_share_drop: Option<LogShareDropParams>,
    /// The rule table and its levels, `[detector.rule_levels]`; None when the section has no
    /// such table. With it, `families` may be empty.
    pub rule_levels: Option<RuleLevelsParams>,
}

/// What the decisions of the method are grouped by into episodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpisodeKey {
    /// One episode per component, whatever the family deciding.
    Component,
    /// One episode per component and family.
    ComponentFamily,
}

impl EpisodeKey {
    const ALL: [EpisodeKey; 2] = [EpisodeKey::Component, EpisodeKey::ComponentFamily];

    /// Its name in the experiment and in the evidence.
    pub fn name(self) -> &'static str {
        match self {
            EpisodeKey::Component => "component",
            EpisodeKey::ComponentFamily => "component_family",
        }
    }

    /// The names accepted, quoted, for a refusal.
    fn accepted() -> String {
        Self::ALL
            .map(|key| format!("\"{}\"", key.name()))
            .join(" or ")
    }
}

/// The section as written. The numbers are read as JSON values and checked by `TryFrom`, so
/// that every refusal names its key: serde's own message for `0` or `2.5` names none.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawParams {
    z_min: Json,
    agreeing_series: Json,
    agreement_minutes: Json,
    window_minutes: Json,
    min_history_minutes: Json,
    min_points: Json,
    quiet_minutes: Json,
    #[serde(default, deserialize_with = "present")]
    episode_key: Option<Json>,
    families: BTreeMap<String, Vec<String>>,
    #[serde(default, deserialize_with = "present")]
    rise: Option<RawRises>,
    #[serde(default, deserialize_with = "present")]
    min_deviation: Option<RawMinDeviation>,
    #[serde(default, deserialize_with = "present")]
    edge_gap: Option<RawEdgeGap>,
    #[serde(default, deserialize_with = "present")]
    tier_share: Option<RawTierShare>,
    #[serde(default, deserialize_with = "present")]
    log_count_drop: Option<RawLogCountDrop>,
    #[serde(default, deserialize_with = "present")]
    log_share_drop: Option<RawLogShareDrop>,
    #[serde(default, deserialize_with = "present")]
    rule_levels: Option<RawRuleLevels>,
}

/// An optional key that is written: its value, even `null`, which is then refused like any
/// value of the wrong form instead of read as the key left out.
pub(crate) fn present<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(deserializer).map(Some)
}

/// A value the parameters cannot hold, named with the form expected.
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum ParamsError {
    #[error("{key} = {found}: expected a whole number, at least {min}")]
    Count {
        key: &'static str,
        found: String,
        min: u32,
    },
    #[error(
        "min_history_minutes = {history}: expected at most window_minutes ({window}); a longer \
         history delays the first score and changes no reference"
    )]
    HistoryLongerThanWindow { history: u32, window: u32 },
    #[error("families is empty: expected at least one family of KPI name suffixes")]
    NoFamily,
    #[error("a family is named \"\": expected a name")]
    UnnamedFamily,
    #[error("family {0} has no entry: expected at least one KPI name suffix")]
    EmptyFamily(String),
    #[error("family {0} has an empty entry: expected KPI name suffixes, none empty")]
    EmptyEntry(String),
    #[error(
        "entry {entry} of family {family} ends with entry {suffix} of family {other}: a KPI \
         name would belong to both; expected no entry to end with another family's"
    )]
    Overlap {
        family: String,
        entry: String,
        other: String,
        suffix: String,
    },
    #[error("episode_key = {0}: expected {accepted}", accepted = EpisodeKey::accepted())]
    EpisodeKey(String),
    #[error("{key} = {found}: expected a number above 0")]
    Positive { key: &'static str, found: String },
    #[error("{key} = {found}: expected a string, not empty")]
    Name { key: &'static str, found: String },
    #[error(
        "rise is empty: expected at least one table of family, suffix, rise_min and \
         within_minutes"
    )]
    NoRise,
    #[error(
        "rise.suffix = {suffix} and entry {entry} of family {family}: one ends with the other, \
         so a KPI name would be read by both rules; expected neither to end with the other"
    )]
    RiseOverlap {
        suffix: String,
        family: String,
        entry: String,
    },
    #[error(
        "rise.suffix = {suffix} and suffix {other} of the rise rule of family {family}: one \
         ends with the other, so a KPI name would be read by both rules; expected neither to \
         end with the other"
    )]
    RiseRulesOverlap {
        suffix: String,
        other: String,
        family: String,
    },
    #[error(
        "rise.family = {0} is the family of two rise rules: expected each rule its own family, \
         so that a detection's family says which rule decided it"
    )]
    RiseFamilyTwice(String),
    #[error(
        "rise.family = {0} is the name of a family of families: expected another name, so that \
         a detection's family says which rule decided it"
    )]
    RiseFamilyTaken(String),
    #[error("min_deviation.families = {0}: expected a non-empty list of family names")]
    MinDeviationFamilies(String),
    #[error(
        "min_deviation.families names {name}, which is not a family of families: expected one \
         of {known}"
    )]
    MinDeviationUnknownFamily { name: String, known: String },
    #[error("min_deviation.families names {0} twice: expected each family once")]
    MinDeviationDuplicateFamily(String),
    #[error(
        "min_deviation.families names {0}, the family of the rise rule: expected a family of \
         families, whose series the z rule reads"
    )]
    MinDeviationRiseFamily(String),
    #[error("min_deviation.spreads = {0}: expected a number above 0")]
    MinDeviationSpreads(String),
    #[error("min_deviation.normal_state = {0}: expected a normal state version id, not empty")]
    MinDeviationNormalState(String),
    #[error(
        "{key} = {name} is {owner}: expected another name, so that a detection's family says \
         which rule decided it"
    )]
    FamilyTaken {
        key: &'static str,
        name: String,
        owner: &'static str,
    },
    #[error(
        "{key} = {points}: expected at most window_minutes ({window}), since a reference holds \
         one value a minute"
    )]
    PointsAboveWindow {
        key: &'static str,
        points: u32,
        window: u32,
    },
    #[error("{key} = {found}: expected a table of tier names to lists of components")]
    TiersForm { key: &'static str, found: String },
    #[error("{0} is empty: expected at least one tier")]
    NoTier(&'static str),
    #[error("{0} has a tier named \"\": expected a name")]
    UnnamedTier(&'static str),
    #[error("{key}.{tier} = {found}: expected a list of component names, none empty")]
    TierForm {
        key: &'static str,
        tier: String,
        found: String,
    },
    #[error("{key}.{tier} is empty: expected at least two components")]
    EmptyTier { key: &'static str, tier: String },
    #[error(
        "{key}.{tier} holds one component, {component}: its share of the tier would always be \
         1; expected at least two"
    )]
    OneMemberTier {
        key: &'static str,
        tier: String,
        component: String,
    },
    #[error("component {component} is listed twice in tier {tier}: expected it once")]
    ComponentTwice { component: String, tier: String },
    #[error(
        "component {component} is in tiers {first} and {second}: expected each component in one \
         tier"
    )]
    ComponentInTwoTiers {
        component: String,
        first: String,
        second: String,
    },
    #[error("{key} = {found}: expected a number above 0 and under 1")]
    Ratio { key: &'static str, found: String },
    #[error("{key} = {found}: expected a non-empty list of component names, none empty")]
    LogComponentsForm { key: &'static str, found: String },
    #[error("{key} names {component} twice: expected each component once")]
    LogComponentTwice {
        key: &'static str,
        component: String,
    },
    #[error(
        "log_share_drop.components = {0}: expected two components or more, the share of one \
         alone being always 1"
    )]
    LogShareComponents(String),
    #[error("log_share_drop.prior_level = {0}: expected a number above 0 and at most 1")]
    LogSharePriorLevel(String),
    #[error(
        "log_share_drop.level = {found}: expected a number at or above 0 and under prior_level \
         ({prior_level})"
    )]
    LogShareLevel { found: String, prior_level: f64 },
    #[error(
        "log_share_drop.min_prior_readings = {found}: expected at most prior_minutes \
         ({prior_minutes}), since the prior holds one reading a minute"
    )]
    LogSharePriorReadings { found: u32, prior_minutes: u32 },
    #[error(
        "rule_levels.rules = {found}: expected a non-empty list of rule names, each one of {accepted}"
    )]
    RuleLevelsRules { found: String, accepted: String },
    #[error("rule_levels.rules names {found}: expected one of {accepted}")]
    RuleLevelsUnknownRule { found: String, accepted: String },
    #[error("rule_levels.rules names {0} twice: expected each rule once")]
    RuleLevelsRuleTwice(&'static str),
    #[error("rule_levels.floors = {0}: expected a table of rule names to numbers")]
    RuleLevelsFloorsForm(String),
    #[error(
        "rule_levels.floors names {found}: expected a rule of the table firing above its level, \
         one of {accepted}"
    )]
    RuleLevelsFloorRule { found: String, accepted: String },
    #[error(
        "rule_levels.floors names {0}, which rule_levels.rules does not enable: expected a floor \
         of a rule enabled"
    )]
    RuleLevelsFloorNotEnabled(&'static str),
    #[error("rule_levels.floors.{rule} = {found}: expected a number")]
    RuleLevelsFloor { rule: &'static str, found: String },
    #[error("rule_levels.static_levels = {0}: expected a table of rule names to numbers")]
    RuleLevelsStaticLevelsForm(String),
    #[error(
        "rule_levels.static_levels names {found}: expected a rule of the table whose level is not \
         fitted, one of {accepted}"
    )]
    RuleLevelsStaticLevelRule { found: String, accepted: String },
    #[error(
        "rule_levels.static_levels names {0}, which rule_levels.rules does not enable: expected a \
         static level of a rule enabled"
    )]
    RuleLevelsStaticLevelNotEnabled(&'static str),
    #[error("rule_levels.static_levels.{rule} = {found}: expected a finite number at or above 0")]
    RuleLevelsStaticLevel { rule: &'static str, found: String },
    #[error(
        "rule_levels.rules enables {0}, whose level is not fitted: expected its level in \
         rule_levels.static_levels"
    )]
    RuleLevelsNoStaticLevel(&'static str),
    #[error(
        "rule_levels.restart_silence_minutes = {found}, but rule_levels.rules enables no rule \
         silenced after a restart: expected the key beside one of {accepted}"
    )]
    RuleLevelsSilenceUnused { found: u32, accepted: String },
    #[error(
        "rule_levels.tiers.{tier} holds {component}, of a type the tier share does not read: \
         expected components of the types {types}"
    )]
    RuleLevelsTierType {
        tier: String,
        component: String,
        types: String,
    },
    #[error(
        "rule_levels.rules enables {rule}, of family {family}, {owner}: expected a family no z \
         family and no rise rule has, so that a detection's family says which rule decided it"
    )]
    RuleLevelsFamilyTaken {
        rule: &'static str,
        family: &'static str,
        owner: &'static str,
    },
    #[error(
        "rule_levels.rules enables {rule}, whose KPI name suffix {suffix} and {other} end one \
         with the other: a KPI name would be read by both rules; expected neither to end with \
         the other"
    )]
    RuleLevelsOverlap {
        rule: &'static str,
        suffix: String,
        other: String,
    },
}

impl TryFrom<RawParams> for RobustZParams {
    type Error = ParamsError;

    fn try_from(raw: RawParams) -> Result<Self, ParamsError> {
        let params = Self {
            z_min: positive(&raw.z_min, "z_min")?,
            agreeing_series: count(&raw.agreeing_series, "agreeing_series", 1)?,
            agreement_minutes: count(&raw.agreement_minutes, "agreement_minutes", 1)?,
            window_minutes: count(&raw.window_minutes, "window_minutes", 1)?,
            min_history_minutes: count(&raw.min_history_minutes, "min_history_minutes", 0)?,
            min_points: count(&raw.min_points, "min_points", 2)?,
            quiet_minutes: count(&raw.quiet_minutes, "quiet_minutes", 1)?,
            episode_key: episode_key(raw.episode_key.as_ref())?,
            families: raw.families,
            rise: raw
                .rise
                .map(RawRises::rules)
                .transpose()?
                .unwrap_or_default(),
            min_deviation: optional(raw.min_deviation)?,
            edge_gap: optional(raw.edge_gap)?,
            tier_share: optional(raw.tier_share)?,
            log_count_drop: optional(raw.log_count_drop)?,
            log_share_drop: optional(raw.log_share_drop)?,
            rule_levels: optional(raw.rule_levels)?,
        };
        params.check()?;
        Ok(params)
    }
}

/// The parameters of an optional table as written, None when it is absent.
fn optional<R, P: TryFrom<R, Error = ParamsError>>(
    raw: Option<R>,
) -> Result<Option<P>, ParamsError> {
    raw.map(P::try_from).transpose()
}

impl RobustZParams {
    /// What no single value says: the history against the window, the families (none needed
    /// beside a rule table, whose rules then decide), and each optional rule against the
    /// others.
    fn check(&self) -> Result<(), ParamsError> {
        if self.min_history_minutes > self.window_minutes {
            return Err(ParamsError::HistoryLongerThanWindow {
                history: self.min_history_minutes,
                window: self.window_minutes,
            });
        }
        if !(self.families.is_empty() && self.rule_levels.is_some()) {
            check_families(&self.families)?;
        }
        self.check_metric_rules()?;
        let network = [
            self.edge_gap
                .as_ref()
                .map(|rule| ("edge_gap.family", &rule.family)),
            self.tier_share
                .as_ref()
                .map(|rule| ("tier_share.family", &rule.family)),
            self.log_count_drop
                .as_ref()
                .map(|rule| ("log_count_drop.family", &rule.family)),
            self.log_share_drop
                .as_ref()
                .map(|rule| ("log_share_drop.family", &rule.family)),
        ];
        network
            .into_iter()
            .flatten()
            .try_for_each(|(key, family)| self.check_network_family(key, family))
    }

    /// The rules that read metrics beside the z families: the rises, each against those before
    /// it, the minimum deviation and the rule table.
    fn check_metric_rules(&self) -> Result<(), ParamsError> {
        for (index, rise) in self.rise.iter().enumerate() {
            rise.check_against(&self.families, &self.rise[..index])?;
        }
        if let Some(rule) = &self.min_deviation {
            rule.check_against(&self.families, &self.rise)?;
        }
        if let Some(rules) = &self.rule_levels {
            rules.check_against(&self.families, &self.rise)?;
        }
        Ok(())
    }

    /// The family of a network rule is neither a family of `families` nor a rise rule's;
    /// the network rules may share one.
    fn check_network_family(&self, key: &'static str, family: &str) -> Result<(), ParamsError> {
        let owner = if self.families.contains_key(family) {
            "the name of a family of families"
        } else if self.rise.iter().any(|rise| rise.family == family) {
            "the family of the rise rule"
        } else {
            return Ok(());
        };
        Err(ParamsError::FamilyTaken {
            key,
            name: family.to_owned(),
            owner,
        })
    }
}

/// The key as written; `component` when it is left out (`RobustZParams::episode_key`).
fn episode_key(value: Option<&Json>) -> Result<EpisodeKey, ParamsError> {
    let Some(value) = value else {
        return Ok(EpisodeKey::Component);
    };
    EpisodeKey::ALL
        .into_iter()
        .find(|key| value.as_str() == Some(key.name()))
        .ok_or_else(|| ParamsError::EpisodeKey(value.to_string()))
}

/// A number above 0 at `key`. JSON holds no NaN nor infinity (serde_json refuses `1e400`): a
/// number read is finite.
pub(crate) fn positive(value: &Json, key: &'static str) -> Result<f64, ParamsError> {
    value
        .as_f64()
        .filter(|number| *number > 0.0)
        .ok_or_else(|| ParamsError::Positive {
            key,
            found: value.to_string(),
        })
}

/// A string at `key`, not empty.
pub(crate) fn name(value: &Json, key: &'static str) -> Result<String, ParamsError> {
    value
        .as_str()
        .filter(|name| !name.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| ParamsError::Name {
            key,
            found: value.to_string(),
        })
}

pub(crate) fn count(value: &Json, key: &'static str, min: u32) -> Result<u32, ParamsError> {
    value
        .as_u64()
        .and_then(|number| u32::try_from(number).ok())
        .filter(|number| *number >= min)
        .ok_or_else(|| ParamsError::Count {
            key,
            found: value.to_string(),
            min,
        })
}

fn check_families(families: &BTreeMap<String, Vec<String>>) -> Result<(), ParamsError> {
    if families.is_empty() {
        return Err(ParamsError::NoFamily);
    }
    for (family, entries) in families {
        if family.is_empty() {
            return Err(ParamsError::UnnamedFamily);
        }
        if entries.is_empty() {
            return Err(ParamsError::EmptyFamily(family.clone()));
        }
        if entries.iter().any(String::is_empty) {
            return Err(ParamsError::EmptyEntry(family.clone()));
        }
    }
    check_no_overlap(families)
}

/// No entry ends with an entry of another family. Within a family an overlap is harmless.
fn check_no_overlap(families: &BTreeMap<String, Vec<String>>) -> Result<(), ParamsError> {
    let entries: Vec<(&String, &String)> = families
        .iter()
        .flat_map(|(family, entries)| entries.iter().map(move |entry| (family, entry)))
        .collect();
    let overlap = entries
        .iter()
        .flat_map(|long| entries.iter().map(move |short| (long, short)))
        .find(|((family, entry), (other, suffix))| family != other && entry.ends_with(*suffix));
    match overlap {
        None => Ok(()),
        Some(((family, entry), (other, suffix))) => Err(ParamsError::Overlap {
            family: (*family).clone(),
            entry: (*entry).clone(),
            other: (*other).clone(),
            suffix: (*suffix).clone(),
        }),
    }
}

/// The median of `values`, reordered; None when there is none. Of an even count, the mean of
/// the two middle values, as Polars computes it.
pub(crate) fn median(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let (middle, odd) = (values.len() / 2, values.len() % 2 == 1);
    let (lower, upper, _) = values.select_nth_unstable_by(middle, f64::total_cmp);
    if odd {
        return Some(*upper);
    }
    let below = lower.iter().copied().max_by(f64::total_cmp)?;
    Some((below + *upper) / 2.0)
}

/// The centre and the scale of a reference, as `visibility.py`'s `_reference_stats`; None
/// when the reference is empty or constant.
pub(crate) fn centre_and_scale(reference: impl Iterator<Item = f64>) -> Option<(f64, f64)> {
    let mut values: Vec<f64> = reference.collect();
    let centre = median(&mut values)?;
    let mut spread: Vec<f64> = values.iter().map(|value| (value - centre).abs()).collect();
    // Summed before the MAD reorders them: the same sum every run, in the stream's order.
    let mean_ad = spread.iter().sum::<f64>() / spread.len() as f64;
    let mad = median(&mut spread)?;
    if mad > 0.0 {
        return Some((centre, MAD_TO_SIGMA * mad));
    }
    (mean_ad > 0.0).then_some((centre, MEAN_AD_TO_SIGMA * mean_ad))
}

/// What decides whether one point is scored and deviates.
#[derive(Clone, Copy, Debug, PartialEq)]
struct PointTest {
    z_min: f64,
    window_ms: i64,
    min_history_ms: i64,
    min_points: usize,
}

impl PointTest {
    fn of(params: &RobustZParams) -> Self {
        Self {
            z_min: params.z_min,
            window_ms: i64::from(params.window_minutes) * MS_PER_MINUTE,
            min_history_ms: i64::from(params.min_history_minutes) * MS_PER_MINUTE,
            // A u32 fits a usize on every target this service builds for.
            min_points: usize::try_from(params.min_points).unwrap_or(usize::MAX),
        }
    }
}

/// A point scored against its reference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Robust {
    pub(crate) median: f64,
    pub(crate) scale: f64,
    pub(crate) z: f64,
}

/// The latest deviating point of a series.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Deviation {
    /// The replay clock when it deviated: the decision time.
    clock_ms: i64,
    event_ms: i64,
    value: f64,
    robust: Robust,
    /// The minimum deviation it reached, for a series of a family the floor applies to.
    floor: Option<Floor>,
}

impl Deviation {
    fn evidence(&self, kpi_name: &str) -> Json {
        let mut evidence = json!({
            "kpi_name": kpi_name,
            "value": self.value,
            "median": self.robust.median,
            "scale": self.robust.scale,
            "z": self.robust.z,
            "deviated_at": rfc3339(self.clock_ms),
            "event_time": rfc3339(self.event_ms),
        });
        if let (Some(floor), Some(fields)) = (self.floor, evidence.as_object_mut()) {
            fields.insert("spread".into(), json!(floor.spread));
            fields.insert("min_deviation".into(), json!(floor.min_deviation));
        }
        evidence
    }
}

/// One series of one component.
#[derive(Clone, Debug, PartialEq)]
struct Series {
    /// Its index in `RobustZ::families`.
    family: usize,
    /// The event time of its first point in this run.
    first_seen_ms: i64,
    /// (event time, value), in increasing event time, none older than the window before the
    /// latest.
    points: VecDeque<(i64, f64)>,
    latest_deviation: Option<Deviation>,
}

impl Series {
    fn new(family: usize, first_seen_ms: i64) -> Self {
        Self {
            family,
            first_seen_ms,
            points: VecDeque::new(),
            latest_deviation: None,
        }
    }

    /// The point at `event_ms`, scored against the reference before it when the series has
    /// the history and the points, then stored. A point not after the last is ignored.
    fn add(&mut self, test: &PointTest, event_ms: i64, value: f64) -> Option<Robust> {
        if self
            .points
            .back()
            .is_some_and(|(last, _)| *last >= event_ms)
        {
            return None;
        }
        let oldest = event_ms.saturating_sub(test.window_ms);
        while self.points.front().is_some_and(|(at, _)| *at < oldest) {
            self.points.pop_front();
        }
        let scored = self.has_history(test, event_ms).then(|| self.score(value));
        self.points.push_back((event_ms, value));
        scored.flatten()
    }

    fn has_history(&self, test: &PointTest, event_ms: i64) -> bool {
        event_ms.saturating_sub(self.first_seen_ms) >= test.min_history_ms
            && self.points.len() >= test.min_points
    }

    fn score(&self, value: f64) -> Option<Robust> {
        let (median, scale) = centre_and_scale(self.points.iter().map(|(_, value)| *value))?;
        let z = (value - median).abs() / scale;
        Some(Robust { median, scale, z })
    }
}

/// The series of one component, by KPI name.
type Component = BTreeMap<String, Series>;

/// The series of `family` in `component` whose latest deviation is at `since_ms` or later, in
/// KPI name order.
fn deviating_since(
    component: &Component,
    family: usize,
    since_ms: i64,
) -> Vec<(&String, &Deviation)> {
    component
        .iter()
        .filter(|(_, series)| series.family == family)
        .filter_map(|(kpi, series)| series.latest_deviation.as_ref().map(|dev| (kpi, dev)))
        .filter(|(_, deviation)| deviation.clock_ms >= since_ms)
        .collect()
}

/// What the minimum deviation says of a point of `row`, of `family`, whose z reached `z_min`,
/// `deviation` being its distance to the median: Some(None) when no floor applies to the
/// family, Some(the floor) when the point reaches its series' floor, None when it does not
/// deviate.
fn floor_test(
    rule: Option<&MinDeviation>,
    family: usize,
    row: &MetricContainer,
    deviation: f64,
) -> Option<Option<Floor>> {
    match rule.filter(|rule| rule.applies_to(family)) {
        None => Some(None),
        Some(rule) => rule
            .cleared(&row.cmdb_id, &row.kpi_name, deviation)
            .map(Some),
    }
}

/// A decision of one rule of the method: `component` is faulty in `family`, for the reasons
/// of `evidence`. It becomes a detection when it opens an episode of its key.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Decision {
    pub(crate) component: String,
    pub(crate) family: String,
    pub(crate) evidence: Json,
}

/// A point of a series, from one row, and the replay clock after it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Point {
    pub(crate) event_ms: i64,
    pub(crate) clock_ms: i64,
    pub(crate) value: f64,
}

/// The method of the experiment: the point test per series and the agreement per component
/// and family, or a rise rule, then one episode per key.
#[derive(Clone, Debug, PartialEq)]
pub struct RobustZ {
    test: PointTest,
    agreeing: usize,
    agreement_ms: i64,
    quiet_ms: i64,
    /// (name, entries), in name order: a family is its index here.
    families: Vec<(String, Vec<String>)>,
    components: BTreeMap<String, Component>,
    rise: Vec<Rise>,
    /// Boxed: its state would make the method much larger than the other algorithms.
    min_deviation: Option<Box<MinDeviation>>,
    /// Boxed for the same reason.
    edge_gap: Option<Box<EdgeGap>>,
    tier_share: Option<Box<TierShare>>,
    log_count_drop: Option<Box<LogCountDrop>>,
    log_share_drop: Option<Box<LogShareDrop>>,
    rule_levels: Option<Box<RuleLevels>>,
    episode_key: EpisodeKey,
    /// The episodes of each key that has decided: (component, None) under `component`,
    /// (component, family name) under `component_family`.
    episodes: BTreeMap<(String, Option<String>), Episodes>,
}

/// The state of an optional rule, from its parameters when it has some.
fn boxed<P, R>(params: Option<&P>, new: impl Fn(&P) -> R) -> Option<Box<R>> {
    params.map(|params| Box::new(new(params)))
}

impl RobustZ {
    pub fn new(params: &RobustZParams) -> Self {
        let minutes = |count: u32| i64::from(count) * MS_PER_MINUTE;
        let families: Vec<(String, Vec<String>)> = params.families.clone().into_iter().collect();
        Self {
            test: PointTest::of(params),
            agreeing: usize::try_from(params.agreeing_series).unwrap_or(usize::MAX),
            agreement_ms: minutes(params.agreement_minutes),
            quiet_ms: minutes(params.quiet_minutes),
            min_deviation: params
                .min_deviation
                .as_ref()
                .map(|rule| Box::new(MinDeviation::new(rule, &families))),
            families,
            components: BTreeMap::new(),
            rise: params.rise.iter().map(Rise::new).collect(),
            edge_gap: boxed(params.edge_gap.as_ref(), EdgeGap::new),
            tier_share: boxed(params.tier_share.as_ref(), TierShare::new),
            log_count_drop: boxed(params.log_count_drop.as_ref(), LogCountDrop::new),
            log_share_drop: boxed(params.log_share_drop.as_ref(), LogShareDrop::new),
            rule_levels: boxed(params.rule_levels.as_ref(), RuleLevels::new),
            episode_key: params.episode_key,
            episodes: BTreeMap::new(),
        }
    }

    /// The normal state the method must be handed before the first row of the run, until it
    /// is: the minimum deviation's version.
    pub fn normal_state_needed(&self) -> Option<NormalStateRequest> {
        self.min_deviation.as_ref().and_then(|rule| rule.needed())
    }

    /// The spreads of the minimum deviation's version, read by the consumer.
    pub fn load_normal_state(&mut self, spreads: SeriesSpreads) {
        if let Some(rule) = &mut self.min_deviation {
            rule.load(spreads);
        }
    }

    /// The levels the method must be handed before the first row of the run, until it is: the
    /// rule table's version.
    pub fn rule_levels_needed(&self) -> Option<RuleLevelsRequest> {
        self.rule_levels.as_ref().and_then(|rules| rules.needed())
    }

    /// The levels of the rule table's version, read by the consumer.
    pub fn load_rule_levels(&mut self, levels: LevelTable) {
        if let Some(rules) = &mut self.rule_levels {
            rules.load(levels);
        }
    }

    /// The detections at `clock_ms`, the replay clock after `message`: each decision of the
    /// method that opens a new episode of its key, in the order decided. The minutes the clock
    /// closes are judged first, edge gap, then tier share, then log count drop, before
    /// `message` is read: it belongs to a later minute. Then its point, for a container metric
    /// row, may decide its component faulty (a deviation completing an agreement, or a rise).
    pub fn observe(&mut self, clock_ms: i64, message: &ReplayMessage) -> Vec<Fired> {
        let mut decisions = self.released_decisions(clock_ms);
        decisions.extend(self.network_decisions(clock_ms, message));
        decisions.extend(self.rule_level_decisions(clock_ms, message));
        decisions.extend(self.metric_decision(clock_ms, message));
        decisions
            .into_iter()
            .filter_map(|decision| self.fired(decision, clock_ms))
            .collect()
    }

    /// The spans dropped without a pair in this run by the edge gap rule, or else by the
    /// inbound gap of the rule table, which pairs the same spans; None without either.
    pub fn unpaired_spans(&self) -> Option<u64> {
        self.edge_gap
            .as_ref()
            .map(|rule| rule.unpaired_spans())
            .or_else(|| self.rule_levels.as_ref()?.unpaired_spans())
    }

    /// The decisions the rule table held until the clock passed their instant, released at
    /// `clock_ms` (`restart_silence.rs`).
    fn released_decisions(&mut self, clock_ms: i64) -> Vec<Decision> {
        let Some(rules) = self.rule_levels.as_deref_mut() else {
            return Vec::new();
        };
        rules
            .release(clock_ms)
            .into_iter()
            .filter_map(|judged| judged.decision)
            .collect()
    }

    /// The decisions of the rule table: on the trace minutes `clock_ms` closes, then on
    /// `message`, a span read into the open minute or a container point.
    fn rule_level_decisions(&mut self, clock_ms: i64, message: &ReplayMessage) -> Vec<Decision> {
        let Some(rules) = self.rule_levels.as_deref_mut() else {
            return Vec::new();
        };
        rules
            .observe(clock_ms, message)
            .into_iter()
            .filter_map(|judged| judged.decision)
            .collect()
    }

    /// The decisions of the network rules on the minutes `clock_ms` closes; then `message`,
    /// when it is a span or a log line, is read into the minute open at `clock_ms`.
    fn network_decisions(&mut self, clock_ms: i64, message: &ReplayMessage) -> Vec<Decision> {
        let mut decisions: Vec<Decision> = self
            .edge_gap
            .as_deref_mut()
            .and_then(|rule| rule.advance(clock_ms))
            .into_iter()
            .collect();
        if let Some(rule) = self.tier_share.as_deref_mut() {
            decisions.extend(rule.advance(clock_ms));
        }
        if let Some(rule) = self.log_count_drop.as_deref_mut() {
            decisions.extend(rule.advance(clock_ms));
        }
        if let Some(rule) = self.log_share_drop.as_deref_mut() {
            decisions.extend(rule.advance(clock_ms));
        }
        match &message.payload {
            Payload::Row(Row::TraceSpan(span)) => self.read_span(span, clock_ms),
            Payload::Row(Row::LogService(line)) => self.read_line(line),
            _ => {}
        }
        decisions
    }

    /// `span`, read by the network rules on spans into the minute open at `clock_ms`, the gate
    /// of the log count drop included.
    fn read_span(&mut self, span: &TraceSpan, clock_ms: i64) {
        if let Some(rule) = self.edge_gap.as_deref_mut() {
            rule.read(span, clock_ms);
        }
        if let Some(rule) = self.tier_share.as_deref_mut() {
            rule.read(span, clock_ms);
        }
        if let Some(rule) = self.log_count_drop.as_deref_mut() {
            rule.read_span(span);
        }
    }

    /// `line`, read by the log count drop and the log share drop into their open minute.
    fn read_line(&mut self, line: &LogService) {
        if let Some(rule) = self.log_count_drop.as_deref_mut() {
            rule.read(line);
        }
        if let Some(rule) = self.log_share_drop.as_deref_mut() {
            rule.read(line);
        }
    }

    /// The detection of `decision` at `clock_ms`, when it opens an episode of its key.
    fn fired(&mut self, decision: Decision, clock_ms: i64) -> Option<Fired> {
        let Decision {
            component,
            family,
            mut evidence,
        } = decision;
        if let Some(fields) = evidence.as_object_mut() {
            fields.insert("episode_key".into(), json!(self.episode_key.name()));
        }
        self.opens(&component, &family, clock_ms).then_some(Fired {
            detected_at_ms: clock_ms,
            component: Some(component),
            evidence,
        })
    }

    /// The decision of the point of `message`, a container metric row, when it decides its
    /// component faulty.
    fn metric_decision(&mut self, clock_ms: i64, message: &ReplayMessage) -> Option<Decision> {
        let Payload::Row(Row::MetricContainer(row)) = &message.payload else {
            return None;
        };
        if !row.value.is_finite() {
            return None;
        }
        let point = Point {
            event_ms: message.event_time_ms,
            clock_ms,
            value: row.value,
        };
        let watching = self
            .rise
            .iter_mut()
            .find(|rise| rise.watches(&row.kpi_name));
        let (family, evidence) = match watching {
            Some(rise) => (rise.family().to_owned(), rise.decides(row, point)?),
            None => self.agreement(row, point)?,
        };
        Some(Decision {
            component: row.cmdb_id.clone(),
            family,
            evidence,
        })
    }

    /// The family and the evidence of a z decision, when the point of `row` deviates and
    /// completes an agreement of its family on its component.
    fn agreement(&mut self, row: &MetricContainer, point: Point) -> Option<(String, Json)> {
        let family = self.family_of(&row.kpi_name)?;
        if !self.deviates(row, family, point) {
            return None;
        }
        let since_ms = point.clock_ms.saturating_sub(self.agreement_ms);
        let agreeing = deviating_since(self.components.get(&row.cmdb_id)?, family, since_ms);
        if agreeing.len() < self.agreeing {
            return None;
        }
        let (name, _) = self.families.get(family)?;
        Some((name.clone(), self.evidence(family, &agreeing)))
    }

    /// A decision of `family` on `cmdb_id` at `clock_ms`: true when it opens an episode of
    /// its key.
    fn opens(&mut self, cmdb_id: &str, family: &str, clock_ms: i64) -> bool {
        let family = match self.episode_key {
            EpisodeKey::Component => None,
            EpisodeKey::ComponentFamily => Some(family.to_owned()),
        };
        let quiet_ms = self.quiet_ms;
        self.episodes
            .entry((cmdb_id.to_owned(), family))
            .or_insert_with(|| Episodes::new(quiet_ms))
            .decide(clock_ms)
    }

    /// The family of a KPI name: the first, in name order, with an entry it ends with.
    fn family_of(&self, kpi_name: &str) -> Option<usize> {
        self.families.iter().position(|(_, entries)| {
            entries
                .iter()
                .any(|entry| kpi_name.ends_with(entry.as_str()))
        })
    }

    /// Whether the point of `row`'s series deviates: its z reaches `z_min` and, for a family
    /// of the minimum deviation, its distance to the median reaches the series' floor. Its
    /// deviation is then recorded.
    fn deviates(&mut self, row: &MetricContainer, family: usize, point: Point) -> bool {
        let component = self.components.entry(row.cmdb_id.clone()).or_default();
        let series = component
            .entry(row.kpi_name.clone())
            .or_insert_with(|| Series::new(family, point.event_ms));
        let Some(robust) = series.add(&self.test, point.event_ms, point.value) else {
            return false;
        };
        if robust.z < self.test.z_min {
            return false;
        }
        let deviation = (point.value - robust.median).abs();
        let floored = self.min_deviation.as_deref();
        let Some(floor) = floor_test(floored, family, row, deviation) else {
            return false;
        };
        series.latest_deviation = Some(Deviation {
            clock_ms: point.clock_ms,
            event_ms: point.event_ms,
            value: point.value,
            robust,
            floor,
        });
        true
    }

    /// The points a series keeps, and whether it has deviated in this run; None when it has
    /// no state.
    #[cfg(test)]
    pub(crate) fn series_state(&self, cmdb_id: &str, kpi_name: &str) -> Option<(usize, bool)> {
        let series = self.components.get(cmdb_id)?.get(kpi_name)?;
        Some((series.points.len(), series.latest_deviation.is_some()))
    }

    /// The rise rules, in the order of the array.
    #[cfg(test)]
    pub(crate) fn rises(&self) -> &[Rise] {
        &self.rise
    }

    fn evidence(&self, family: usize, agreeing: &[(&String, &Deviation)]) -> Json {
        let series: Vec<Json> = agreeing
            .iter()
            .map(|(kpi, deviation)| deviation.evidence(kpi))
            .collect();
        let mut evidence = json!({
            "family": self.families.get(family).map(|(name, _)| name.as_str()),
            "rule": RULE,
            "series": series,
            "z_min": self.test.z_min,
            "agreeing_series": self.agreeing,
            "agreement_minutes": self.agreement_ms / MS_PER_MINUTE,
        });
        let floored = self
            .min_deviation
            .as_ref()
            .filter(|rule| rule.applies_to(family));
        if let (Some(rule), Some(fields)) = (floored, evidence.as_object_mut()) {
            fields.insert("normal_state".into(), json!(rule.normal_state()));
        }
        evidence
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::detector::{ConfigError, Detector, DetectorConfig, parse_config};
    use crate::message::TraceSpan;

    pub(crate) const SECOND: i64 = 1_000;
    pub(crate) const MINUTE: i64 = 60_000;
    /// 2021-03-04T02:00:00Z.
    pub(crate) const T: i64 = 1_614_823_200_000;
    pub(crate) const TOMCAT: &str = "Tomcat01";
    const MG: &str = "MG01";
    pub(crate) const USER_TIME: &str = "OSLinux-CPU_CPU_CPUUserTime";
    pub(crate) const JVM_CPU: &str = "JVM-Operating System_7779_JVM_JVM_CPULoad";
    const USED_MEM: &str = "OSLinux-OSLinux_MEMORY_MEMORY_MEMUsedMemPerc";
    const FS_USED: &str = "OSLinux-OSLinux_FILESYSTEM_-tomcat_FSUsedSpace";
    const NOT_LISTED: &str = "OSLinux-OSLinux_NETWORK_ens160_NETBandwidthUtil";
    /// Seconds between two points of a baseline: the irregular cadence of the dataset.
    const CADENCE_S: [i64; 6] = [60, 300, 120, 180, 90, 240];
    /// The values of a baseline, in turn. Over 13 points: median 40.0, MAD 0.3.
    const LEVELS: [f64; 6] = [40.0, 41.5, 39.2, 40.8, 40.3, 39.7];
    /// A baseline of 13 points from T ends 33 minutes after it: past the 30 of history.
    pub(crate) const BASELINE_POINTS: usize = 13;
    /// A minute after the last point of a baseline from T.
    pub(crate) const AFTER: i64 = T + 34 * MINUTE;
    /// Far from a baseline: z of about 124.
    pub(crate) const SPIKE: f64 = 95.0;

    pub(crate) fn families() -> BTreeMap<String, Vec<String>> {
        let family = |name: &str, entries: &[&str]| {
            let entries = entries.iter().map(|entry| (*entry).to_owned()).collect();
            (name.to_owned(), entries)
        };
        BTreeMap::from([
            family(
                "cpu",
                &["CPU_CPU_CPUUserTime", "CPU_CPU_CPUCpuUtil", "_JVM_CPULoad"],
            ),
            family("disk_space", &["_FSUsedSpace", "_FSCapacity"]),
            family("memory", &["MEMORY_MEMORY_MEMUsedMemPerc"]),
        ])
    }

    pub(crate) fn params() -> RobustZParams {
        RobustZParams {
            z_min: 10.0,
            agreeing_series: 2,
            agreement_minutes: 3,
            window_minutes: 60,
            min_history_minutes: 30,
            min_points: 10,
            quiet_minutes: 15,
            episode_key: EpisodeKey::Component,
            families: families(),
            rise: Vec::new(),
            min_deviation: None,
            edge_gap: None,
            tier_share: None,
            log_count_drop: None,
            log_share_drop: None,
            rule_levels: None,
        }
    }

    /// A container metric row as the stream carries it: the source timestamp in seconds,
    /// available at its event time.
    pub(crate) fn metric(
        component: &str,
        kpi_name: &str,
        event_ms: i64,
        value: f64,
    ) -> ReplayMessage {
        let row = MetricContainer {
            timestamp: event_ms / 1000,
            cmdb_id: component.into(),
            kpi_name: kpi_name.into(),
            value,
        };
        ReplayMessage {
            experiment_id: "8704edb991a5ef24".into(),
            replay_run_id: "run-a".into(),
            event_time_ms: event_ms,
            available_time_ms: event_ms,
            payload: Payload::Row(Row::MetricContainer(row)),
        }
    }

    /// `count` ordinary points of a series from `start`, on the irregular cadence.
    fn baseline(component: &str, kpi_name: &str, start: i64, count: usize) -> Vec<ReplayMessage> {
        let times = (0..count).scan(start, |at, index| {
            let now = *at;
            *at += CADENCE_S[index % CADENCE_S.len()] * SECOND;
            Some(now)
        });
        times
            .zip(LEVELS.iter().cycle())
            .map(|(at, value)| metric(component, kpi_name, at, *value))
            .collect()
    }

    /// The baselines from T of `series` (component, KPI name), in available-time order.
    pub(crate) fn baselines(series: &[(&str, &str)]) -> Vec<ReplayMessage> {
        let mut all: Vec<ReplayMessage> = series
            .iter()
            .flat_map(|(component, kpi)| baseline(component, kpi, T, BASELINE_POINTS))
            .collect();
        all.sort_by_key(|message| message.available_time_ms);
        all
    }

    /// What `method` fires on `messages`, the clock being each message's available time.
    pub(crate) fn feed(method: &mut RobustZ, messages: &[ReplayMessage]) -> Vec<Fired> {
        messages
            .iter()
            .flat_map(|message| method.observe(message.available_time_ms, message))
            .collect()
    }

    /// A method of `params` that has read the baselines of `series`, firing nothing.
    pub(crate) fn warmed_with(params: &RobustZParams, series: &[(&str, &str)]) -> RobustZ {
        let mut method = RobustZ::new(params);
        assert_eq!(feed(&mut method, &baselines(series)), []);
        method
    }

    fn warmed(series: &[(&str, &str)]) -> RobustZ {
        warmed_with(&params(), series)
    }

    /// The clocks and components of what `method` fires on `messages`.
    fn fired(method: &mut RobustZ, messages: &[ReplayMessage]) -> Vec<(i64, Option<String>)> {
        feed(method, messages)
            .into_iter()
            .map(|fired| (fired.detected_at_ms, fired.component))
            .collect()
    }

    pub(crate) fn tomcat_at(at: i64) -> (i64, Option<String>) {
        (at, Some(TOMCAT.to_owned()))
    }

    // The configuration.

    /// The section of the experiment's canonical JSON, with `changes` applied: a value
    /// replaces a key's, None removes it.
    pub(crate) fn section(changes: &[(&str, Option<Json>)]) -> Json {
        let mut section = json!({
            "algorithm": "robust_z", "z_min": 10.0, "agreeing_series": 2,
            "agreement_minutes": 3, "window_minutes": 60, "min_history_minutes": 30,
            "min_points": 10, "quiet_minutes": 15,
            "families": {"cpu": ["CPU_CPU_CPUUserTime", "_JVM_CPULoad"],
                         "disk_space": ["_FSUsedSpace", "_FSCapacity"]},
        });
        for (key, value) in changes {
            match value {
                Some(value) => section[*key] = value.clone(),
                None => drop(section.as_object_mut().unwrap().remove(*key)),
            }
        }
        section
    }

    pub(crate) fn config_of(section: &Json) -> Result<Option<DetectorConfig>, ConfigError> {
        parse_config(&json!({"name": "x", "detector": section}).to_string())
    }

    pub(crate) fn refused(changes: &[(&str, Option<Json>)]) -> String {
        match config_of(&section(changes)) {
            Err(ConfigError::Invalid(message)) => message,
            other => panic!("{changes:?}: expected Invalid, got {other:?}"),
        }
    }

    #[test]
    fn robust_z_is_selected_with_its_parameters_and_named_as_its_stage() {
        let config = config_of(&section(&[]));
        let Ok(Some(DetectorConfig::RobustZ(read))) = config else {
            panic!("expected robust_z, got {config:?}");
        };
        let counts = (
            read.agreeing_series,
            read.agreement_minutes,
            read.window_minutes,
            read.min_history_minutes,
            read.min_points,
            read.quiet_minutes,
        );
        assert_eq!((read.z_min, counts), (10.0, (2, 3, 60, 30, 10, 15)));
        let cpu = ["CPU_CPU_CPUUserTime", "_JVM_CPULoad"]
            .map(String::from)
            .to_vec();
        assert_eq!(read.families.get("cpu"), Some(&cpu));
        assert_eq!(read.families.len(), 2);
        let detector = Detector::new(Some(&DetectorConfig::RobustZ(read)), T);
        assert_eq!(detector.stage(), "robust_z");
    }

    #[test]
    fn each_invalid_number_is_refused_naming_its_key() {
        let invalid = [
            ("z_min", vec![json!(0), json!(-1.5), json!("10")]),
            ("agreeing_series", vec![json!(0), json!(2.5), json!("2")]),
            ("agreement_minutes", vec![json!(0), json!(-3)]),
            ("window_minutes", vec![json!(0), json!(4_294_967_296_u64)]),
            ("min_history_minutes", vec![json!(-1), json!(1.5)]),
            ("min_points", vec![json!(0), json!(1)]),
            ("quiet_minutes", vec![json!(0), json!(null)]),
        ];
        let cases = invalid
            .into_iter()
            .flat_map(|(key, values)| values.into_iter().map(move |value| (key, value)));
        for (key, value) in cases {
            let message = refused(&[(key, Some(value.clone()))]);
            let expected = format!("{key} = {value}: expected");
            assert!(message.starts_with(&expected), "{message}");
        }
    }

    #[test]
    fn the_lowest_values_allowed_are_accepted() {
        let lowest = [
            ("z_min", json!(0.001)),
            ("agreeing_series", json!(1)),
            ("agreement_minutes", json!(1)),
            ("window_minutes", json!(1)),
            ("min_history_minutes", json!(0)),
            ("min_points", json!(2)),
            ("quiet_minutes", json!(1)),
        ];
        let changes: Vec<(&str, Option<Json>)> = lowest
            .into_iter()
            .map(|(key, value)| (key, Some(value)))
            .collect();
        assert!(matches!(config_of(&section(&changes)), Ok(Some(_))));
    }

    #[test]
    fn a_history_may_equal_the_window_but_not_exceed_it() {
        let equal = [("min_history_minutes", Some(json!(60)))];
        assert!(matches!(config_of(&section(&equal)), Ok(Some(_))));
        let message = refused(&[("min_history_minutes", Some(json!(61)))]);
        assert!(
            message.starts_with("min_history_minutes = 61: expected at most window_minutes (60)"),
            "{message}"
        );
    }

    #[test]
    fn an_unknown_or_missing_key_is_refused_naming_it() {
        let message = refused(&[("z_mim", Some(json!(10)))]);
        assert!(message.contains("unknown field `z_mim`"), "{message}");
        for key in ["z_min", "min_history_minutes", "families"] {
            let message = refused(&[(key, None)]);
            assert!(
                message.contains(&format!("missing field `{key}`")),
                "{message}"
            );
        }
    }

    #[test]
    fn families_without_a_family_an_entry_or_a_name_are_refused() {
        let cases = [
            (json!({}), "families is empty"),
            (json!({"cpu": []}), "family cpu has no entry"),
            (
                json!({"cpu": ["_JVM_CPULoad", ""]}),
                "family cpu has an empty entry",
            ),
            (json!({"": ["_JVM_CPULoad"]}), "a family is named \"\""),
            (json!({"cpu": "_JVM_CPULoad"}), "expected a sequence"),
        ];
        for (families, expected) in cases {
            let message = refused(&[("families", Some(families))]);
            assert!(message.contains(expected), "{message}");
        }
    }

    #[test]
    fn an_entry_ending_with_an_entry_of_another_family_is_refused_naming_both() {
        let overlapping = json!({"cpu": ["_CPULoad"], "jvm": ["_GC", "_JVM_CPULoad"]});
        let message = refused(&[("families", Some(overlapping))]);
        assert!(
            message.starts_with(
                "entry _JVM_CPULoad of family jvm ends with entry _CPULoad of family cpu"
            ),
            "{message}"
        );
        let same_family = json!({"cpu": ["_CPULoad", "_JVM_CPULoad"], "jvm": ["_GC"]});
        assert!(matches!(
            config_of(&section(&[("families", Some(same_family))])),
            Ok(Some(_))
        ));
    }

    #[test]
    fn a_number_json_cannot_hold_refuses_the_whole_configuration() {
        // What makes every z_min read finite: serde_json refuses it before any check.
        let text = section(&[])
            .to_string()
            .replace("\"z_min\":10.0", "\"z_min\":1e400");
        assert!(text.contains("1e400"), "{text}");
        let config = parse_config(&format!(r#"{{"name":"x","detector":{text}}}"#));
        assert!(matches!(config, Err(ConfigError::NotJson(_))), "{config:?}");
    }

    // The centre and the scale.

    #[test]
    fn median_of_an_even_count_is_the_mean_of_the_two_middle_values() {
        assert_eq!(median(&mut [10.0, 1.0, 4.0, 2.0]), Some(3.0));
        assert_eq!(median(&mut [7.0, 1.0, 4.0]), Some(4.0));
        assert_eq!(median(&mut [2.5]), Some(2.5));
        assert_eq!(median(&mut []), None);
    }

    #[test]
    fn scale_is_1_4826_times_the_mad_when_the_mad_is_above_zero() {
        // Polars on [1, 2, 4, 10]: median 3, deviations 2, 1, 1, 7, MAD 1.5.
        let (centre, scale) = centre_and_scale([1.0, 2.0, 4.0, 10.0].into_iter()).unwrap();
        assert_eq!(centre, 3.0);
        assert!((scale - 2.2239).abs() < 1e-12, "{scale}");
    }

    #[test]
    fn scale_is_1_2533_times_the_mean_deviation_when_the_mad_is_zero() {
        // Deviations 0, 0, 0, 0, 4: MAD 0, mean absolute deviation 0.8.
        let (centre, scale) = centre_and_scale([5.0, 5.0, 9.0, 5.0, 5.0].into_iter()).unwrap();
        assert_eq!(centre, 5.0);
        assert!((scale - 1.002_64).abs() < 1e-12, "{scale}");
    }

    #[test]
    fn a_constant_or_empty_reference_has_no_scale() {
        assert_eq!(centre_and_scale([7.0; 10].into_iter()), None);
        assert_eq!(centre_and_scale(std::iter::empty()), None);
    }

    // The point test of one series.

    fn point_test() -> PointTest {
        PointTest {
            z_min: 10.0,
            window_ms: 60 * MINUTE,
            min_history_ms: 30 * MINUTE,
            min_points: 10,
        }
    }

    /// A series that has stored `points` (event time, value), first seen at the first one.
    fn series_of(points: &[(i64, f64)]) -> Series {
        let mut series = Series::new(0, points[0].0);
        for (at, value) in points {
            series.add(&point_test(), *at, *value);
        }
        series
    }

    /// The values 1 to 10, two minutes apart from T.
    fn one_to_ten() -> Vec<(i64, f64)> {
        (0..10)
            .map(|index| (T + index * 2 * MINUTE, (index + 1) as f64))
            .collect()
    }

    #[test]
    fn a_point_is_scored_on_the_points_before_it_then_joins_them() {
        let mut series = series_of(&one_to_ten());
        // Median 5.5, MAD 2.5: with the point itself the median would be 6.
        let scored = series.add(&point_test(), T + 30 * MINUTE, 100.0).unwrap();
        assert_eq!(scored.median, 5.5);
        assert!((scored.scale - 3.7065).abs() < 1e-12, "{scored:?}");
        assert!((scored.z - 94.5 / 3.7065).abs() < 1e-9, "{scored:?}");
        // It deviated, and it is in the reference of the next point all the same.
        let next = series.add(&point_test(), T + 31 * MINUTE, 5.0).unwrap();
        assert_eq!((next.median, series.points.len()), (6.0, 12));
    }

    #[test]
    fn the_mean_deviation_branch_scores_a_point_by_hand() {
        // Nine 5s and one 9: MAD 0, mean absolute deviation 0.4, scale 0.50132.
        let mut points: Vec<(i64, f64)> = (0..10).map(|i| (T + i * 2 * MINUTE, 5.0)).collect();
        points[4].1 = 9.0;
        let scored = series_of(&points)
            .add(&point_test(), T + 30 * MINUTE, 10.0)
            .unwrap();
        assert_eq!(scored.median, 5.0);
        assert!((scored.scale - 0.501_32).abs() < 1e-12, "{scored:?}");
        assert!((scored.z - 5.0 / 0.501_32).abs() < 1e-9, "{scored:?}");
    }

    #[test]
    fn a_constant_reference_is_not_scored() {
        let points: Vec<(i64, f64)> = (0..10).map(|i| (T + i * 2 * MINUTE, 7.0)).collect();
        let mut series = series_of(&points);
        assert_eq!(series.add(&point_test(), T + 30 * MINUTE, 1000.0), None);
        assert_eq!(series.points.len(), 11, "stored all the same");
    }

    #[test]
    fn no_score_before_the_history_even_with_the_points() {
        // Twelve points from T, a minute apart: enough points, not enough history.
        let points: Vec<(i64, f64)> = (0..12)
            .map(|i| (T + i * MINUTE, LEVELS[i as usize % 6]))
            .collect();
        let mut series = series_of(&points);
        assert_eq!(series.add(&point_test(), T + 30 * MINUTE - 1, 40.0), None);
        assert!(series.add(&point_test(), T + 30 * MINUTE, 40.0).is_some());
    }

    /// What a method of `params` fires on two CPU series of Tomcat01, a point a minute from T
    /// for 20 minutes, then both far off at minute 20.
    fn fired_after_twenty_minutes(params: &RobustZParams) -> Vec<Fired> {
        let mut rows: Vec<ReplayMessage> = (0..20)
            .flat_map(|i| {
                let value = LEVELS[i % LEVELS.len()];
                let at = T + i as i64 * MINUTE;
                [
                    metric(TOMCAT, USER_TIME, at, value),
                    metric(TOMCAT, JVM_CPU, at, value),
                ]
            })
            .collect();
        rows.push(metric(TOMCAT, USER_TIME, T + 20 * MINUTE, SPIKE));
        rows.push(metric(TOMCAT, JVM_CPU, T + 20 * MINUTE, SPIKE));
        feed(&mut RobustZ::new(params), &rows)
    }

    #[test]
    fn the_method_counts_the_history_in_minutes() {
        assert_eq!(
            fired_after_twenty_minutes(&params()),
            [],
            "20 of 30 minutes"
        );
        let mut twenty = params();
        twenty.min_history_minutes = 20;
        assert_eq!(fired_after_twenty_minutes(&twenty).len(), 1);
    }

    #[test]
    fn no_score_under_the_points_even_with_the_history() {
        let mut series = series_of(&one_to_ten()[..9]);
        assert_eq!(series.add(&point_test(), T + 40 * MINUTE, 3.0), None);
        // That point made ten.
        assert!(series.add(&point_test(), T + 41 * MINUTE, 3.0).is_some());
    }

    #[test]
    fn points_older_than_the_window_leave_the_reference_and_the_memory() {
        // Ten points from T, a minute apart; the next one is an hour after the first.
        let points: Vec<(i64, f64)> = (0..10)
            .map(|i| (T + i * MINUTE, LEVELS[i as usize % 6]))
            .collect();
        let mut at_bound = series_of(&points);
        assert!(
            at_bound.add(&point_test(), T + 60 * MINUTE, 40.0).is_some(),
            "T is in"
        );
        let mut past = series_of(&points);
        assert_eq!(
            past.add(&point_test(), T + 60 * MINUTE + 1, 40.0),
            None,
            "T is out"
        );
        assert_eq!(past.points.front(), Some(&(T + MINUTE, LEVELS[1])));
        assert_eq!(past.points.len(), 10);
    }

    #[test]
    fn a_point_not_after_its_series_last_is_ignored() {
        let mut series = series_of(&one_to_ten());
        let last = T + 18 * MINUTE;
        for at in [last, last - MINUTE] {
            assert_eq!(series.add(&point_test(), at, 99.0), None);
            assert_eq!(series.points.len(), 10, "{at}");
        }
        assert_eq!(series.points.back(), Some(&(last, 10.0)));
    }

    // The method: which rows, which series, the agreement, the episodes.

    #[test]
    fn a_kpi_name_in_no_family_is_ignored_and_keeps_no_state() {
        let mut method = warmed(&[(TOMCAT, NOT_LISTED)]);
        let spikes = [metric(TOMCAT, NOT_LISTED, AFTER, SPIKE)];
        assert_eq!(feed(&mut method, &spikes), []);
        assert!(method.components.is_empty());
    }

    #[test]
    fn a_family_is_the_one_whose_entry_ends_the_kpi_name() {
        let method = RobustZ::new(&params());
        assert_eq!(method.family_of(JVM_CPU), Some(0));
        assert_eq!(method.family_of(FS_USED), Some(1));
        assert_eq!(method.family_of(USED_MEM), Some(2));
        assert_eq!(method.family_of("OSLinux-CPU_CPU_CPUUserTime_total"), None);
        assert_eq!(method.family_of(NOT_LISTED), None);
    }

    #[test]
    fn rows_of_other_signals_change_nothing() {
        let span = TraceSpan {
            timestamp: T,
            cmdb_id: TOMCAT.into(),
            parent_id: "f2c1b0e7a9d84c3b".into(),
            span_id: "1a2b3c4d5e6f7081".into(),
            trace_id: "9e8d7c6b5a493827".into(),
            duration: 250,
        };
        let mut message = metric(TOMCAT, USER_TIME, T, 40.0);
        message.payload = Payload::Row(Row::TraceSpan(span));
        let mut method = RobustZ::new(&params());
        assert_eq!(method.observe(T, &message), []);
        assert!(method.components.is_empty());
    }

    #[test]
    fn two_series_of_one_family_on_one_component_agree_up_to_the_bound() {
        let series = [(TOMCAT, USER_TIME), (TOMCAT, JVM_CPU)];
        let mut method = warmed(&series);
        let spikes = [
            metric(TOMCAT, USER_TIME, AFTER, SPIKE),
            metric(TOMCAT, JVM_CPU, AFTER + 3 * MINUTE, SPIKE),
        ];
        assert_eq!(fired(&mut method, &spikes), [tomcat_at(AFTER + 3 * MINUTE)]);
        let mut method = warmed(&series);
        let spikes = [
            metric(TOMCAT, USER_TIME, AFTER, SPIKE),
            metric(TOMCAT, JVM_CPU, AFTER + 3 * MINUTE + 1, SPIKE),
        ];
        assert_eq!(fired(&mut method, &spikes), []);
    }

    #[test]
    fn one_series_deviating_twice_is_not_two() {
        let mut method = warmed(&[(TOMCAT, USER_TIME), (TOMCAT, JVM_CPU)]);
        let spikes = [
            metric(TOMCAT, USER_TIME, AFTER, SPIKE),
            metric(TOMCAT, USER_TIME, AFTER + MINUTE, SPIKE),
        ];
        assert_eq!(fired(&mut method, &spikes), []);
    }

    #[test]
    fn two_families_or_two_components_do_not_add_up() {
        let mut method = warmed(&[(TOMCAT, USER_TIME), (TOMCAT, USED_MEM)]);
        let spikes = [
            metric(TOMCAT, USER_TIME, AFTER, SPIKE),
            metric(TOMCAT, USED_MEM, AFTER + MINUTE, SPIKE),
        ];
        assert_eq!(fired(&mut method, &spikes), [], "two families");
        let mut method = warmed(&[(TOMCAT, USER_TIME), (MG, JVM_CPU)]);
        let spikes = [
            metric(TOMCAT, USER_TIME, AFTER, SPIKE),
            metric(MG, JVM_CPU, AFTER + MINUTE, SPIKE),
        ];
        assert_eq!(fired(&mut method, &spikes), [], "two components");
    }

    #[test]
    fn a_point_that_does_not_deviate_decides_nothing() {
        let mut params = params();
        params.agreeing_series = 1;
        let mut method = warmed_with(&params, &[(TOMCAT, USER_TIME)]);
        let points = [
            metric(TOMCAT, USER_TIME, AFTER, 41.0),
            metric(TOMCAT, USER_TIME, AFTER + MINUTE, SPIKE),
        ];
        assert_eq!(fired(&mut method, &points), [tomcat_at(AFTER + MINUTE)]);
    }

    #[test]
    fn a_point_whose_z_equals_z_min_deviates() {
        let mut params = params();
        params.agreeing_series = 1;
        let spike = [metric(TOMCAT, USER_TIME, AFTER, SPIKE)];
        let first = feed(&mut warmed_with(&params, &[(TOMCAT, USER_TIME)]), &spike);
        let z = first[0].evidence["series"][0]["z"].as_f64().unwrap();
        params.z_min = z;
        let at_limit = fired(&mut warmed_with(&params, &[(TOMCAT, USER_TIME)]), &spike);
        assert_eq!(at_limit, [tomcat_at(AFTER)]);
        params.z_min = z.next_up();
        let above = fired(&mut warmed_with(&params, &[(TOMCAT, USER_TIME)]), &spike);
        assert_eq!(above, []);
    }

    /// Both CPU series of `component` deviating at `at` and a minute later.
    fn cpu_fault(component: &str, at: i64) -> [ReplayMessage; 4] {
        [USER_TIME, JVM_CPU, USER_TIME, JVM_CPU]
            .iter()
            .zip([at, at, at + MINUTE, at + MINUTE])
            .map(|(kpi, at)| metric(component, kpi, at, SPIKE))
            .collect::<Vec<_>>()
            .try_into()
            .unwrap()
    }

    #[test]
    fn a_sustained_fault_on_a_component_is_one_detection_until_a_quiet_period() {
        let mut method = warmed(&[(TOMCAT, USER_TIME), (TOMCAT, JVM_CPU)]);
        // Decisions at AFTER and AFTER + 1, then at AFTER + 16: a quiet period after the last.
        let mut spikes = cpu_fault(TOMCAT, AFTER).to_vec();
        spikes.extend(cpu_fault(TOMCAT, AFTER + 16 * MINUTE));
        let opened = fired(&mut method, &spikes);
        assert_eq!(opened, [tomcat_at(AFTER), tomcat_at(AFTER + 16 * MINUTE)]);
    }

    #[test]
    fn two_components_open_their_own_detections_in_the_same_minute() {
        let mut method = warmed(&[
            (TOMCAT, USER_TIME),
            (TOMCAT, JVM_CPU),
            (MG, USER_TIME),
            (MG, JVM_CPU),
        ]);
        let mut spikes = cpu_fault(TOMCAT, AFTER).to_vec();
        spikes.extend(cpu_fault(MG, AFTER + 30 * SECOND));
        spikes.sort_by_key(|message| message.available_time_ms);
        let opened = fired(&mut method, &spikes);
        let mg = (AFTER + 30 * SECOND, Some(MG.to_owned()));
        assert_eq!(opened, [tomcat_at(AFTER), mg]);
    }

    #[test]
    fn a_non_finite_value_is_not_a_point() {
        let mut method = warmed(&[(TOMCAT, USER_TIME), (TOMCAT, JVM_CPU)]);
        let odd = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
        let rows: Vec<ReplayMessage> = odd
            .iter()
            .flat_map(|value| {
                [
                    metric(TOMCAT, USER_TIME, AFTER, *value),
                    metric(MG, JVM_CPU, AFTER, *value),
                ]
            })
            .collect();
        assert_eq!(feed(&mut method, &rows), []);
        assert_eq!(
            method.components[TOMCAT][USER_TIME].points.len(),
            BASELINE_POINTS
        );
        assert!(
            !method.components.contains_key(MG),
            "no series starts with one"
        );
    }

    #[test]
    fn the_point_s_time_is_the_envelope_s_event_time_not_the_row_s_timestamp() {
        let series = [(TOMCAT, USER_TIME), (TOMCAT, JVM_CPU)];
        let mut messages = baselines(&series);
        messages.extend(cpu_fault(TOMCAT, AFTER));
        let rows = messages
            .iter_mut()
            .filter_map(|message| match &mut message.payload {
                Payload::Row(Row::MetricContainer(row)) => Some(row),
                _ => None,
            });
        rows.for_each(|row| row.timestamp = 7);
        let mut method = RobustZ::new(&params());
        assert_eq!(fired(&mut method, &messages), [tomcat_at(AFTER)]);
    }

    /// A CPU fault on Tomcat01: user time far off at AFTER, the disk space too (another
    /// family), the JVM's CPU two minutes later. The clock is a quarter of a second after each
    /// point: the decision time is the clock's, the point's time its event time.
    fn cpu_fault_evidence() -> Fired {
        cpu_fault_evidence_with(RobustZ::new(&params()))
    }

    /// The same with `method`, fresh: its normal state loaded when it needs one.
    pub(crate) fn cpu_fault_evidence_with(method: RobustZ) -> Fired {
        let mut method = method;
        let baselines = baselines(&[(TOMCAT, USER_TIME), (TOMCAT, JVM_CPU), (TOMCAT, FS_USED)]);
        assert_eq!(feed(&mut method, &baselines), []);
        let rows = [
            metric(TOMCAT, USER_TIME, AFTER, SPIKE),
            metric(TOMCAT, FS_USED, AFTER, SPIKE),
            metric(TOMCAT, JVM_CPU, AFTER + 2 * MINUTE, 12.0),
        ];
        let mut fired: Vec<Fired> = rows
            .iter()
            .flat_map(|row| method.observe(row.event_time_ms + 250, row))
            .collect();
        assert_eq!(fired.len(), 1, "{fired:?}");
        fired.remove(0)
    }

    #[test]
    fn evidence_names_the_family_the_agreeing_series_in_name_order_and_the_parameters() {
        let fired = cpu_fault_evidence();
        assert_eq!(fired.detected_at_ms, AFTER + 2 * MINUTE + 250);
        let evidence = &fired.evidence;
        let named = (&evidence["family"], &evidence["z_min"]);
        assert_eq!(named, (&json!("cpu"), &json!(10.0)));
        let counts = (&evidence["agreeing_series"], &evidence["agreement_minutes"]);
        assert_eq!(counts, (&json!(2), &json!(3)));
        let series = evidence["series"].as_array().unwrap();
        let kpis: Vec<&Json> = series.iter().map(|series| &series["kpi_name"]).collect();
        let expected = [JVM_CPU, USER_TIME].map(Json::from);
        assert_eq!(kpis, expected.iter().collect::<Vec<_>>());
        assert_eq!(series[1]["deviated_at"], "2021-03-04T02:34:00.250Z");
        assert_eq!(series[1]["value"], json!(SPIKE));
    }

    #[test]
    fn evidence_of_a_series_is_its_point_its_reference_and_its_times() {
        let fired = cpu_fault_evidence();
        let jvm = &fired.evidence["series"][0];
        assert_eq!(jvm["deviated_at"], "2021-03-04T02:36:00.250Z");
        assert_eq!(jvm["event_time"], "2021-03-04T02:36:00.000Z");
        assert_eq!(
            (&jvm["value"], &jvm["median"]),
            (&json!(12.0), &json!(40.0))
        );
        // The baseline's MAD is 0.3.
        let scale = jvm["scale"].as_f64().unwrap();
        assert!((scale - 0.3 * MAD_TO_SIGMA).abs() < 1e-9, "{scale}");
        let z = jvm["z"].as_f64().unwrap();
        assert!((z - 28.0 / scale).abs() < 1e-9, "{z}");
    }

    /// The evidence of `cpu_fault_evidence` as the method wrote it before the minimum
    /// deviation existed: the replayed experiments' evidence, which must not move.
    pub(crate) const CPU_FAULT_EVIDENCE: &str = r#"{"agreeing_series":2,"agreement_minutes":3,"episode_key":"component","family":"cpu","rule":"robust_z","series":[{"deviated_at":"2021-03-04T02:36:00.250Z","event_time":"2021-03-04T02:36:00.000Z","kpi_name":"JVM-Operating System_7779_JVM_JVM_CPULoad","median":40.0,"scale":0.44477999999999573,"value":12.0,"z":62.95247088448282},{"deviated_at":"2021-03-04T02:34:00.250Z","event_time":"2021-03-04T02:34:00.000Z","kpi_name":"OSLinux-CPU_CPU_CPUUserTime","median":40.0,"scale":0.44477999999999573,"value":95.0,"z":123.65663923737696}],"z_min":10.0}"#;

    #[test]
    fn without_a_min_deviation_the_evidence_is_the_one_written_before_it_byte_for_byte() {
        let fired = cpu_fault_evidence();
        assert_eq!(fired.evidence.to_string(), CPU_FAULT_EVIDENCE);
        assert_eq!(
            (fired.detected_at_ms, fired.component.as_deref()),
            (AFTER + 2 * MINUTE + 250, Some(TOMCAT))
        );
    }

    #[test]
    fn the_same_rows_give_the_same_detections() {
        let series = [
            (TOMCAT, USER_TIME),
            (TOMCAT, JVM_CPU),
            (MG, USER_TIME),
            (MG, JVM_CPU),
        ];
        let mut messages = baselines(&series);
        messages.extend(cpu_fault(TOMCAT, AFTER));
        messages.extend(cpu_fault(MG, AFTER + 2 * MINUTE));
        let first = feed(&mut RobustZ::new(&params()), &messages);
        assert_eq!(first.len(), 2);
        assert_eq!(feed(&mut RobustZ::new(&params()), &messages), first);
    }

    // The episode key.

    fn episode_key_of(changes: &[(&str, Option<Json>)]) -> EpisodeKey {
        match config_of(&section(changes)) {
            Ok(Some(DetectorConfig::RobustZ(read))) => read.episode_key,
            other => panic!("{changes:?}: expected robust_z, got {other:?}"),
        }
    }

    #[test]
    fn the_episode_key_is_read_and_means_component_when_left_out() {
        let written = |key: &str| episode_key_of(&[("episode_key", Some(json!(key)))]);
        assert_eq!(written("component"), EpisodeKey::Component);
        assert_eq!(written("component_family"), EpisodeKey::ComponentFamily);
        assert_eq!(episode_key_of(&[]), EpisodeKey::Component);
    }

    #[test]
    fn an_episode_key_of_another_value_is_refused_naming_the_key_and_both_values() {
        let values = [
            json!("component_familly"),
            json!("Component"),
            json!(1),
            json!(null),
        ];
        for value in values {
            let message = refused(&[("episode_key", Some(value.clone()))]);
            let expected =
                format!("episode_key = {value}: expected \"component\" or \"component_family\"");
            assert_eq!(message, expected);
        }
    }

    /// The test parameters with one agreeing series, grouped by `key`.
    fn keyed(key: EpisodeKey) -> RobustZParams {
        let mut params = params();
        params.agreeing_series = 1;
        params.episode_key = key;
        params
    }

    /// What a memory spike at AFTER, then a CPU spike `later`, open on Tomcat01 under `key`.
    fn memory_then_cpu(key: EpisodeKey, later: i64) -> Vec<(i64, Option<String>)> {
        let mut method = warmed_with(&keyed(key), &[(TOMCAT, USED_MEM), (TOMCAT, USER_TIME)]);
        let spikes = [
            metric(TOMCAT, USED_MEM, AFTER, SPIKE),
            metric(TOMCAT, USER_TIME, AFTER + later, SPIKE),
        ];
        fired(&mut method, &spikes)
    }

    #[test]
    fn under_component_a_second_family_inside_the_quiet_period_writes_nothing() {
        let opened = memory_then_cpu(EpisodeKey::Component, 5 * MINUTE);
        assert_eq!(opened, [tomcat_at(AFTER)]);
    }

    #[test]
    fn under_component_family_a_second_family_inside_the_quiet_period_writes_its_row() {
        let opened = memory_then_cpu(EpisodeKey::ComponentFamily, 5 * MINUTE);
        assert_eq!(opened, [tomcat_at(AFTER), tomcat_at(AFTER + 5 * MINUTE)]);
    }

    #[test]
    fn two_families_faulty_together_write_two_rows_under_component_family_only() {
        let together = 30 * SECOND;
        let opened = memory_then_cpu(EpisodeKey::ComponentFamily, together);
        assert_eq!(opened, [tomcat_at(AFTER), tomcat_at(AFTER + together)]);
        let opened = memory_then_cpu(EpisodeKey::Component, together);
        assert_eq!(opened, [tomcat_at(AFTER)]);
    }

    #[test]
    fn a_sustained_fault_in_one_family_is_one_row_under_both_keys() {
        for key in EpisodeKey::ALL {
            let mut params = params();
            params.episode_key = key;
            let mut method = warmed_with(&params, &[(TOMCAT, USER_TIME), (TOMCAT, JVM_CPU)]);
            let mut spikes = cpu_fault(TOMCAT, AFTER).to_vec();
            spikes.extend(cpu_fault(TOMCAT, AFTER + 5 * MINUTE));
            assert_eq!(fired(&mut method, &spikes), [tomcat_at(AFTER)], "{key:?}");
        }
    }

    #[test]
    fn z_evidence_names_its_rule_and_its_episode_key_beside_the_fields_it_had() {
        let evidence = cpu_fault_evidence().evidence;
        let keys: Vec<&String> = evidence.as_object().unwrap().keys().collect();
        let expected = [
            "agreeing_series",
            "agreement_minutes",
            "episode_key",
            "family",
            "rule",
            "series",
            "z_min",
        ];
        assert_eq!(keys, expected);
        assert_eq!(
            (&evidence["rule"], &evidence["episode_key"]),
            (&json!("robust_z"), &json!("component"))
        );
        let mut method = warmed_with(&keyed(EpisodeKey::ComponentFamily), &[(TOMCAT, USER_TIME)]);
        let fired = feed(&mut method, &[metric(TOMCAT, USER_TIME, AFTER, SPIKE)]);
        assert_eq!(fired[0].evidence["episode_key"], "component_family");
    }

    #[test]
    fn a_kpi_name_the_rise_rule_reads_is_not_fed_to_the_z_rule() {
        // The parameters refuse a suffix that is also an entry of `families`; built by hand,
        // the dispatch alone must still keep the name away from the z rule.
        const FS_CAPACITY: &str = "OSLinux-OSLinux_FILESYSTEM_-tomcat_FSCapacity";
        let mut params = keyed(EpisodeKey::ComponentFamily);
        assert!(params.families["disk_space"].contains(&"_FSCapacity".to_owned()));
        params.rise = vec![RiseParams {
            family: "disk_fill".into(),
            suffix: "_FSCapacity".into(),
            rise_min: 5.0,
            within_minutes: 5,
        }];
        let mut method = warmed_with(&params, &[(TOMCAT, FS_CAPACITY)]);
        let fired = feed(&mut method, &[metric(TOMCAT, FS_CAPACITY, AFTER, SPIKE)]);
        assert_eq!(fired.len(), 1);
        assert_eq!(fired[0].evidence["rule"], "rise");
        assert!(method.components.is_empty(), "{:?}", method.components);
    }
}
