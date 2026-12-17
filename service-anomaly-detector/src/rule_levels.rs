//! The rule table of the `robust_z` method and its levels (`.claude/decisions/architecture.md`,
//! 2026-12-16, "The detector becomes a rule table per component type, its levels fitted on the
//! normal period of the train days"): the rules an on-duty engineer would write, per source and
//! component type, each compared with a level of its series fitted offline on the normal period
//! of the train days. The contract is the docstring of `pipelines/src/steps/fit_rule_levels.py`
//! (`rule_level.v1`); its reference implementation is `pipelines/src/ml/rule_features.py`, and
//! the parity test of `rule_readings.rs` holds this crate to it.
//!
//! This module holds what is fixed: the rule table (`RULES`, its one definition in the crate),
//! the `[detector.rule_levels]` table of an experiment, and the levels of a normal state
//! version of kind `KIND`, read by the consumer at the start of a run (`store.rs`). The
//! readings and the decisions are `rule_readings.rs`.
//!
//! - `[detector.rule_levels]`: `normal_state`, the version id; `rules`, the rules enabled, by
//!   name, explicit (an experiment replays the same version with and without some of them);
//!   `hold_readings`, the readings a value rule must hold; `rise_within_minutes`, the window of
//!   a rise; `min_calls`, `pairing_minutes`, `min_tier_spans` and `tiers`, the parameters of
//!   the trace readings. Every key is required: the levels were fitted with given values, and
//!   the experiment says which. An unknown key, a missing one or a value of another form is an
//!   error of the run.
//! - `[detector.rule_levels.floors]`, optional: by rule name, a number, the floor
//!   of that rule (`.claude/decisions/architecture.md`, 2026-12-17, "The memory rise gets a
//!   floor, IG gets a user-CPU rule with one level per type, and the fit leaves out listed
//!   abnormal windows"). A rule with a floor decides against the larger of its series' level and
//!   its floor; an alert-design choice, never fitted. A floor of a rule the table does not hold,
//!   of a rule firing below its level, of a rule the experiment does not enable, or that is not
//!   a number is an error of the run. Without the table, no rule has a floor.
//! - `[detector.rule_levels.static_levels]`, optional (`.claude/decisions/architecture.md`,
//!   2026-12-17, "The detector gets one last pass (`rule-levels-v4`)..."): by rule name, a
//!   number at or above 0, the level of every series of a rule the table marks not `fitted`
//!   (`tier_share_low`), compared in the rule's direction and held as any value rule. A static
//!   level of a rule the table does not hold, of a fitted rule, of a rule not enabled, or that
//!   is not a number at or above 0 is an error of the run, and so is a rule enabled that is not
//!   fitted and has none.
//! - `restart_silence_minutes`, optional: a whole number, at least 1, only beside a rule
//!   enabled that the table marks `silent_after_restart` (`memory_rise`, `nonheap_rise`); the
//!   decisions of such a rule are dropped for that long after a restart of their component
//!   (`restart_silence.rs`). Without the key, nothing is dropped.
//! - A normal state row is `rule_level.v1`: `{"rule", "level", "quantile", "points"}`, every
//!   field required, none other. Its `rule` must be the rule the table assigns to its series
//!   (`rule_of_series`), whether or not the experiment enables it. A version that is missing,
//!   of another kind, holding a row of another payload kind or shape, or holding no row of a
//!   fitted rule enabled is an error of the run, never a default. A row of a rule that is not
//!   fitted is checked, then left out: it is never read. A series of a fitted rule without a
//!   row decides nothing.
//!
//! Nothing here reads the wall clock or does I/O; the maps are ordered.

use std::collections::BTreeMap;

use serde::Deserialize;
use serde_json::Value as Json;

use crate::rise::RiseParams;
use crate::robust_z::{ParamsError, count, name, present};
use crate::tier_share::tiers;

/// The kind of a normal state version of rule levels: the fit step's `KIND`, held equal by
/// `tests/contract.rs`.
pub const KIND: &str = "rule_level";
/// The payload kind of its rows: the fit step's `PAYLOAD_KIND`, held equal by
/// `tests/contract.rs`.
pub const PAYLOAD_KIND: &str = "rule_level.v1";
/// The series of the trace readings, as the normal state keys them.
pub const INBOUND_GAP: &str = "trace:inbound_gap";
pub const TIER_SHARE: &str = "trace:tier_share";
/// Every component type of the dataset that the rules read.
const ALL_TYPES: &[&str] = &["IG", "MG", "Mysql", "Redis", "Tomcat", "apache"];
/// Every type but IG, whose user CPU is read in place of its total CPU.
const NOT_IG_TYPES: &[&str] = &["MG", "Mysql", "Redis", "Tomcat", "apache"];
const IG_TYPES: &[&str] = &["IG"];
const JVM_TYPES: &[&str] = &["IG", "MG"];
const TRACE_TYPES: &[&str] = &["MG", "Tomcat"];

/// The name of a rule of the table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RuleName {
    CpuHigh,
    JvmCpuHigh,
    InboundGapHigh,
    TierShareLow,
    MemoryRise,
    NonheapRise,
    UserCpuHigh,
}

/// What a rule compares with its level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Statistic {
    /// The reading itself.
    Value,
    /// The reading minus the lowest reading of its series in the window before it.
    Rise,
}

/// On which side of its level a statistic holds, the level included.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    Above,
    Below,
}

/// What a rule reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reads {
    /// The container metrics whose KPI name ends with this suffix; a series is a KPI name.
    Kpi(&'static str),
    /// The trace reading of this series name.
    Trace(&'static str),
}

/// One rule of the table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rule {
    pub name: RuleName,
    /// The family of its decisions, the key of their episodes with the component.
    pub family: &'static str,
    pub reads: Reads,
    /// The component types it reads (`component_type`).
    pub types: &'static [&'static str],
    pub statistic: Statistic,
    pub direction: Direction,
    /// False for a rule whose level is the experiment's static level, never fitted: one level
    /// for every series (`[detector.rule_levels.static_levels]`), no row of the normal state.
    pub fitted: bool,
    /// Its decisions are dropped for a while after a restart of their component
    /// (`restart_silence_minutes`, `restart_silence.rs`).
    pub silent_after_restart: bool,
}

/// The rule table: its one definition in the crate, held equal to the fixture's by the parity
/// test (`rule_readings.rs`).
pub const RULES: [Rule; 7] = [
    Rule {
        name: RuleName::CpuHigh,
        family: "cpu",
        reads: Reads::Kpi("CPU_CPU_CPUCpuUtil"),
        types: NOT_IG_TYPES,
        statistic: Statistic::Value,
        direction: Direction::Above,
        fitted: true,
        silent_after_restart: false,
    },
    Rule {
        name: RuleName::JvmCpuHigh,
        family: "cpu",
        reads: Reads::Kpi("JVM_JVM_CPULoad"),
        types: JVM_TYPES,
        statistic: Statistic::Value,
        direction: Direction::Above,
        fitted: true,
        silent_after_restart: false,
    },
    Rule {
        name: RuleName::InboundGapHigh,
        family: "network",
        reads: Reads::Trace(INBOUND_GAP),
        types: TRACE_TYPES,
        statistic: Statistic::Value,
        direction: Direction::Above,
        fitted: true,
        silent_after_restart: false,
    },
    // A static level: MG02's fitted level was 0 and hid an incident (2026-12-17,
    // `rule-levels-v4`).
    Rule {
        name: RuleName::TierShareLow,
        family: "network",
        reads: Reads::Trace(TIER_SHARE),
        types: TRACE_TYPES,
        statistic: Statistic::Value,
        direction: Direction::Below,
        fitted: false,
        silent_after_restart: false,
    },
    Rule {
        name: RuleName::MemoryRise,
        family: "memory",
        reads: Reads::Kpi("MEMORY_MEMORY_NoCacheMemPerc"),
        types: ALL_TYPES,
        statistic: Statistic::Rise,
        direction: Direction::Above,
        fitted: true,
        silent_after_restart: true,
    },
    Rule {
        name: RuleName::NonheapRise,
        family: "memory",
        reads: Reads::Kpi("JVM_Memory_NoHeapMemoryUsed"),
        types: JVM_TYPES,
        statistic: Statistic::Rise,
        direction: Direction::Above,
        fitted: true,
        silent_after_restart: true,
    },
    // On IG in place of `cpu_high`: total CPU also counts disk waits (2026-12-17). Its level is
    // fitted once for the type, a concern of the fit only: the row of each IG holds it.
    Rule {
        name: RuleName::UserCpuHigh,
        family: "cpu",
        reads: Reads::Kpi("CPU_CPU_CPUUserTime"),
        types: IG_TYPES,
        statistic: Statistic::Value,
        direction: Direction::Above,
        fitted: true,
        silent_after_restart: false,
    },
];

impl RuleName {
    /// Its name in the experiment, the normal state and the evidence.
    pub fn name(self) -> &'static str {
        match self {
            RuleName::CpuHigh => "cpu_high",
            RuleName::JvmCpuHigh => "jvm_cpu_high",
            RuleName::InboundGapHigh => "inbound_gap_high",
            RuleName::TierShareLow => "tier_share_low",
            RuleName::MemoryRise => "memory_rise",
            RuleName::NonheapRise => "nonheap_rise",
            RuleName::UserCpuHigh => "user_cpu_high",
        }
    }

    /// The rule of `name`, None for a name the table does not hold.
    pub fn of(name: &str) -> Option<RuleName> {
        RULES
            .iter()
            .map(|rule| rule.name)
            .find(|rule| rule.name() == name)
    }

    /// Its row of the table.
    pub fn rule(self) -> &'static Rule {
        // Every name has its row: `the_table_holds_each_rule_once_in_the_order_of_its_names`.
        RULES
            .iter()
            .find(|rule| rule.name == self)
            .unwrap_or(&RULES[0])
    }

    /// The names of the table, for a refusal.
    fn accepted() -> String {
        RULES.map(|rule| rule.name.name()).join(", ")
    }
}

impl Statistic {
    pub fn name(self) -> &'static str {
        match self {
            Statistic::Value => "value",
            Statistic::Rise => "rise",
        }
    }
}

impl Direction {
    pub fn name(self) -> &'static str {
        match self {
            Direction::Above => "above",
            Direction::Below => "below",
        }
    }

    /// Whether `statistic` is on this side of `level`, the level included.
    pub fn holds(self, statistic: f64, level: f64) -> bool {
        match self {
            Direction::Above => statistic >= level,
            Direction::Below => statistic <= level,
        }
    }
}

impl Rule {
    /// Its series name in the contract: the KPI name suffix, or the trace series.
    pub fn series(&self) -> &'static str {
        match self.reads {
            Reads::Kpi(suffix) | Reads::Trace(suffix) => suffix,
        }
    }

    /// Whether it reads the components of `cmdb_id`'s type.
    pub fn reads_component(&self, cmdb_id: &str) -> bool {
        self.types.contains(&component_type(cmdb_id))
    }

    /// Whether it reads the series `series` (a KPI name, or a trace series).
    fn reads_series(&self, series: &str) -> bool {
        match self.reads {
            Reads::Kpi(suffix) => series.ends_with(suffix),
            Reads::Trace(name) => series == name,
        }
    }
}

/// The type of a component: its `cmdb_id` without its trailing ASCII digits.
pub fn component_type(cmdb_id: &str) -> &str {
    cmdb_id.trim_end_matches(|character: char| character.is_ascii_digit())
}

/// The rule of the table that reads the series `series` of `component`; None when no rule does.
pub fn rule_of_series(component: &str, series: &str) -> Option<&'static Rule> {
    RULES
        .iter()
        .find(|rule| rule.reads_component(component) && rule.reads_series(series))
}

/// The `[detector.rule_levels]` table of a `robust_z` experiment.
#[derive(Clone, Debug, PartialEq)]
pub struct RuleLevelsParams {
    /// The normal state version of kind `KIND` holding the levels; not empty.
    pub normal_state: String,
    /// The rules enabled, as listed; none twice, at least one.
    pub rules: Vec<RuleName>,
    /// The readings of its series, the latest included, a value rule must hold; at least 1.
    pub hold_readings: u32,
    /// The window of a rise, in minutes; at least 1.
    pub rise_within_minutes: u32,
    /// Calls of a component in a minute for its inbound gap to be a reading; at least 1.
    pub min_calls: u32,
    /// How long a span waits for its pair, in replay minutes; at least 1.
    pub pairing_minutes: u32,
    /// Server spans of a tier in a minute for its shares to be readings; at least 1.
    pub min_tier_spans: u32,
    /// Tier name to its components, two at least, none in two tiers, each of a type the tier
    /// share reads.
    pub tiers: BTreeMap<String, Vec<String>>,
    /// The floor of a rule enabled that fires above its level, by rule; empty without the table.
    pub floors: BTreeMap<RuleName, f64>,
    /// The level of every series of each rule enabled whose level is not fitted, by rule: one
    /// for each such rule, none of another.
    pub static_levels: BTreeMap<RuleName, f64>,
    /// How long, in minutes, a decision of a rule silenced after a restart is dropped after a
    /// restart of its component; None for no silence. At least 1, and only beside such a rule.
    pub restart_silence_minutes: Option<u32>,
}

/// The table as written, every value checked by `TryFrom` so that a refusal names its key.
#[derive(Deserialize)]
#[serde(
    deny_unknown_fields,
    expecting = "rule_levels as a table of normal_state, rules, hold_readings, \
                 rise_within_minutes, min_calls, pairing_minutes, min_tier_spans, tiers and, \
                 optionally, floors, static_levels and restart_silence_minutes"
)]
pub(crate) struct RawRuleLevels {
    normal_state: Json,
    rules: Json,
    hold_readings: Json,
    rise_within_minutes: Json,
    min_calls: Json,
    pairing_minutes: Json,
    min_tier_spans: Json,
    tiers: Json,
    floors: Option<Json>,
    #[serde(default, deserialize_with = "present")]
    static_levels: Option<Json>,
    #[serde(default, deserialize_with = "present")]
    restart_silence_minutes: Option<Json>,
}

impl TryFrom<RawRuleLevels> for RuleLevelsParams {
    type Error = ParamsError;

    fn try_from(raw: RawRuleLevels) -> Result<Self, ParamsError> {
        let rules = rule_names(&raw.rules)?;
        let params = Self {
            normal_state: name(&raw.normal_state, "rule_levels.normal_state")?,
            floors: floors(raw.floors.as_ref(), &rules)?,
            static_levels: static_levels(raw.static_levels.as_ref(), &rules)?,
            restart_silence_minutes: restart_silence(raw.restart_silence_minutes.as_ref(), &rules)?,
            rules,
            hold_readings: count(&raw.hold_readings, "rule_levels.hold_readings", 1)?,
            rise_within_minutes: count(
                &raw.rise_within_minutes,
                "rule_levels.rise_within_minutes",
                1,
            )?,
            min_calls: count(&raw.min_calls, "rule_levels.min_calls", 1)?,
            pairing_minutes: count(&raw.pairing_minutes, "rule_levels.pairing_minutes", 1)?,
            min_tier_spans: count(&raw.min_tier_spans, "rule_levels.min_tier_spans", 1)?,
            tiers: tiers(&raw.tiers, "rule_levels.tiers")?,
        };
        params.check_tier_types()?;
        params.check_static_levels()?;
        Ok(params)
    }
}

/// The rules listed: a non-empty list of names of the table, none twice.
fn rule_names(value: &Json) -> Result<Vec<RuleName>, ParamsError> {
    let names = value
        .as_array()
        .filter(|names| !names.is_empty())
        .ok_or_else(|| ParamsError::RuleLevelsRules {
            found: value.to_string(),
            accepted: RuleName::accepted(),
        })?;
    let mut rules: Vec<RuleName> = Vec::new();
    for listed in names {
        let rule = listed.as_str().and_then(RuleName::of).ok_or_else(|| {
            ParamsError::RuleLevelsUnknownRule {
                found: listed.to_string(),
                accepted: RuleName::accepted(),
            }
        })?;
        if rules.contains(&rule) {
            return Err(ParamsError::RuleLevelsRuleTwice(rule.name()));
        }
        rules.push(rule);
    }
    Ok(rules)
}

/// The floors written, none without the table: each of a rule of the table firing above its
/// level and enabled, a number. JSON holds no NaN nor infinity (the replayer refuses them in an
/// experiment file, serde_json in a message): a number read is finite.
pub(crate) fn floors(
    value: Option<&Json>,
    enabled: &[RuleName],
) -> Result<BTreeMap<RuleName, f64>, ParamsError> {
    let Some(value) = value else {
        return Ok(BTreeMap::new());
    };
    let table = value
        .as_object()
        .ok_or_else(|| ParamsError::RuleLevelsFloorsForm(value.to_string()))?;
    table
        .iter()
        .map(|(name, floor)| {
            let rule = floor_rule(name, enabled)?;
            let floor = floor.as_f64().ok_or_else(|| ParamsError::RuleLevelsFloor {
                rule: rule.name(),
                found: floor.to_string(),
            })?;
            Ok((rule, floor))
        })
        .collect()
}

/// The rule of the floor named `name`: a rule of the table firing above its level, enabled.
fn floor_rule(name: &str, enabled: &[RuleName]) -> Result<RuleName, ParamsError> {
    let rule = RuleName::of(name)
        .filter(|rule| rule.rule().direction == Direction::Above)
        .ok_or_else(|| ParamsError::RuleLevelsFloorRule {
            found: Json::from(name).to_string(),
            accepted: RULES
                .iter()
                .filter(|rule| rule.direction == Direction::Above)
                .map(|rule| rule.name.name())
                .collect::<Vec<_>>()
                .join(", "),
        })?;
    if enabled.contains(&rule) {
        Ok(rule)
    } else {
        Err(ParamsError::RuleLevelsFloorNotEnabled(rule.name()))
    }
}

/// The static levels written, none without the table: each of a rule of the table whose level
/// is not fitted, enabled, a number at or above 0. A number read from JSON is finite (`floors`).
pub(crate) fn static_levels(
    value: Option<&Json>,
    enabled: &[RuleName],
) -> Result<BTreeMap<RuleName, f64>, ParamsError> {
    let Some(value) = value else {
        return Ok(BTreeMap::new());
    };
    let table = value
        .as_object()
        .ok_or_else(|| ParamsError::RuleLevelsStaticLevelsForm(value.to_string()))?;
    table
        .iter()
        .map(|(name, level)| {
            let rule = static_rule(name, enabled)?;
            let level = level
                .as_f64()
                .filter(|level| *level >= 0.0)
                .ok_or_else(|| ParamsError::RuleLevelsStaticLevel {
                    rule: rule.name(),
                    found: level.to_string(),
                })?;
            Ok((rule, level))
        })
        .collect()
}

/// The names of the rules of the table that match `keep`, for a refusal.
fn names_where(keep: impl Fn(&Rule) -> bool) -> String {
    let names: Vec<&str> = RULES
        .iter()
        .filter(|rule| keep(rule))
        .map(|rule| rule.name.name())
        .collect();
    names.join(", ")
}

/// The rule of the static level named `name`: a rule of the table whose level is not fitted,
/// enabled.
fn static_rule(name: &str, enabled: &[RuleName]) -> Result<RuleName, ParamsError> {
    let rule = RuleName::of(name)
        .filter(|rule| !rule.rule().fitted)
        .ok_or_else(|| ParamsError::RuleLevelsStaticLevelRule {
            found: Json::from(name).to_string(),
            accepted: names_where(|rule| !rule.fitted),
        })?;
    if enabled.contains(&rule) {
        Ok(rule)
    } else {
        Err(ParamsError::RuleLevelsStaticLevelNotEnabled(rule.name()))
    }
}

/// The restart silence written, None without the key: a whole number of minutes, at least 1,
/// beside a rule enabled that is silenced after a restart.
pub(crate) fn restart_silence(
    value: Option<&Json>,
    enabled: &[RuleName],
) -> Result<Option<u32>, ParamsError> {
    let Some(value) = value else {
        return Ok(None);
    };
    let minutes = count(value, "rule_levels.restart_silence_minutes", 1)?;
    if enabled.iter().any(|rule| rule.rule().silent_after_restart) {
        Ok(Some(minutes))
    } else {
        Err(ParamsError::RuleLevelsSilenceUnused {
            found: minutes,
            accepted: names_where(|rule| rule.silent_after_restart),
        })
    }
}

impl RuleLevelsParams {
    /// The level `rule` decides against: its series' fitted `level`, or its floor when larger.
    pub(crate) fn threshold(&self, rule: RuleName, level: f64) -> f64 {
        self.floors
            .get(&rule)
            .map_or(level, |floor| level.max(*floor))
    }

    /// Every rule enabled whose level is not fitted has a static level: it has no other.
    fn check_static_levels(&self) -> Result<(), ParamsError> {
        match self
            .rules
            .iter()
            .find(|rule| !rule.rule().fitted && !self.static_levels.contains_key(rule))
        {
            None => Ok(()),
            Some(rule) => Err(ParamsError::RuleLevelsNoStaticLevel(rule.name())),
        }
    }

    /// The rules enabled whose levels are fitted: those the normal state must hold.
    pub(crate) fn fitted_rules(&self) -> Vec<RuleName> {
        let fitted = self.rules.iter().filter(|rule| rule.rule().fitted);
        fitted.copied().collect()
    }

    /// Every member of a tier is of a type the tier share reads: its readings and its levels
    /// are those of such components only.
    fn check_tier_types(&self) -> Result<(), ParamsError> {
        let tier_share = RuleName::TierShareLow.rule();
        let listed = self
            .tiers
            .iter()
            .flat_map(|(tier, members)| members.iter().map(move |member| (tier, member)));
        match listed
            .into_iter()
            .find(|(_, member)| !tier_share.reads_component(member))
        {
            None => Ok(()),
            Some((tier, member)) => Err(ParamsError::RuleLevelsTierType {
                tier: tier.clone(),
                component: member.clone(),
                types: tier_share.types.join(", "),
            }),
        }
    }

    /// The rules enabled beside the z families and the rise rules: a rule's family is none of
    /// theirs, so that a detection's family says which rule decided it (the network rules may
    /// share one, as they do with each other), and its KPI name suffix overlaps none of their
    /// entries and suffixes, so that a KPI name is read by one rule only.
    pub(crate) fn check_against(
        &self,
        families: &BTreeMap<String, Vec<String>>,
        rise: &[RiseParams],
    ) -> Result<(), ParamsError> {
        self.rules.iter().try_for_each(|rule| {
            let rule = rule.rule();
            check_family(rule, families, rise)?;
            match rule.reads {
                Reads::Kpi(suffix) => check_suffix(rule, suffix, families, rise),
                Reads::Trace(_) => Ok(()),
            }
        })
    }
}

fn check_family(
    rule: &Rule,
    families: &BTreeMap<String, Vec<String>>,
    rise: &[RiseParams],
) -> Result<(), ParamsError> {
    let owner = if families.contains_key(rule.family) {
        "the name of a family of families"
    } else if rise.iter().any(|rise| rise.family == rule.family) {
        "the family of a rise rule"
    } else {
        return Ok(());
    };
    Err(ParamsError::RuleLevelsFamilyTaken {
        rule: rule.name.name(),
        family: rule.family,
        owner,
    })
}

fn check_suffix(
    rule: &Rule,
    suffix: &str,
    families: &BTreeMap<String, Vec<String>>,
    rise: &[RiseParams],
) -> Result<(), ParamsError> {
    let overlaps = |other: &str| other.ends_with(suffix) || suffix.ends_with(other);
    let entries = families
        .iter()
        .flat_map(|(family, entries)| entries.iter().map(move |entry| (family, entry)))
        .find(|(_, entry)| overlaps(entry))
        .map(|(family, entry)| (format!("entry {entry} of family {family}")));
    let suffixes = rise.iter().find(|rise| overlaps(&rise.suffix)).map(|rise| {
        format!(
            "suffix {} of the rise rule of family {}",
            rise.suffix, rise.family
        )
    });
    match entries.or(suffixes) {
        None => Ok(()),
        Some(other) => Err(ParamsError::RuleLevelsOverlap {
            rule: rule.name.name(),
            suffix: suffix.to_owned(),
            other,
        }),
    }
}

/// What a run must read before its first row: the version, and the rules it enables.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuleLevelsRequest {
    pub version: String,
    pub rules: Vec<RuleName>,
}

/// The level of one series, with the provenance its evidence names.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Level {
    pub rule: RuleName,
    pub level: f64,
    /// The quantile of the normal period the level is.
    pub quantile: f64,
}

/// The levels of the rules enabled, by (component, series).
pub type LevelTable = BTreeMap<(String, String), Level>;

/// The payload of a row of kind `PAYLOAD_KIND`: the one struct for that kind.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RuleLevelV1 {
    rule: String,
    level: f64,
    quantile: f64,
    #[expect(
        dead_code,
        reason = "part of the kind; the rules read the level and quantile"
    )]
    points: u64,
}

/// The level of the row of series `series` of `component`, of kind `payload_kind`, or why it
/// is not one: a kind other than `PAYLOAD_KIND`, a payload that is not one, or a `rule` other
/// than the one the table assigns to the series. serde_json refuses a number out of the range of
/// an f64 and JSON has no NaN: a level read is finite.
pub fn level_of(
    (component, series): (&str, &str),
    payload_kind: &str,
    payload: &str,
) -> Result<Level, String> {
    if payload_kind != PAYLOAD_KIND {
        return Err(format!(
            "payload_kind {payload_kind}, expected {PAYLOAD_KIND}"
        ));
    }
    let read: RuleLevelV1 = serde_json::from_str(payload)
        .map_err(|error| format!("the payload is not a {PAYLOAD_KIND}: {error}"))?;
    let assigned = rule_of_series(component, series);
    match assigned.filter(|rule| rule.name.name() == read.rule) {
        Some(rule) => Ok(Level {
            rule: rule.name,
            level: read.level,
            quantile: read.quantile,
        }),
        None => Err(match assigned {
            Some(rule) => format!(
                "rule = {}: expected {}, the rule the table assigns to this series",
                read.rule,
                rule.name.name()
            ),
            None => format!(
                "rule = {}: the table assigns no rule to this series of a component of type \
                 {}; expected a row of a series a rule reads",
                read.rule,
                component_type(component)
            ),
        }),
    }
}

/// The levels of the fitted rules `enabled` among `rows`, the rows of one version; the first
/// fitted rule enabled of which `rows` hold no level is refused. A row of a rule whose level is
/// not fitted is left out: its level is the experiment's static level.
pub fn levels_of(
    rows: impl IntoIterator<Item = ((String, String), Level)>,
    enabled: &[RuleName],
) -> Result<LevelTable, RuleName> {
    let fitted: Vec<RuleName> = enabled
        .iter()
        .copied()
        .filter(|rule| rule.rule().fitted)
        .collect();
    let table: LevelTable = rows
        .into_iter()
        .filter(|(_, level)| fitted.contains(&level.rule))
        .collect();
    match fitted
        .iter()
        .find(|rule| !table.values().any(|level| level.rule == **rule))
    {
        Some(missing) => Err(*missing),
        None => Ok(table),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    use crate::detector::DetectorConfig;
    use crate::robust_z::tests::{config_of, refused, section};

    pub(crate) const VERSION: &str = "rule-levels-test-v1";
    pub(crate) const CPU_UTIL: &str = "OSLinux-CPU_CPU_CPUCpuUtil";
    pub(crate) const USER_CPU: &str = "OSLinux-CPU_CPU_CPUUserTime";
    pub(crate) const NOCACHE: &str = "OSLinux-OSLinux_MEMORY_MEMORY_NoCacheMemPerc";
    pub(crate) const JVM_CPU: &str = "JVM-Operating System_7779_JVM_JVM_CPULoad";
    pub(crate) const NONHEAP: &str = "JVM-Memory_7778_JVM_Memory_NoHeapMemoryUsed";

    /// The table as the experiments of the decision write it, every rule enabled.
    pub(crate) fn rule_levels_table() -> Json {
        json!({
            "normal_state": VERSION,
            "rules": ["cpu_high", "jvm_cpu_high", "inbound_gap_high", "tier_share_low",
                      "memory_rise", "nonheap_rise", "user_cpu_high"],
            "hold_readings": 3, "rise_within_minutes": 5, "min_calls": 10,
            "pairing_minutes": 10, "min_tier_spans": 20,
            "tiers": {"MG": ["MG01", "MG02"],
                      "Tomcat": ["Tomcat01", "Tomcat02", "Tomcat03", "Tomcat04"]},
            "static_levels": {"tier_share_low": 0.05},
        })
    }

    pub(crate) fn rule_levels_params() -> RuleLevelsParams {
        RuleLevelsParams {
            normal_state: VERSION.into(),
            rules: RULES.map(|rule| rule.name).to_vec(),
            hold_readings: 3,
            rise_within_minutes: 5,
            min_calls: 10,
            pairing_minutes: 10,
            min_tier_spans: 20,
            tiers: BTreeMap::from([
                ("MG".to_owned(), vec!["MG01".to_owned(), "MG02".to_owned()]),
                (
                    "Tomcat".to_owned(),
                    ["Tomcat01", "Tomcat02", "Tomcat03", "Tomcat04"]
                        .map(String::from)
                        .to_vec(),
                ),
            ]),
            floors: BTreeMap::new(),
            static_levels: BTreeMap::from([(RuleName::TierShareLow, 0.05)]),
            restart_silence_minutes: None,
        }
    }

    /// The test section with no z family and `table` as its rule_levels table.
    pub(crate) fn with_rule_levels(table: Json) -> Json {
        section(&[("families", Some(json!({}))), ("rule_levels", Some(table))])
    }

    fn with_key(key: &str, value: Option<Json>) -> Json {
        let mut table = rule_levels_table();
        match value {
            Some(value) => table[key] = value,
            None => drop(table.as_object_mut().unwrap().remove(key)),
        }
        with_rule_levels(table)
    }

    fn read(section: &Json) -> Option<RuleLevelsParams> {
        match config_of(section) {
            Ok(Some(DetectorConfig::RobustZ(read))) => read.rule_levels,
            other => panic!("{section}: expected robust_z, got {other:?}"),
        }
    }

    fn refusal(section: &Json) -> String {
        match config_of(section) {
            Err(crate::detector::ConfigError::Invalid(message)) => message,
            other => panic!("{section}: expected Invalid, got {other:?}"),
        }
    }

    // The table of rules.

    #[test]
    fn the_table_holds_each_rule_once_in_the_order_of_its_names() {
        let names: Vec<&str> = RULES.iter().map(|rule| rule.name.name()).collect();
        let expected = [
            "cpu_high",
            "jvm_cpu_high",
            "inbound_gap_high",
            "tier_share_low",
            "memory_rise",
            "nonheap_rise",
            "user_cpu_high",
        ];
        assert_eq!(names, expected);
        for rule in RULES {
            assert_eq!(RuleName::of(rule.name.name()), Some(rule.name));
            assert_eq!(rule.name.rule(), &rule);
        }
        assert_eq!(RuleName::of("cpu_hgh"), None);
    }

    #[test]
    fn no_kpi_suffix_of_the_table_ends_with_another() {
        let suffixes: Vec<&str> = RULES
            .iter()
            .filter_map(|rule| match rule.reads {
                Reads::Kpi(suffix) => Some(suffix),
                Reads::Trace(_) => None,
            })
            .collect();
        let pairs = (0..suffixes.len())
            .flat_map(|first| (first + 1..suffixes.len()).map(move |second| (first, second)));
        for (first, second) in pairs {
            let (suffix, other) = (suffixes[first], suffixes[second]);
            let overlap = suffix.ends_with(other) || other.ends_with(suffix);
            assert!(!overlap, "{suffix} {other}");
        }
    }

    #[test]
    fn a_component_s_type_is_its_cmdb_id_without_its_trailing_digits() {
        let types = [
            "Tomcat01",
            "apache02",
            "IG01",
            "MG2",
            "Redis",
            "docker2A1",
            "7",
        ]
        .map(component_type);
        assert_eq!(
            types,
            ["Tomcat", "apache", "IG", "MG", "Redis", "docker2A", ""]
        );
    }

    #[test]
    fn a_series_is_assigned_the_rule_that_reads_its_name_on_its_component_s_type() {
        let assigned = |component: &str, series: &str| {
            rule_of_series(component, series).map(|rule| rule.name.name())
        };
        assert_eq!(assigned("Mysql01", CPU_UTIL), Some("cpu_high"));
        assert_eq!(
            assigned("IG01", CPU_UTIL),
            None,
            "user CPU in its place on IG"
        );
        assert_eq!(assigned("IG02", USER_CPU), Some("user_cpu_high"));
        assert_eq!(assigned("Tomcat01", USER_CPU), None, "IG only");
        assert_eq!(assigned("IG02", JVM_CPU), Some("jvm_cpu_high"));
        assert_eq!(assigned("Tomcat01", JVM_CPU), None, "IG and MG only");
        assert_eq!(assigned("MG01", INBOUND_GAP), Some("inbound_gap_high"));
        assert_eq!(assigned("Tomcat04", TIER_SHARE), Some("tier_share_low"));
        assert_eq!(assigned("IG01", TIER_SHARE), None, "MG and Tomcat only");
        assert_eq!(
            assigned("MG01", "trace:inbound_gap_x"),
            None,
            "a trace series is exact"
        );
        assert_eq!(assigned("apache01", NOCACHE), Some("memory_rise"));
        assert_eq!(assigned("MG02", NONHEAP), Some("nonheap_rise"));
        assert_eq!(
            assigned("dockerA1", CPU_UTIL),
            None,
            "not a type of the rules"
        );
        assert_eq!(assigned("Tomcat01", "OSLinux-CPU_CPU_CPUCpuUtil_x"), None);
    }

    #[test]
    fn a_direction_holds_at_its_level_and_on_its_side_only() {
        assert!(Direction::Above.holds(80.0, 80.0) && Direction::Above.holds(80.1, 80.0));
        assert!(!Direction::Above.holds(80.0_f64.next_down(), 80.0));
        assert!(Direction::Below.holds(0.1, 0.1) && Direction::Below.holds(0.0, 0.1));
        assert!(!Direction::Below.holds(0.1_f64.next_up(), 0.1));
    }

    // The table of the experiment.

    #[test]
    fn the_rule_levels_table_is_read_with_its_values_and_is_optional() {
        assert_eq!(
            read(&with_rule_levels(rule_levels_table())),
            Some(rule_levels_params())
        );
        assert_eq!(read(&section(&[])), None);
    }

    #[test]
    fn the_rules_are_read_as_listed() {
        let listed = json!(["memory_rise", "tier_share_low", "cpu_high"]);
        let read = read(&with_key("rules", Some(listed))).unwrap();
        assert_eq!(
            read.rules,
            [
                RuleName::MemoryRise,
                RuleName::TierShareLow,
                RuleName::CpuHigh
            ]
        );
    }

    #[test]
    fn each_invalid_value_is_refused_naming_its_key() {
        let invalid = [
            ("normal_state", vec![json!(""), json!(3), json!(null)]),
            ("hold_readings", vec![json!(0), json!(1.5), json!("3")]),
            ("rise_within_minutes", vec![json!(0), json!(-5)]),
            ("min_calls", vec![json!(0), json!(null)]),
            ("pairing_minutes", vec![json!(0), json!(4_294_967_296_u64)]),
            ("min_tier_spans", vec![json!(0), json!("20")]),
            ("rules", vec![json!([]), json!("cpu_high"), json!(null)]),
            ("tiers", vec![json!(["MG01", "MG02"])]),
        ];
        let cases = invalid
            .into_iter()
            .flat_map(|(key, values)| values.into_iter().map(move |value| (key, value)));
        for (key, value) in cases {
            let message = refusal(&with_key(key, Some(value.clone())));
            let expected = format!("rule_levels.{key} = {value}: expected");
            assert!(message.starts_with(&expected), "{message}");
        }
    }

    #[test]
    fn the_lowest_values_allowed_are_accepted() {
        let mut table = rule_levels_table();
        for key in [
            "hold_readings",
            "rise_within_minutes",
            "min_calls",
            "pairing_minutes",
            "min_tier_spans",
        ] {
            table[key] = json!(1);
        }
        let read = read(&with_rule_levels(table)).unwrap();
        let values = (
            read.hold_readings,
            read.rise_within_minutes,
            read.min_calls,
            read.pairing_minutes,
            read.min_tier_spans,
        );
        assert_eq!(values, (1, 1, 1, 1, 1));
    }

    #[test]
    fn a_rule_not_in_the_table_or_listed_twice_is_refused_naming_it() {
        let message = refusal(&with_key("rules", Some(json!(["cpu_high", "cpu_hihg"]))));
        assert_eq!(
            message,
            "rule_levels.rules names \"cpu_hihg\": expected one of cpu_high, jvm_cpu_high, \
             inbound_gap_high, tier_share_low, memory_rise, nonheap_rise, user_cpu_high"
        );
        let message = refusal(&with_key("rules", Some(json!(["cpu_high", 3]))));
        assert!(
            message.starts_with("rule_levels.rules names 3: expected one of"),
            "{message}"
        );
        let message = refusal(&with_key(
            "rules",
            Some(json!(["memory_rise", "memory_rise"])),
        ));
        assert_eq!(
            message,
            "rule_levels.rules names memory_rise twice: expected each rule once"
        );
    }

    #[test]
    fn an_unknown_or_missing_key_or_a_table_of_another_form_is_refused() {
        let message = refusal(&with_key("hold_reading", Some(json!(3))));
        assert!(
            message.contains("unknown field `hold_reading`"),
            "{message}"
        );
        for key in [
            "normal_state",
            "rules",
            "hold_readings",
            "rise_within_minutes",
            "min_calls",
            "pairing_minutes",
            "min_tier_spans",
            "tiers",
        ] {
            let message = refusal(&with_key(key, None));
            assert!(
                message.contains(&format!("missing field `{key}`")),
                "{message}"
            );
        }
        for table in [json!(null), json!(["cpu_high"])] {
            let message = refusal(&with_rule_levels(table));
            let expected = "expected rule_levels as a table of normal_state, rules, \
                            hold_readings, rise_within_minutes, min_calls, pairing_minutes, \
                            min_tier_spans, tiers and, optionally, floors, static_levels and \
                            restart_silence_minutes";
            assert!(message.ends_with(expected), "{message}");
        }
    }

    #[test]
    fn tiers_are_refused_as_the_tier_share_s_are_naming_their_own_key() {
        let cases = [
            (
                json!({}),
                "rule_levels.tiers is empty: expected at least one tier",
            ),
            (
                json!({"MG": ["MG01"]}),
                "rule_levels.tiers.MG holds one component, MG01",
            ),
            (
                json!({"MG": ["MG01", "MG02"], "Tomcat": ["Tomcat01", "MG01"]}),
                "component MG01 is in tiers MG and Tomcat",
            ),
        ];
        for (tiers, expected) in cases {
            let message = refusal(&with_key("tiers", Some(tiers)));
            assert!(message.starts_with(expected), "{message}");
        }
    }

    #[test]
    fn a_tier_member_of_a_type_the_tier_share_does_not_read_is_refused() {
        let message = refusal(&with_key("tiers", Some(json!({"IG": ["IG01", "IG02"]}))));
        assert_eq!(
            message,
            "rule_levels.tiers.IG holds IG01, of a type the tier share does not read: expected \
             components of the types MG, Tomcat"
        );
    }

    #[test]
    fn a_rule_s_family_taken_by_a_z_family_or_a_rise_rule_is_refused() {
        let mut section = with_rule_levels(rule_levels_table());
        section["families"] = json!({"memory": ["MEMORY_MEMORY_MEMUsedMemPerc"]});
        assert_eq!(
            refusal(&section),
            "rule_levels.rules enables memory_rise, of family memory, the name of a family of \
             families: expected a family no z family and no rise rule has, so that a \
             detection's family says which rule decided it"
        );
        section["rule_levels"]["rules"] = json!(["cpu_high", "tier_share_low"]);
        assert!(read(&section).is_some(), "memory_rise not enabled");
        section["rise"] = json!({"family": "cpu", "suffix": "_FSCapacity", "rise_min": 5.0,
                                 "within_minutes": 5});
        assert!(
            refusal(&section).starts_with(
                "rule_levels.rules enables cpu_high, of family cpu, the family of a rise rule"
            ),
            "{section}"
        );
    }

    #[test]
    fn a_kpi_suffix_overlapping_a_z_entry_or_a_rise_suffix_is_refused_naming_both() {
        let mut section = with_rule_levels(rule_levels_table());
        section["families"] = json!({"load": ["CPUCpuUtil"]});
        assert_eq!(
            refusal(&section),
            "rule_levels.rules enables cpu_high, whose KPI name suffix CPU_CPU_CPUCpuUtil and \
             entry CPUCpuUtil of family load end one with the other: a KPI name would be read \
             by both rules; expected neither to end with the other"
        );
        section["families"] = json!({});
        section["rise"] = json!([{"family": "heap", "suffix": "-Memory_7778_JVM_Memory_NoHeapMemoryUsed",
                                  "rise_min": 5.0, "within_minutes": 5}]);
        let message = refusal(&section);
        assert!(
            message.starts_with(
                "rule_levels.rules enables nonheap_rise, whose KPI name suffix \
                 JVM_Memory_NoHeapMemoryUsed and suffix -Memory_7778_JVM_Memory_NoHeapMemoryUsed \
                 of the rise rule of family heap end one with the other"
            ),
            "{message}"
        );
        section["rule_levels"]["rules"] = json!(["cpu_high", "tier_share_low"]);
        assert!(read(&section).is_some(), "nonheap_rise not enabled");
    }

    // The floors.

    #[test]
    fn the_floors_are_read_by_rule_and_none_without_their_table() {
        let floors = json!({"memory_rise": 2.0, "user_cpu_high": 30});
        let floored = read(&with_key("floors", Some(floors))).unwrap();
        let expected = BTreeMap::from([(RuleName::MemoryRise, 2.0), (RuleName::UserCpuHigh, 30.0)]);
        assert_eq!(floored.floors, expected);
        let none = read(&with_rule_levels(rule_levels_table())).unwrap();
        assert_eq!(none.floors, BTreeMap::new());
        let empty = read(&with_key("floors", Some(json!({})))).unwrap();
        assert_eq!(empty, none, "an empty table is no floor");
    }

    #[test]
    fn a_floor_of_a_rule_not_firing_above_or_not_enabled_is_refused_naming_it() {
        let above = "expected a rule of the table firing above its level, one of cpu_high, \
                     jvm_cpu_high, inbound_gap_high, memory_rise, nonheap_rise, user_cpu_high";
        let message = refusal(&with_key("floors", Some(json!({"memory_rse": 2.0}))));
        assert_eq!(
            message,
            format!("rule_levels.floors names \"memory_rse\": {above}")
        );
        let message = refusal(&with_key("floors", Some(json!({"tier_share_low": 0.1}))));
        assert_eq!(
            message,
            format!("rule_levels.floors names \"tier_share_low\": {above}")
        );
        let mut table = rule_levels_table();
        table["rules"] = json!(["cpu_high", "nonheap_rise"]);
        table["floors"] = json!({"nonheap_rise": 1.0, "memory_rise": 2.0});
        assert_eq!(
            refusal(&with_rule_levels(table)),
            "rule_levels.floors names memory_rise, which rule_levels.rules does not enable: \
             expected a floor of a rule enabled"
        );
    }

    #[test]
    fn a_floor_that_is_not_a_number_or_a_table_of_another_form_is_refused() {
        // JSON holds no NaN: serde_json writes one as null.
        for floor in [json!("2.0"), json!(f64::NAN), json!(true)] {
            let message = refusal(&with_key("floors", Some(json!({"memory_rise": floor}))));
            let expected = format!("rule_levels.floors.memory_rise = {floor}: expected a number");
            assert_eq!(message, expected);
        }
        for floors in [json!(2.0), json!(["memory_rise"])] {
            let message = refusal(&with_key("floors", Some(floors.clone())));
            let expected =
                format!("rule_levels.floors = {floors}: expected a table of rule names to numbers");
            assert_eq!(message, expected);
        }
    }

    #[test]
    fn a_rule_decides_against_the_larger_of_its_level_and_its_floor() {
        let mut params = rule_levels_params();
        params.floors = BTreeMap::from([(RuleName::MemoryRise, 2.0)]);
        assert_eq!(params.threshold(RuleName::MemoryRise, 0.5), 2.0);
        assert_eq!(params.threshold(RuleName::MemoryRise, 3.0), 3.0);
        assert_eq!(
            params.threshold(RuleName::NonheapRise, 0.5),
            0.5,
            "no floor"
        );
    }

    // The static levels.

    #[test]
    fn the_table_marks_the_rules_not_fitted_and_those_silenced_after_a_restart() {
        let names = |keep: fn(&Rule) -> bool| {
            let kept = RULES.iter().filter(|rule| keep(rule));
            kept.map(|rule| rule.name.name()).collect::<Vec<_>>()
        };
        assert_eq!(names(|rule| !rule.fitted), ["tier_share_low"]);
        assert_eq!(
            names(|rule| rule.silent_after_restart),
            ["memory_rise", "nonheap_rise"]
        );
    }

    #[test]
    fn the_static_levels_are_read_by_rule_and_zero_is_a_level() {
        let read = read(&with_key(
            "static_levels",
            Some(json!({"tier_share_low": 0})),
        ))
        .unwrap();
        assert_eq!(
            read.static_levels,
            BTreeMap::from([(RuleName::TierShareLow, 0.0)])
        );
        let mut table = rule_levels_table();
        table["rules"] = json!(["cpu_high"]);
        drop(table.as_object_mut().unwrap().remove("static_levels"));
        let none = read_one(&with_rule_levels(table));
        assert_eq!(none.static_levels, BTreeMap::new(), "no rule needs one");
    }

    #[test]
    fn a_rule_enabled_that_is_not_fitted_without_a_static_level_is_refused_naming_it() {
        let expected = "rule_levels.rules enables tier_share_low, whose level is not fitted: \
                        expected its level in rule_levels.static_levels";
        assert_eq!(refusal(&with_key("static_levels", None)), expected);
        assert_eq!(
            refusal(&with_key("static_levels", Some(json!({})))),
            expected
        );
    }

    #[test]
    fn a_static_level_of_a_fitted_rule_or_of_a_rule_not_enabled_is_refused_naming_it() {
        let accepted = "expected a rule of the table whose level is not fitted, one of \
                        tier_share_low";
        for name in ["cpu_high", "tier_share_lo"] {
            let levels = json!({"tier_share_low": 0.05, name: 1.0});
            let message = refusal(&with_key("static_levels", Some(levels)));
            assert_eq!(
                message,
                format!("rule_levels.static_levels names \"{name}\": {accepted}")
            );
        }
        let mut table = rule_levels_table();
        table["rules"] = json!(["cpu_high"]);
        assert_eq!(
            refusal(&with_rule_levels(table)),
            "rule_levels.static_levels names tier_share_low, which rule_levels.rules does not \
             enable: expected a static level of a rule enabled"
        );
    }

    #[test]
    fn a_static_level_under_0_or_not_a_number_or_a_table_of_another_form_is_refused() {
        // JSON holds no NaN nor infinity: serde_json writes them as null.
        let levels = [
            json!(-0.01),
            json!("0.05"),
            json!(true),
            json!(f64::NAN),
            json!(f64::INFINITY),
        ];
        for level in levels {
            let table = Some(json!({"tier_share_low": level}));
            let message = refusal(&with_key("static_levels", table));
            let expected = format!(
                "rule_levels.static_levels.tier_share_low = {level}: expected a finite number at \
                 or above 0"
            );
            assert_eq!(message, expected);
        }
        for levels in [json!(0.05), json!(["tier_share_low"]), json!(null)] {
            let message = refusal(&with_key("static_levels", Some(levels.clone())));
            let expected = format!(
                "rule_levels.static_levels = {levels}: expected a table of rule names to numbers"
            );
            assert_eq!(message, expected);
        }
    }

    // The restart silence.

    #[test]
    fn the_restart_silence_is_read_in_minutes_and_none_without_the_key() {
        let read = read(&with_key("restart_silence_minutes", Some(json!(60)))).unwrap();
        assert_eq!(read.restart_silence_minutes, Some(60));
        let lowest = read_one(&with_key("restart_silence_minutes", Some(json!(1))));
        assert_eq!(lowest.restart_silence_minutes, Some(1));
        let none = read_one(&with_rule_levels(rule_levels_table()));
        assert_eq!(none.restart_silence_minutes, None);
    }

    fn read_one(section: &Json) -> RuleLevelsParams {
        read(section).unwrap()
    }

    #[test]
    fn a_restart_silence_that_is_not_a_whole_number_of_minutes_from_1_is_refused() {
        let values = [
            json!(0),
            json!(-60),
            json!(60.0),
            json!(1.5),
            json!(true),
            json!("60"),
            json!(null),
        ];
        for value in values {
            let message = refusal(&with_key("restart_silence_minutes", Some(value.clone())));
            let expected = format!(
                "rule_levels.restart_silence_minutes = {value}: expected a whole number, at least 1"
            );
            assert_eq!(message, expected);
        }
    }

    #[test]
    fn a_restart_silence_without_a_rule_silenced_after_a_restart_is_refused() {
        let mut table = rule_levels_table();
        table["rules"] = json!(["cpu_high", "tier_share_low", "user_cpu_high"]);
        table["restart_silence_minutes"] = json!(60);
        assert_eq!(
            refusal(&with_rule_levels(table.clone())),
            "rule_levels.restart_silence_minutes = 60, but rule_levels.rules enables no rule \
             silenced after a restart: expected the key beside one of memory_rise, nonheap_rise"
        );
        table["rules"] = json!(["cpu_high", "tier_share_low", "nonheap_rise"]);
        assert_eq!(
            read_one(&with_rule_levels(table)).restart_silence_minutes,
            Some(60)
        );
    }

    #[test]
    fn families_may_be_empty_beside_a_rule_levels_table_only() {
        let section = with_rule_levels(rule_levels_table());
        assert!(read(&section).is_some());
        let message = refused(&[("families", Some(json!({})))]);
        assert!(message.starts_with("families is empty"), "{message}");
        let mut missing = section;
        drop(missing.as_object_mut().unwrap().remove("families"));
        assert!(refusal(&missing).contains("missing field `families`"));
    }

    // The levels.

    fn payload(rule: &str, level: f64) -> String {
        json!({"rule": rule, "level": level, "quantile": 0.999, "points": 2880}).to_string()
    }

    #[test]
    fn a_row_of_the_kind_gives_its_level_and_its_rule() {
        let level = level_of(
            ("Tomcat01", CPU_UTIL),
            PAYLOAD_KIND,
            &payload("cpu_high", 80.5),
        );
        let expected = Level {
            rule: RuleName::CpuHigh,
            level: 80.5,
            quantile: 0.999,
        };
        assert_eq!(level, Ok(expected));
        let below = json!({"rule": "tier_share_low", "level": 0.0, "quantile": 0.001, "points": 3});
        let level = level_of(("MG02", TIER_SHARE), PAYLOAD_KIND, &below.to_string()).unwrap();
        assert_eq!((level.rule, level.level), (RuleName::TierShareLow, 0.0));
    }

    #[test]
    fn a_row_of_another_kind_is_refused_naming_it() {
        let key = ("Tomcat01", CPU_UTIL);
        let other_kind = level_of(key, "series_spread.v1", &payload("cpu_high", 1.0));
        assert_eq!(
            other_kind.unwrap_err(),
            "payload_kind series_spread.v1, expected rule_level.v1"
        );
    }

    #[test]
    fn a_payload_of_another_shape_is_refused_saying_why() {
        let key = ("Tomcat01", CPU_UTIL);
        let cases = [
            (
                r#""level": 1, "quantile": 0.9, "points": 3, "x": 1"#,
                "unknown field `x`",
            ),
            (r#""level": 1, "quantile": 0.9"#, "missing field `points`"),
            (r#""quantile": 0.9, "points": 3"#, "missing field `level`"),
            (
                r#""level": "1", "quantile": 0.9, "points": 3"#,
                "invalid type: string",
            ),
            (
                r#""level": 1e400, "quantile": 0.9, "points": 3"#,
                "number out of range",
            ),
            (
                r#""level": 1, "quantile": 0.9, "points": -3"#,
                "invalid value: integer `-3`",
            ),
        ];
        for (fields, reason) in cases {
            let payload = format!(r#"{{"rule": "cpu_high", {fields}}}"#);
            let refused = level_of(key, PAYLOAD_KIND, &payload).unwrap_err();
            assert!(
                refused.starts_with("the payload is not a rule_level.v1: "),
                "{refused}"
            );
            assert!(refused.contains(reason), "{payload}: {refused}");
        }
    }

    #[test]
    fn a_row_whose_rule_is_not_the_one_of_its_series_is_refused_naming_both() {
        let refused = level_of(
            ("Tomcat01", CPU_UTIL),
            PAYLOAD_KIND,
            &payload("memory_rise", 1.0),
        );
        assert_eq!(
            refused.unwrap_err(),
            "rule = memory_rise: expected cpu_high, the rule the table assigns to this series"
        );
        let refused = level_of(
            ("IG01", TIER_SHARE),
            PAYLOAD_KIND,
            &payload("tier_share_low", 0.1),
        );
        assert_eq!(
            refused.unwrap_err(),
            "rule = tier_share_low: the table assigns no rule to this series of a component of \
             type IG; expected a row of a series a rule reads"
        );
        let refused = level_of(
            ("Tomcat01", CPU_UTIL),
            PAYLOAD_KIND,
            &payload("cpu_hgh", 1.0),
        );
        assert!(
            refused
                .unwrap_err()
                .starts_with("rule = cpu_hgh: expected cpu_high")
        );
    }

    fn row(component: &str, series: &str, rule: RuleName) -> ((String, String), Level) {
        let level = Level {
            rule,
            level: 1.0,
            quantile: 0.999,
        };
        ((component.to_owned(), series.to_owned()), level)
    }

    #[test]
    fn the_levels_kept_are_those_of_the_rules_enabled() {
        let rows = [
            row("Tomcat01", CPU_UTIL, RuleName::CpuHigh),
            row("Redis01", NOCACHE, RuleName::MemoryRise),
        ];
        let table = levels_of(rows.clone(), &[RuleName::CpuHigh]).unwrap();
        assert_eq!(table.keys().collect::<Vec<_>>(), [&rows[0].0]);
        let both = levels_of(rows, &[RuleName::MemoryRise, RuleName::CpuHigh]).unwrap();
        assert_eq!(both.len(), 2);
    }

    #[test]
    fn the_rows_of_a_rule_not_fitted_are_left_out_and_not_required() {
        let rows = [
            row("Tomcat01", CPU_UTIL, RuleName::CpuHigh),
            row("Tomcat04", TIER_SHARE, RuleName::TierShareLow),
        ];
        let enabled = [RuleName::TierShareLow, RuleName::CpuHigh];
        let table = levels_of(rows.clone(), &enabled).unwrap();
        assert_eq!(table.keys().collect::<Vec<_>>(), [&rows[0].0]);
        let fitted_only = levels_of([rows[0].clone()], &enabled).unwrap();
        assert_eq!(fitted_only, table);
        assert_eq!(rule_levels_params().fitted_rules().len(), RULES.len() - 1);
        assert!(
            !rule_levels_params()
                .fitted_rules()
                .contains(&RuleName::TierShareLow)
        );
    }

    #[test]
    fn a_rule_enabled_without_any_row_is_refused_naming_it() {
        let rows = [row("Tomcat01", CPU_UTIL, RuleName::CpuHigh)];
        let enabled = [
            RuleName::CpuHigh,
            RuleName::NonheapRise,
            RuleName::MemoryRise,
        ];
        assert_eq!(levels_of(rows, &enabled), Err(RuleName::NonheapRise));
    }
}
