//! The tier share rule of the `robust_z` method (`.claude/decisions/architecture.md`,
//! 2026-12-16, "Step 5 detects network faults from the traces"): a component whose network
//! fails serves fewer of the requests its tier shares out, whatever the load.
//!
//! - A tier is a list of components that share one kind of work (`tiers`, operator knowledge
//!   written in the experiment, like the curated KPI families). A component is in one tier at
//!   most, a tier holds two components at least.
//! - A server span (`TraceSpan::is_server`: the callee's span of a call, or a root) of a
//!   member counts in the minute of the replay clock when it is read (UTC minutes): in a
//!   replay, the minute of its available time, its end. No other span counts.
//! - A minute is judged once, when the replay clock reaches its end, whatever the row that
//!   brings it there. A tier's minute is valid when its members hold at least
//!   `min_tier_spans` server spans in it; then each member's share is its spans over the
//!   tier's, 0 for a member without any. A minute that is not valid is not a value: it is
//!   neither scored nor kept, and a minute without a span of any member is not valid.
//! - The share of minute m is scored against the shares of the valid minutes of the member in
//!   `[m - window_minutes, m)`, once there are at least `min_points` of them, with the centre
//!   and the scale of the z rule (`robust_z.rs`, `centre_and_scale`); a constant reference is
//!   not scored. The member deviates when `(share - median) / scale <= -z_min`: only a drop
//!   counts, as a rise of one member is the drop of another. The share joins the member's
//!   reference after its test, deviating or not; older shares are dropped.
//! - Each member that deviates is decided faulty at the clock that closed the minute, with the
//!   rule's `family`, in the order of the tiers' names and of the members as listed. The end
//!   marker judges nothing (the replay contract): the minute still open at the end of a run is
//!   never judged.
//!
//! The decisions go through the episodes of the method (`robust_z.rs`). The count of a tier's
//! server spans in a minute (`TierCounts`) is also what the tier share of the rule levels reads
//! (`rule_levels.rs`): one definition of the count. Nothing here reads the wall clock; the maps
//! are ordered.

use std::collections::{BTreeMap, VecDeque};

use serde::Deserialize;
use serde_json::{Value as Json, json};

use crate::consumer::rfc3339;
use crate::message::TraceSpan;
use crate::robust_z::{
    Decision, MS_PER_MINUTE, ParamsError, Robust, centre_and_scale, count, minute_of, name,
    positive,
};

/// The rule of the tier share decisions, in their evidence.
const RULE: &str = "tier_share";

/// The `[detector.tier_share]` table of a `robust_z` experiment.
#[derive(Clone, Debug, PartialEq)]
pub struct TierShareParams {
    /// The family its decisions carry; neither a family of `families` nor a rise rule's.
    pub family: String,
    /// A share deviates when its robust z is at or under minus this; above 0.
    pub z_min: f64,
    /// The trailing window of the reference, in minutes; at least 1.
    pub window_minutes: u32,
    /// Valid minutes in the reference before a share is scored; at least 2, at most
    /// `window_minutes`.
    pub min_points: u32,
    /// Server spans of a tier in a minute for its shares to be valid; at least 1.
    pub min_tier_spans: u32,
    /// Tier name to its components, two at least, none in two tiers.
    pub tiers: BTreeMap<String, Vec<String>>,
}

/// The table as written, every value checked by `TryFrom` so that a refusal names its key.
#[derive(Deserialize)]
#[serde(
    deny_unknown_fields,
    expecting = "tier_share as a table of family, z_min, window_minutes, min_points, \
                 min_tier_spans and tiers"
)]
pub(crate) struct RawTierShare {
    family: Json,
    z_min: Json,
    window_minutes: Json,
    min_points: Json,
    min_tier_spans: Json,
    tiers: Json,
}

impl TryFrom<RawTierShare> for TierShareParams {
    type Error = ParamsError;

    fn try_from(raw: RawTierShare) -> Result<Self, ParamsError> {
        let params = Self {
            family: name(&raw.family, "tier_share.family")?,
            z_min: positive(&raw.z_min, "tier_share.z_min")?,
            window_minutes: count(&raw.window_minutes, "tier_share.window_minutes", 1)?,
            min_points: count(&raw.min_points, "tier_share.min_points", 2)?,
            min_tier_spans: count(&raw.min_tier_spans, "tier_share.min_tier_spans", 1)?,
            tiers: tiers(&raw.tiers, "tier_share.tiers")?,
        };
        if params.min_points > params.window_minutes {
            return Err(ParamsError::PointsAboveWindow {
                key: "tier_share.min_points",
                points: params.min_points,
                window: params.window_minutes,
            });
        }
        Ok(params)
    }
}

/// The tiers as written at `key`: a table of names to lists of two component names or more,
/// none empty, none in two tiers nor twice in one. The tier share rule's, and the rule
/// levels' (`rule_levels.rs`).
pub(crate) fn tiers(
    value: &Json,
    key: &'static str,
) -> Result<BTreeMap<String, Vec<String>>, ParamsError> {
    let table = value.as_object().ok_or_else(|| ParamsError::TiersForm {
        key,
        found: value.to_string(),
    })?;
    if table.is_empty() {
        return Err(ParamsError::NoTier(key));
    }
    let tiers = table
        .iter()
        .map(|(tier, members)| Ok((tier.clone(), members_of(key, tier, members)?)))
        .collect::<Result<BTreeMap<String, Vec<String>>, ParamsError>>()?;
    check_one_tier_each(&tiers)?;
    Ok(tiers)
}

/// The members of `tier` of the tiers at `key`: two names or more, none empty.
fn members_of(key: &'static str, tier: &str, members: &Json) -> Result<Vec<String>, ParamsError> {
    if tier.is_empty() {
        return Err(ParamsError::UnnamedTier(key));
    }
    let form = || ParamsError::TierForm {
        key,
        tier: tier.to_owned(),
        found: members.to_string(),
    };
    let names = members
        .as_array()
        .ok_or_else(form)?
        .iter()
        .map(|member| member.as_str().filter(|name| !name.is_empty()))
        .map(|name| name.map(str::to_owned))
        .collect::<Option<Vec<String>>>()
        .ok_or_else(form)?;
    match names.as_slice() {
        [] => Err(ParamsError::EmptyTier {
            key,
            tier: tier.to_owned(),
        }),
        [only] => Err(ParamsError::OneMemberTier {
            key,
            tier: tier.to_owned(),
            component: only.clone(),
        }),
        _ => Ok(names),
    }
}

/// No component is in two tiers, nor twice in one.
fn check_one_tier_each(tiers: &BTreeMap<String, Vec<String>>) -> Result<(), ParamsError> {
    let mut tier_of: BTreeMap<&str, &str> = BTreeMap::new();
    let listed = tiers
        .iter()
        .flat_map(|(tier, members)| members.iter().map(move |member| (tier, member)));
    for (tier, member) in listed {
        if let Some(first) = tier_of.insert(member, tier) {
            return Err(listed_twice(member, first, tier));
        }
    }
    Ok(())
}

fn listed_twice(component: &str, first: &str, second: &str) -> ParamsError {
    if first == second {
        return ParamsError::ComponentTwice {
            component: component.to_owned(),
            tier: first.to_owned(),
        };
    }
    ParamsError::ComponentInTwoTiers {
        component: component.to_owned(),
        first: first.to_owned(),
        second: second.to_owned(),
    }
}

/// The members of each tier as indices in the list of every member, tier after tier: the
/// members of a tier, as listed, follow those of the tiers before it.
fn member_indices(tiers: &BTreeMap<String, Vec<String>>) -> Vec<(String, Vec<usize>)> {
    tiers
        .iter()
        .scan(0, |first, (tier, names)| {
            let start = *first;
            *first += names.len();
            Some((tier.clone(), (start..*first).collect()))
        })
        .collect()
}

/// One tier in a closed minute: its index in the tiers, each member's server spans (member
/// index, spans), in the order listed, and their sum.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TierMinute {
    pub(crate) tier: usize,
    pub(crate) members: Vec<(usize, u32)>,
    pub(crate) tier_spans: u32,
}

/// The server spans each member of each tier serves in the open minute: what the tier share
/// rule judges and what the tier share of the rule levels reads (`rule_levels.rs`). One
/// definition of the count.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TierCounts {
    /// (tier name, its members as indices in `names`), in name order.
    tiers: Vec<(String, Vec<usize>)>,
    /// Every member, tier after tier, as listed.
    names: Vec<String>,
    member_of: BTreeMap<String, usize>,
    /// The server spans of each member in the open minute.
    spans: Vec<u32>,
    /// The start of the minute the spans are counted in; None before the first span after a
    /// closed minute.
    minute: Option<i64>,
}

impl TierCounts {
    pub(crate) fn new(tiers: &BTreeMap<String, Vec<String>>) -> Self {
        let names: Vec<String> = tiers.values().flatten().cloned().collect();
        let member_of = names
            .iter()
            .enumerate()
            .map(|(index, name)| (name.clone(), index))
            .collect();
        Self {
            tiers: member_indices(tiers),
            spans: vec![0; names.len()],
            names,
            member_of,
            minute: None,
        }
    }

    /// `span`, read at `clock_ms`: counted when it is a server span of a member.
    pub(crate) fn read(&mut self, span: &TraceSpan, clock_ms: i64) {
        if !span.is_server() {
            return;
        }
        let Some(index) = self.member_of.get(&span.cmdb_id) else {
            return;
        };
        self.minute.get_or_insert(minute_of(clock_ms));
        if let Some(spans) = self.spans.get_mut(*index) {
            *spans = spans.saturating_add(1);
        }
    }

    /// The open minute and every tier's counts in it, in the order of the tiers' names, when
    /// `clock_ms` has reached its end; the counts start again from 0.
    pub(crate) fn close(&mut self, clock_ms: i64) -> Option<(i64, Vec<TierMinute>)> {
        let minute = self
            .minute
            .filter(|minute| clock_ms >= minute.saturating_add(MS_PER_MINUTE))?;
        self.minute = None;
        let spans = std::mem::replace(&mut self.spans, vec![0; self.names.len()]);
        let tiers = self
            .tiers
            .iter()
            .enumerate()
            .map(|(tier, (_, members))| {
                let members: Vec<(usize, u32)> = members
                    .iter()
                    .map(|index| (*index, spans.get(*index).copied().unwrap_or(0)))
                    .collect();
                let tier_spans = members
                    .iter()
                    .map(|(_, spans)| *spans)
                    .fold(0_u32, u32::saturating_add);
                TierMinute {
                    tier,
                    members,
                    tier_spans,
                }
            })
            .collect();
        Some((minute, tiers))
    }

    pub(crate) fn tier_name(&self, tier: usize) -> &str {
        self.tiers.get(tier).map_or("", |(name, _)| name.as_str())
    }

    pub(crate) fn member_name(&self, member: usize) -> &str {
        self.names.get(member).map_or("", String::as_str)
    }

    /// The number of members, the indices `close` names running from 0 under it.
    fn len(&self) -> usize {
        self.names.len()
    }

    /// The index of member `component`; None for a component of no tier.
    #[cfg(test)]
    fn index_of(&self, component: &str) -> Option<usize> {
        self.member_of.get(component).copied()
    }

    /// The open minute and the spans each member holds in it, members with none left out.
    #[cfg(test)]
    fn open_spans(&self) -> (Option<i64>, Vec<(&str, u32)>) {
        let spans = self
            .names
            .iter()
            .zip(&self.spans)
            .filter(|(_, spans)| **spans > 0)
            .map(|(name, spans)| (name.as_str(), *spans))
            .collect();
        (self.minute, spans)
    }
}

/// A share of a member in a judged minute.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Share {
    spans: u32,
    tier_spans: u32,
    value: f64,
}

/// The rule, with the spans of the open minute and the shares of each member.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TierShare {
    params: TierShareParams,
    window_ms: i64,
    min_points: usize,
    counts: TierCounts,
    /// Per member, as `counts` numbers them: (minute start, share) of its valid minutes, in
    /// increasing minute, none older than the window before the latest judged.
    history: Vec<VecDeque<(i64, f64)>>,
}

impl TierShare {
    pub(crate) fn new(params: &TierShareParams) -> Self {
        let counts = TierCounts::new(&params.tiers);
        Self {
            params: params.clone(),
            window_ms: i64::from(params.window_minutes) * MS_PER_MINUTE,
            // A u32 fits a usize on every target this service builds for.
            min_points: usize::try_from(params.min_points).unwrap_or(usize::MAX),
            history: vec![VecDeque::new(); counts.len()],
            counts,
        }
    }

    /// The decisions on the open minute when `clock_ms` has reached its end.
    pub(crate) fn advance(&mut self, clock_ms: i64) -> Vec<Decision> {
        let Some((minute, tiers)) = self.counts.close(clock_ms) else {
            return Vec::new();
        };
        tiers
            .iter()
            .flat_map(|tier| self.judge(tier, minute))
            .collect()
    }

    /// `span`, read at `clock_ms`: counted when it is a server span of a member.
    pub(crate) fn read(&mut self, span: &TraceSpan, clock_ms: i64) {
        self.counts.read(span, clock_ms);
    }

    /// The decisions on `tier` in `minute`: none when the minute is not valid.
    fn judge(&mut self, tier: &TierMinute, minute: i64) -> Vec<Decision> {
        if tier.tier_spans < self.params.min_tier_spans {
            return Vec::new();
        }
        let deviating: Vec<(usize, Share, Robust)> = tier
            .members
            .iter()
            .filter_map(|(index, spans)| self.test(*index, minute, (*spans, tier.tier_spans)))
            .collect();
        deviating
            .into_iter()
            .map(|scored| self.decision(tier.tier, minute, scored))
            .collect()
    }

    /// The share of member `index` in `minute`, `(spans, tier_spans)` its counts, when it
    /// deviates; it then joins the member's reference, deviating or not.
    fn test(
        &mut self,
        index: usize,
        minute: i64,
        (spans, tier_spans): (u32, u32),
    ) -> Option<(usize, Share, Robust)> {
        let (window_ms, min_points, z_min) = (self.window_ms, self.min_points, self.params.z_min);
        let history = self.history.get_mut(index)?;
        let share = Share {
            spans,
            tier_spans,
            value: f64::from(spans) / f64::from(tier_spans),
        };
        let oldest = minute.saturating_sub(window_ms);
        while history.front().is_some_and(|(at, _)| *at < oldest) {
            history.pop_front();
        }
        let reference = history.iter().map(|(_, value)| *value);
        let scored = (history.len() >= min_points)
            .then(|| centre_and_scale(reference))
            .flatten()
            .map(|(median, scale)| Robust {
                median,
                scale,
                z: (share.value - median) / scale,
            });
        history.push_back((minute, share.value));
        scored
            .filter(|robust| robust.z <= -z_min)
            .map(|robust| (index, share, robust))
    }

    /// The decision on member `index` of `tier`, whose share deviates in `minute`.
    fn decision(&self, tier: usize, minute: i64, scored: (usize, Share, Robust)) -> Decision {
        let (index, share, robust) = scored;
        Decision {
            component: self.counts.member_name(index).to_owned(),
            family: self.params.family.clone(),
            evidence: json!({
                "family": self.params.family,
                "rule": RULE,
                "minute": rfc3339(minute),
                "tier": self.counts.tier_name(tier),
                "share": share.value,
                "median": robust.median,
                "scale": robust.scale,
                "z": robust.z,
                "spans": share.spans,
                "tier_spans": share.tier_spans,
                "z_min": self.params.z_min,
            }),
        }
    }

    /// The shares a member keeps, in order; empty for a component of no tier.
    #[cfg(test)]
    fn history(&self, component: &str) -> Vec<(i64, f64)> {
        self.counts
            .index_of(component)
            .map(|index| self.history[index].iter().copied().collect())
            .unwrap_or_default()
    }

    /// The open minute and the spans each member holds in it, members with none left out.
    #[cfg(test)]
    fn open_spans(&self) -> (Option<i64>, Vec<(&str, u32)>) {
        self.counts.open_spans()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::detector::DetectorConfig;
    use crate::edge_gap::tests::{
        IG01, IG02, MG01, TOMCAT02, calls, client, edge_gap_params, in_order, numbered, server,
        span_message, span_of, when_and_where,
    };
    use crate::message::ReplayMessage;
    use crate::robust_z::tests::{
        MINUTE, SECOND, T, TOMCAT, USER_TIME, config_of, feed, metric, params, refused, section,
    };
    use crate::robust_z::{EpisodeKey, MAD_TO_SIGMA, RobustZ, RobustZParams};

    pub(crate) fn tier_share_params() -> TierShareParams {
        TierShareParams {
            family: "network".into(),
            z_min: 10.0,
            window_minutes: 30,
            min_points: 10,
            min_tier_spans: 20,
            tiers: BTreeMap::from([
                ("ig".to_owned(), vec![IG01.to_owned(), IG02.to_owned()]),
                (
                    "tomcat".to_owned(),
                    vec![TOMCAT.to_owned(), TOMCAT02.to_owned()],
                ),
            ]),
        }
    }

    // The table.

    fn tier_share_table() -> Json {
        json!({"family": "network", "z_min": 10.0, "window_minutes": 30, "min_points": 10,
               "min_tier_spans": 20,
               "tiers": {"ig": [IG01, IG02], "tomcat": [TOMCAT, TOMCAT02]}})
    }

    fn with_tier_share_key(key: &str, value: Option<Json>) -> Json {
        let mut table = tier_share_table();
        match value {
            Some(value) => table[key] = value,
            None => drop(table.as_object_mut().unwrap().remove(key)),
        }
        table
    }

    fn read_tier_share(section: &Json) -> Option<TierShareParams> {
        match config_of(section) {
            Ok(Some(DetectorConfig::RobustZ(read))) => read.tier_share,
            other => panic!("{section}: expected robust_z, got {other:?}"),
        }
    }

    fn refused_table(table: Json) -> String {
        refused(&[("tier_share", Some(table))])
    }

    #[test]
    fn the_tier_share_table_is_read_with_its_values_and_is_optional() {
        let section = section(&[("tier_share", Some(tier_share_table()))]);
        assert_eq!(read_tier_share(&section), Some(tier_share_params()));
        assert_eq!(read_tier_share(&crate::robust_z::tests::section(&[])), None);
    }

    #[test]
    fn each_invalid_tier_share_value_is_refused_naming_its_key() {
        let invalid = [
            (
                "z_min",
                vec![json!(0), json!(-1.5), json!("10"), json!(null)],
            ),
            ("window_minutes", vec![json!(0), json!(1.5)]),
            ("min_points", vec![json!(0), json!(1), json!("10")]),
            ("min_tier_spans", vec![json!(0), json!(-20)]),
            ("family", vec![json!(""), json!(null)]),
        ];
        let cases = invalid
            .into_iter()
            .flat_map(|(key, values)| values.into_iter().map(move |value| (key, value)));
        for (key, value) in cases {
            let message = refused_table(with_tier_share_key(key, Some(value.clone())));
            let expected = format!("tier_share.{key} = {value}: expected");
            assert!(message.starts_with(&expected), "{message}");
        }
    }

    #[test]
    fn the_lowest_tier_share_values_allowed_are_accepted() {
        let mut table = tier_share_table();
        for (key, value) in [
            ("z_min", json!(0.001)),
            ("window_minutes", json!(2)),
            ("min_points", json!(2)),
            ("min_tier_spans", json!(1)),
        ] {
            table[key] = value;
        }
        let read = read_tier_share(&section(&[("tier_share", Some(table))])).unwrap();
        let values = (
            read.z_min,
            read.window_minutes,
            read.min_points,
            read.min_tier_spans,
        );
        assert_eq!(values, (0.001, 2, 2, 1));
    }

    #[test]
    fn min_points_may_equal_the_window_but_not_exceed_it() {
        let mut table = tier_share_table();
        table["min_points"] = json!(30);
        assert!(read_tier_share(&section(&[("tier_share", Some(table.clone()))])).is_some());
        table["min_points"] = json!(31);
        let message = refused_table(table);
        assert!(
            message.starts_with("tier_share.min_points = 31: expected at most window_minutes (30)"),
            "{message}"
        );
    }

    #[test]
    fn an_unknown_or_missing_tier_share_key_or_a_table_of_another_form_is_refused() {
        let message = refused_table(with_tier_share_key("tier", Some(json!({}))));
        assert!(message.contains("unknown field `tier`"), "{message}");
        let message = refused_table(with_tier_share_key("tiers", None));
        assert!(message.contains("missing field `tiers`"), "{message}");
        for table in [json!(null), json!(["network"])] {
            let message = refused_table(table);
            let expected = "expected tier_share as a table of family, z_min, window_minutes, \
                            min_points, min_tier_spans and tiers";
            assert!(message.ends_with(expected), "{message}");
        }
    }

    /// Each of `cases` (tiers, start of the refusal) is refused so.
    fn tiers_refused(cases: &[(Json, &str)]) {
        for (tiers, expected) in cases {
            let message = refused_table(with_tier_share_key("tiers", Some(tiers.clone())));
            assert!(message.starts_with(expected), "{message}");
        }
    }

    #[test]
    fn tiers_of_another_form_are_refused_naming_the_key() {
        tiers_refused(&[
            (
                json!(["Tomcat01", "Tomcat02"]),
                r#"tier_share.tiers = ["Tomcat01","Tomcat02"]: expected a table of tier names"#,
            ),
            (
                json!({}),
                "tier_share.tiers is empty: expected at least one tier",
            ),
            (
                json!({"": [TOMCAT, TOMCAT02]}),
                r#"tier_share.tiers has a tier named "": expected a name"#,
            ),
            (
                json!({"tomcat": TOMCAT}),
                r#"tier_share.tiers.tomcat = "Tomcat01": expected a list of component names"#,
            ),
            (
                json!({"tomcat": [TOMCAT, ""]}),
                r#"tier_share.tiers.tomcat = ["Tomcat01",""]: expected a list of component names, none empty"#,
            ),
            (
                json!({"tomcat": [TOMCAT, 2]}),
                r#"tier_share.tiers.tomcat = ["Tomcat01",2]: expected a list"#,
            ),
        ]);
    }

    #[test]
    fn a_tier_under_two_components_or_a_component_listed_twice_is_refused_naming_them() {
        tiers_refused(&[
            (
                json!({"tomcat": []}),
                "tier_share.tiers.tomcat is empty: expected at least two components",
            ),
            (
                json!({"tomcat": [TOMCAT]}),
                "tier_share.tiers.tomcat holds one component, Tomcat01: its share of the tier \
                 would always be 1",
            ),
            (
                json!({"tomcat": [TOMCAT, TOMCAT02], "mg": [MG01, TOMCAT]}),
                "component Tomcat01 is in tiers mg and tomcat: expected each component in one \
                 tier",
            ),
            (
                json!({"tomcat": [TOMCAT, TOMCAT02, TOMCAT]}),
                "component Tomcat01 is listed twice in tier tomcat: expected it once",
            ),
        ]);
    }
    #[test]
    fn a_tier_share_family_of_families_or_of_the_rise_rule_is_refused() {
        let taken = with_tier_share_key("family", Some(json!("cpu")));
        let message = refused_table(taken);
        assert!(
            message.starts_with("tier_share.family = cpu is the name of a family of families"),
            "{message}"
        );
        let rise = json!({"family": "disk_fill", "suffix": "_FSFree", "rise_min": 5.0,
                          "within_minutes": 5});
        let taken = with_tier_share_key("family", Some(json!("disk_fill")));
        let message = refused(&[
            ("rise", Some(rise.clone())),
            ("tier_share", Some(taken.clone())),
        ]);
        assert!(
            message.starts_with("tier_share.family = disk_fill is the family of the rise rule"),
            "{message}"
        );
        // The second rule of an array, as the first.
        let rises = json!([{"family": "disk_io", "suffix": "_DSKReadWrite", "rise_min": 20000.0,
                           "within_minutes": 5}, rise]);
        let second = refused(&[("rise", Some(rises)), ("tier_share", Some(taken))]);
        assert_eq!(second, message);
    }

    #[test]
    fn the_two_network_rules_may_share_their_family() {
        let edge_gap = json!({"family": "network", "limit_ms": 500.0, "min_calls": 10,
                              "min_edges": 2, "pairing_minutes": 10});
        let both = section(&[
            ("edge_gap", Some(edge_gap)),
            ("tier_share", Some(tier_share_table())),
        ]);
        let read = match config_of(&both) {
            Ok(Some(DetectorConfig::RobustZ(read))) => read,
            other => panic!("expected robust_z, got {other:?}"),
        };
        let families = (
            read.edge_gap.map(|rule| rule.family),
            read.tier_share.map(|rule| rule.family),
        );
        let network = Some("network".to_owned());
        assert_eq!(families, (network.clone(), network));
    }
    // The shares.

    /// The server spans of `counts` (component, spans) in the minute from `minute`, a tenth of
    /// a second apart from its first second, numbered from `first`.
    pub(crate) fn served(minute: i64, first: usize, counts: &[(&str, u32)]) -> Vec<ReplayMessage> {
        let components = counts
            .iter()
            .flat_map(|(component, spans)| std::iter::repeat_n(*component, *spans as usize));
        let messages = (0..)
            .zip(components)
            .map(|(index, component)| {
                let end = minute + SECOND + index as i64 * 100;
                server(component, first + index, end, 12)
            })
            .collect();
        in_order(messages)
    }

    /// Spans of Tomcat01 and Tomcat02, in turn, for the six minutes of a cycle: shares of
    /// Tomcat01 of 0.5, 11/21, 10/21, 12/22, 10/22 and 0.5.
    const CYCLE: [(u32, u32); 6] = [(10, 10), (11, 10), (10, 11), (12, 10), (10, 12), (11, 11)];

    /// `minutes` minutes from T of the cycle, one minute after the other.
    fn baseline(minutes: usize) -> Vec<ReplayMessage> {
        (0..minutes)
            .flat_map(|index| {
                let (first, second) = CYCLE[index % CYCLE.len()];
                let minute = T + index as i64 * MINUTE;
                served(minute, index * 100, &[(TOMCAT, first), (TOMCAT02, second)])
            })
            .collect()
    }

    /// The minute after a baseline of `minutes`.
    fn after(minutes: usize) -> i64 {
        T + minutes as i64 * MINUTE
    }

    fn rule() -> TierShare {
        TierShare::new(&tier_share_params())
    }

    /// What `rule` decides on `messages`, each read at its available time.
    fn drive(rule: &mut TierShare, messages: &[ReplayMessage]) -> Vec<Decision> {
        let mut decisions = Vec::new();
        for message in messages {
            let clock = message.available_time_ms;
            decisions.extend(rule.advance(clock));
            span_of(message)
                .into_iter()
                .for_each(|span| rule.read(span, clock));
        }
        decisions
    }

    /// The components `rule` decides on the minute of `counts` after a baseline of `minutes`,
    /// when the clock reaches its end.
    fn decided_after(rule: &mut TierShare, minutes: usize, counts: &[(&str, u32)]) -> Vec<String> {
        assert_eq!(drive(rule, &baseline(minutes)), []);
        assert_eq!(drive(rule, &served(after(minutes), 10_000, counts)), []);
        rule.advance(after(minutes + 1))
            .into_iter()
            .map(|decision| decision.component)
            .collect()
    }

    #[test]
    fn a_member_silent_in_a_valid_minute_has_a_share_of_0_and_only_its_drop_is_decided() {
        let mut rule = rule();
        let decided = decided_after(&mut rule, 12, &[(TOMCAT02, 20)]);
        assert_eq!(decided, [TOMCAT], "Tomcat02's rise to 1 is not decided");
        assert_eq!(rule.history(TOMCAT).last(), Some(&(after(12), 0.0)));
        assert_eq!(rule.history(TOMCAT02).last(), Some(&(after(12), 1.0)));
    }

    #[test]
    fn a_minute_under_min_tier_spans_is_not_a_value_and_joins_no_history() {
        let mut rule = rule();
        let decided = decided_after(&mut rule, 12, &[(TOMCAT02, 19)]);
        assert_eq!(decided, Vec::<String>::new());
        assert_eq!(rule.history(TOMCAT).len(), 12);
        assert_eq!(
            rule.history(TOMCAT).last().map(|(at, _)| *at),
            Some(after(11))
        );
    }

    #[test]
    fn a_share_is_scored_on_min_points_valid_minutes_and_not_fewer() {
        let drop = [(TOMCAT02, 20)];
        assert_eq!(decided_after(&mut rule(), 9, &drop), Vec::<String>::new());
        assert_eq!(decided_after(&mut rule(), 10, &drop), [TOMCAT]);
        // An invalid minute among ten is not a point.
        let mut rule = rule();
        let mut messages = baseline(10);
        let fifth = after(4);
        messages.retain(|message| {
            message.available_time_ms < fifth || message.available_time_ms >= fifth + MINUTE
        });
        messages.extend(served(fifth, 5_000, &[(TOMCAT, 5), (TOMCAT02, 5)]));
        assert_eq!(drive(&mut rule, &in_order(messages)), []);
        assert_eq!(drive(&mut rule, &served(after(10), 10_000, &drop)), []);
        assert_eq!(rule.advance(after(11)), []);
    }

    #[test]
    fn a_constant_reference_is_not_scored() {
        let mut rule = rule();
        let even: Vec<ReplayMessage> = (0..12)
            .flat_map(|index| served(after(index), index * 100, &[(TOMCAT, 10), (TOMCAT02, 10)]))
            .collect();
        assert_eq!(drive(&mut rule, &even), []);
        assert_eq!(
            drive(&mut rule, &served(after(12), 10_000, &[(TOMCAT02, 20)])),
            []
        );
        assert_eq!(rule.advance(after(13)), []);
        assert_eq!(rule.history(TOMCAT).len(), 13, "kept all the same");
    }

    /// Ten valid minutes of the cycle, the first one `first` minutes before `judged`, the
    /// nine others the nine minutes before it; then a drop of Tomcat01 in `judged`.
    fn ten_before(judged: i64, first: i64) -> Vec<ReplayMessage> {
        let early = served(judged - first * MINUTE, 0, &[(TOMCAT, 10), (TOMCAT02, 10)]);
        let rest = (1..10).flat_map(|index| {
            let (one, two) = CYCLE[index % CYCLE.len()];
            let minute = judged - (10 - index as i64) * MINUTE;
            served(minute, index * 100, &[(TOMCAT, one), (TOMCAT02, two)])
        });
        let drop = served(judged, 10_000, &[(TOMCAT02, 20)]);
        early.into_iter().chain(rest).chain(drop).collect()
    }

    #[test]
    fn the_reference_is_the_window_before_the_minute_its_first_minute_included() {
        let judged = T + 30 * MINUTE;
        let mut in_window = rule();
        drive(&mut in_window, &ten_before(judged, 30));
        assert_eq!(in_window.advance(judged + MINUTE).len(), 1);
        // One minute further back, the first is out: nine are left.
        let mut out_of_window = rule();
        drive(&mut out_of_window, &ten_before(judged, 31));
        assert_eq!(out_of_window.advance(judged + MINUTE), []);
        let kept = out_of_window.history(TOMCAT).len();
        assert_eq!(kept, 10, "the first dropped, the judged kept");
    }
    #[test]
    fn a_share_is_tested_against_the_minutes_before_it_then_joins_them() {
        let mut params = tier_share_params();
        (params.z_min, params.min_points) = (1.0, 2);
        let mut rule = TierShare::new(&params);
        let minutes = [
            served(T, 0, &[(TOMCAT, 10), (TOMCAT02, 10)]),
            served(after(1), 100, &[(TOMCAT, 12), (TOMCAT02, 8)]),
            served(after(2), 200, &[(TOMCAT02, 20)]),
        ];
        assert_eq!(drive(&mut rule, &minutes.concat()), []);
        // Against 0.5 and 0.6: median 0.55; with the share itself it would be 0.5.
        let decided = rule.advance(after(3));
        assert_eq!(decided.len(), 1, "{decided:?}");
        assert_eq!(decided[0].evidence["median"], json!(0.55));
        assert_eq!(rule.history(TOMCAT).last(), Some(&(after(2), 0.0)));
        // It is in the reference of the next minute, deviating as it did: 0.5, 0.6 and 0.
        drive(&mut rule, &served(after(3), 300, &[(TOMCAT02, 20)]));
        let decided = rule.advance(after(4));
        assert_eq!(decided[0].evidence["median"], json!(0.5));
    }

    #[test]
    fn a_minute_without_any_span_is_no_value_and_decides_nothing() {
        let mut rule = rule();
        assert_eq!(drive(&mut rule, &baseline(12)), []);
        // Ten minutes of silence: the clock moves, no span comes.
        for minute in 12..22 {
            assert_eq!(rule.advance(after(minute) + 30 * SECOND), []);
        }
        assert_eq!(rule.history(TOMCAT).len(), 12);
        assert_eq!(rule.open_spans(), (None, vec![]));
        // The silence is no point: the next minute is scored on the twelve before it.
        assert_eq!(
            drive(&mut rule, &served(after(22), 10_000, &[(TOMCAT02, 20)])),
            []
        );
        let decisions = rule.advance(after(23));
        assert_eq!(decisions.len(), 1);
    }

    #[test]
    fn only_server_spans_of_members_count() {
        let mut rule = rule();
        let messages = [
            server(TOMCAT, 1, T + SECOND, 12),
            client(TOMCAT, 2, T + SECOND, 12),
            span_message(TOMCAT, (&numbered(3), &numbered(1)), T + SECOND, 1),
            span_message(IG01, (&numbered(4), &numbered(4)), T + SECOND, 30),
            server(MG01, 5, T + SECOND, 12),
        ];
        drive(&mut rule, &messages);
        assert_eq!(rule.open_spans(), (Some(T), vec![(IG01, 1), (TOMCAT, 1)]));
    }

    /// The test parameters with the tier share rule, grouped by component and family.
    fn method_params() -> RobustZParams {
        let mut params = params();
        params.episode_key = EpisodeKey::ComponentFamily;
        params.tier_share = Some(tier_share_params());
        params
    }

    /// The evidence of the drop of Tomcat01 to 1 span of 24 after a baseline of 12 minutes.
    /// Twelve shares: median 0.5, deviations of 0, 1/42 and 1/22, four each: MAD 1/42.
    fn expected_drop_evidence() -> Json {
        let (share, scale) = (1.0 / 24.0, MAD_TO_SIGMA / 42.0);
        json!({
            "family": "network",
            "rule": "tier_share",
            "episode_key": "component_family",
            "minute": "2021-03-04T02:12:00.000Z",
            "tier": "tomcat",
            "share": share,
            "median": 0.5,
            "scale": scale,
            "z": (share - 0.5) / scale,
            "spans": 1,
            "tier_spans": 24,
            "z_min": 10.0,
        })
    }

    #[test]
    fn tier_share_evidence_names_the_rule_the_minute_the_share_its_reference_and_z_min() {
        let mut method = RobustZ::new(&method_params());
        let mut messages = baseline(12);
        messages.extend(served(after(12), 10_000, &[(TOMCAT, 1), (TOMCAT02, 23)]));
        assert_eq!(feed(&mut method, &messages), []);
        let closing = metric(MG01, USER_TIME, after(13) + 250, 40.0);
        let fired = feed(&mut method, &[closing]);
        assert_eq!(when_and_where(&fired), [(after(13) + 250, Some(TOMCAT))]);
        let (evidence, expected) = (&fired[0].evidence, expected_drop_evidence());
        let close = |key: &&str| {
            let (found, wanted) = (evidence[*key].as_f64(), expected[*key].as_f64());
            (found.unwrap() - wanted.unwrap()).abs() < 1e-12
        };
        let numbers = ["share", "median", "scale", "z"];
        assert!(numbers.iter().all(close), "{evidence}");
        let keys: Vec<&String> = evidence.as_object().unwrap().keys().collect();
        assert_eq!(
            keys,
            expected.as_object().unwrap().keys().collect::<Vec<_>>()
        );
        let exact =
            |key: &&String| numbers.contains(&key.as_str()) || evidence[*key] == expected[*key];
        assert!(keys.iter().all(exact), "{evidence}");
    }
    #[test]
    fn both_network_rules_feed_one_episode_of_a_component_and_family() {
        let mut params = method_params();
        params.edge_gap = Some(edge_gap_params());
        let mut method = RobustZ::new(&params);
        let mut messages = baseline(12);
        // In minute 12, Tomcat01 serves no request and its calls are slow.
        let minute = after(12);
        messages.extend(served(minute, 10_000, &[(TOMCAT02, 20)]));
        messages.extend(calls((IG01, TOMCAT), minute, (20_000, 10), 600));
        messages.extend(calls((IG02, TOMCAT), minute, (20_100, 10), 600));
        let mut messages = in_order(messages);
        messages.push(metric(MG01, USER_TIME, after(13), 40.0));
        let fired = feed(&mut method, &messages);
        assert_eq!(when_and_where(&fired), [(after(13), Some(TOMCAT))]);
        assert_eq!(fired[0].evidence["rule"], "edge_gap");
        // The episode is the one of (Tomcat01, network): a CPU decision opens its own.
        assert_eq!(fired[0].evidence["family"], "network");
    }

    #[test]
    fn several_members_decided_in_one_minute_are_several_detections_in_tier_order() {
        let mut method = RobustZ::new(&method_params());
        let ig: Vec<ReplayMessage> = (0..12)
            .flat_map(|index| {
                let (first, second) = CYCLE[index % CYCLE.len()];
                served(
                    after(index),
                    50_000 + index * 100,
                    &[(IG01, first), (IG02, second)],
                )
            })
            .collect();
        let mut messages = [baseline(12), ig].concat();
        messages.extend(served(after(12), 10_000, &[(TOMCAT02, 20), (IG01, 20)]));
        let mut messages = in_order(messages);
        messages.push(metric(MG01, USER_TIME, after(13), 40.0));
        let fired = feed(&mut method, &messages);
        let expected = [(after(13), Some(IG02)), (after(13), Some(TOMCAT))];
        assert_eq!(when_and_where(&fired), expected);
        let again = feed(&mut RobustZ::new(&method_params()), &messages);
        assert_eq!(format!("{again:?}"), format!("{fired:?}"), "the same twice");
    }

    // The experiment files.

    const FLOOR1: &str = include_str!("../../experiments/robust-z-z20-k3-w30-rise5-floor1.toml");
    /// Each file of step 5 with its gap limit and its share z, None for a rule it has not.
    const STEP5: [(&str, Option<f64>, Option<f64>); 5] = [
        (
            include_str!("../../experiments/robust-z-floor1-gap500.toml"),
            Some(500.0),
            None,
        ),
        (
            include_str!("../../experiments/robust-z-floor1-share10.toml"),
            None,
            Some(10.0),
        ),
        (
            include_str!("../../experiments/robust-z-floor1-gap500-share10.toml"),
            Some(500.0),
            Some(10.0),
        ),
        (
            include_str!("../../experiments/robust-z-floor1-gap250-share5.toml"),
            Some(250.0),
            Some(5.0),
        ),
        (
            include_str!("../../experiments/robust-z-floor1-gap1000-share20.toml"),
            Some(1000.0),
            Some(20.0),
        ),
    ];

    pub(crate) fn detector_section(text: &str) -> Json {
        let table: toml::Table = text.parse().unwrap();
        serde_json::to_value(table).unwrap()["detector"].clone()
    }

    pub(crate) fn parsed(text: &str) -> RobustZParams {
        let config = json!({"name": "x", "detector": detector_section(text)});
        match crate::detector::parse_config(&config.to_string()) {
            Ok(Some(DetectorConfig::RobustZ(params))) => *params,
            other => panic!("expected robust_z, got {other:?}"),
        }
    }

    /// The floor1 section with the network rules of step 5: the gap limit and the share z
    /// given, each rule left out without its value.
    fn step5_section(limit: Option<f64>, z: Option<f64>) -> Json {
        let tiers = json!({
            "IG": ["IG01", "IG02"], "MG": ["MG01", "MG02"],
            "Tomcat": ["Tomcat01", "Tomcat02", "Tomcat03", "Tomcat04"],
            "dockerA": ["dockerA1", "dockerA2"], "dockerB": ["dockerB1", "dockerB2"],
        });
        let mut section = detector_section(FLOOR1);
        if let Some(limit) = limit {
            section["edge_gap"] = json!({"family": "network", "limit_ms": limit,
                "min_calls": 10, "min_edges": 2, "pairing_minutes": 10});
        }
        if let Some(z) = z {
            section["tier_share"] = json!({"family": "network", "z_min": z,
                "window_minutes": 30, "min_points": 10, "min_tier_spans": 20, "tiers": tiers});
        }
        section
    }

    #[test]
    fn the_step_5_experiments_are_the_floor1_one_with_the_network_rules_of_2026_12_16() {
        for (text, limit, z) in STEP5 {
            assert_eq!(
                detector_section(text),
                step5_section(limit, z),
                "{limit:?} {z:?}"
            );
            let params = parsed(text);
            assert_eq!(params.edge_gap.is_some(), limit.is_some());
            assert_eq!(params.tier_share.is_some(), z.is_some());
        }
    }

    #[test]
    fn an_experiment_without_the_network_rules_reads_spans_as_before_them() {
        let params = parsed(FLOOR1);
        assert_eq!((&params.edge_gap, &params.tier_share), (&None, &None));
        let row = metric(MG01, USER_TIME, T + 2 * MINUTE, 40.0);
        let mut spans = calls((IG01, TOMCAT), T, (0, 10), 600);
        spans.extend(calls((IG02, TOMCAT), T, (100, 10), 600));
        spans.extend(served(T, 1_000, &[(TOMCAT02, 30)]));
        let mut with_spans = RobustZ::new(&params);
        assert_eq!(feed(&mut with_spans, &in_order(spans)), []);
        assert_eq!(feed(&mut with_spans, std::slice::from_ref(&row)), []);
        let mut row_alone = RobustZ::new(&params);
        assert_eq!(feed(&mut row_alone, &[row]), []);
        assert_eq!(with_spans, row_alone, "the spans kept nothing");
        assert_eq!(with_spans.unpaired_spans(), None);
    }

    #[test]
    fn with_the_network_rules_the_z_evidence_is_the_one_written_before_them_byte_for_byte() {
        let mut params = params();
        params.edge_gap = Some(edge_gap_params());
        params.tier_share = Some(tier_share_params());
        let fired = crate::robust_z::tests::cpu_fault_evidence_with(RobustZ::new(&params));
        assert_eq!(
            fired.evidence.to_string(),
            crate::robust_z::tests::CPU_FAULT_EVIDENCE
        );
    }
}
