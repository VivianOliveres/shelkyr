//! The rise rules of the `robust_z` method (`.claude/decisions/architecture.md`, 2026-12-15,
//! "Disk space is detected by a rise of the percentage used"): a filesystem fills in one step,
//! and its two readings of one quantity could never meet the agreement of the z rule. The same
//! mechanism reads the disk I/O volume (2026-12-16, "Disk I/O is detected by a rise of the
//! read-plus-write volume").
//!
//! `rise` is one table, the form of the files replayed before the second rule, or an array of
//! tables (`[[detector.rise]]`), not empty. Each rule has its own `family`, `suffix`,
//! `rise_min` and `within_minutes`, its own series and its own evidence: a rule of a single
//! table and the same rule first in an array decide and write the same. The parameters refuse
//! two rules of one family and two suffixes of which one ends with the other, so a KPI name is
//! read by one rule at most; the method hands a row to the first rule of the array that reads
//! it. What follows is one rule.
//!
//! - A `metric_container` row whose `kpi_name` ends with `suffix` is a point of a rise series
//!   (`cmdb_id`, `kpi_name`), read as the z series are: its time is the envelope's event time,
//!   a non-finite value is not a point (`robust_z.rs` drops it before any rule), and a point
//!   whose event time is not after its series' last point is ignored, neither tested nor
//!   stored.
//! - The point at event time t decides its component faulty when
//!   `value - lowest >= rise_min`, `lowest` being the lowest value of its series' points with
//!   event time in `[t - within_minutes, t)`: `t - within_minutes` included, t itself
//!   excluded. With no earlier point in those minutes, the point decides nothing. One reading
//!   is enough: no agreement, no z, no history beyond that one earlier point. Points older
//!   than the window are dropped. Of equal lowest values, the earliest is named.
//! - Only a rise decides: a drop (the fault ending) does not, and a level held after a step
//!   decides again only while its low point is still in the window, which extends the open
//!   episode and writes nothing.
//!
//! The decision carries the rule's `family` and goes through the episodes of the method
//! (`robust_z.rs`).
//! Nothing here reads the wall clock; the maps are ordered.

use std::collections::{BTreeMap, VecDeque};
use std::fmt;

use serde::de::value::{MapAccessDeserializer, SeqAccessDeserializer};
use serde::de::{MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::{Value as Json, json};

use crate::consumer::rfc3339;
use crate::message::MetricContainer;
use crate::robust_z::{MS_PER_MINUTE, ParamsError, Point, count, name, positive};

/// The rule of the rise decisions, in their evidence.
const RULE: &str = "rise";

/// One rise rule of a `robust_z` experiment: the `[detector.rise]` table, or one table of its
/// array.
#[derive(Clone, Debug, PartialEq)]
pub struct RiseParams {
    /// The family its decisions carry; not the name of a family of `families` nor another
    /// rise rule's.
    pub family: String,
    /// A KPI name ending with it is read by this rule; it overlaps no entry of `families` nor
    /// another rise rule's suffix.
    pub suffix: String,
    /// The rise that decides, in the series' unit; above 0.
    pub rise_min: f64,
    /// How far before a point its lowest earlier value is looked for; at least 1.
    pub within_minutes: u32,
}

/// The table as written, every value checked by `TryFrom` so that a refusal names its key.
#[derive(Deserialize)]
#[serde(
    deny_unknown_fields,
    expecting = "rise as a table of family, suffix, rise_min and within_minutes"
)]
pub(crate) struct RawRise {
    family: Json,
    suffix: Json,
    rise_min: Json,
    within_minutes: Json,
}

/// `rise` as written: one table, the form of the files replayed before a rise could be an
/// array, or an array of tables (`[[detector.rise]]`), in its order.
pub(crate) struct RawRises(Vec<RawRise>);

impl<'de> Deserialize<'de> for RawRises {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(RawRisesVisitor)
    }
}

struct RawRisesVisitor;

impl<'de> Visitor<'de> for RawRisesVisitor {
    type Value = RawRises;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str(
            "rise as a table of family, suffix, rise_min and within_minutes, or an array of \
             such tables",
        )
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<RawRises, A::Error> {
        RawRise::deserialize(MapAccessDeserializer::new(map)).map(|rise| RawRises(vec![rise]))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<RawRises, A::Error> {
        Vec::<RawRise>::deserialize(SeqAccessDeserializer::new(seq)).map(RawRises)
    }
}

impl RawRises {
    /// The rules, each value checked; an empty array is refused.
    pub(crate) fn rules(self) -> Result<Vec<RiseParams>, ParamsError> {
        if self.0.is_empty() {
            return Err(ParamsError::NoRise);
        }
        self.0.into_iter().map(RiseParams::try_from).collect()
    }
}

impl TryFrom<RawRise> for RiseParams {
    type Error = ParamsError;

    fn try_from(raw: RawRise) -> Result<Self, ParamsError> {
        Ok(Self {
            family: name(&raw.family, "rise.family")?,
            suffix: name(&raw.suffix, "rise.suffix")?,
            rise_min: positive(&raw.rise_min, "rise.rise_min")?,
            within_minutes: count(&raw.within_minutes, "rise.within_minutes", 1)?,
        })
    }
}

impl RiseParams {
    /// The rule beside the z families and the rise rules before it in the array: its family is
    /// none of theirs, so that a detection's family says which rule decided, and its suffix
    /// overlaps none of their entries and suffixes (neither ends with the other), so that a KPI
    /// name is read by one rule only.
    pub(crate) fn check_against(
        &self,
        families: &BTreeMap<String, Vec<String>>,
        earlier: &[RiseParams],
    ) -> Result<(), ParamsError> {
        if families.contains_key(&self.family) {
            return Err(ParamsError::RiseFamilyTaken(self.family.clone()));
        }
        if earlier.iter().any(|rule| rule.family == self.family) {
            return Err(ParamsError::RiseFamilyTwice(self.family.clone()));
        }
        let overlap = families
            .iter()
            .flat_map(|(family, entries)| entries.iter().map(move |entry| (family, entry)))
            .find(|(_, entry)| self.overlaps(entry));
        if let Some((family, entry)) = overlap {
            return Err(ParamsError::RiseOverlap {
                suffix: self.suffix.clone(),
                family: family.clone(),
                entry: entry.clone(),
            });
        }
        match earlier.iter().find(|rule| self.overlaps(&rule.suffix)) {
            None => Ok(()),
            Some(rule) => Err(ParamsError::RiseRulesOverlap {
                suffix: self.suffix.clone(),
                other: rule.suffix.clone(),
                family: rule.family.clone(),
            }),
        }
    }

    /// Whether `suffix` ends with this rule's suffix, or this rule's with it.
    fn overlaps(&self, suffix: &str) -> bool {
        suffix.ends_with(self.suffix.as_str()) || self.suffix.ends_with(suffix)
    }
}

/// The rule, with the recent points of each of its series.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Rise {
    params: RiseParams,
    within_ms: i64,
    /// (component, KPI name) to its (event time, value) points, in increasing event time, none
    /// older than the window before the latest.
    series: BTreeMap<(String, String), VecDeque<(i64, f64)>>,
}

impl Rise {
    pub(crate) fn new(params: &RiseParams) -> Self {
        Self {
            params: params.clone(),
            within_ms: i64::from(params.within_minutes) * MS_PER_MINUTE,
            series: BTreeMap::new(),
        }
    }

    pub(crate) fn family(&self) -> &str {
        &self.params.family
    }

    /// Whether this rule reads the series of `kpi_name`.
    pub(crate) fn watches(&self, kpi_name: &str) -> bool {
        kpi_name.ends_with(self.params.suffix.as_str())
    }

    /// The evidence of a decision when the point of `row` rises at least `rise_min` above the
    /// lowest earlier point of its series in the window; the point is then stored.
    pub(crate) fn decides(&mut self, row: &MetricContainer, point: Point) -> Option<Json> {
        let key = (row.cmdb_id.clone(), row.kpi_name.clone());
        let points = self.series.entry(key).or_default();
        let lowest = read_rise_point(points, self.within_ms, (point.event_ms, point.value))??;
        (point.value - lowest.1 >= self.params.rise_min)
            .then(|| self.evidence(&row.kpi_name, point, lowest))
    }

    fn evidence(&self, kpi_name: &str, point: Point, lowest: (i64, f64)) -> Json {
        let (lowest_ms, lowest) = lowest;
        json!({
            "family": self.params.family,
            "rule": RULE,
            "kpi_name": kpi_name,
            "value": point.value,
            "event_time": rfc3339(point.event_ms),
            "lowest": lowest,
            "lowest_event_time": rfc3339(lowest_ms),
            "rise": point.value - lowest,
            "rise_min": self.params.rise_min,
            "within_minutes": self.params.within_minutes,
            "decided_at": rfc3339(point.clock_ms),
        })
    }
}

/// The point (event time, value) read into the series `points` of a rise, `within_ms` its
/// window: None when it is not after the series' last point (no reading, nothing stored);
/// else the lowest earlier point with event time in `[t - within, t)`, None when there is
/// none. The points older than the window are dropped, then the point is stored. The one
/// definition of the rise's window: the rise rules here and the rise statistic of the rule
/// levels (`rule_levels.rs`) read it.
pub(crate) fn read_rise_point(
    points: &mut VecDeque<(i64, f64)>,
    within_ms: i64,
    (event_ms, value): (i64, f64),
) -> Option<Option<(i64, f64)>> {
    if points.back().is_some_and(|(last, _)| *last >= event_ms) {
        return None;
    }
    let oldest = event_ms.saturating_sub(within_ms);
    while points.front().is_some_and(|(at, _)| *at < oldest) {
        points.pop_front();
    }
    let lowest = lowest(points);
    points.push_back((event_ms, value));
    Some(lowest)
}

/// The (event time, value) of the lowest of `points`, the earliest of equal ones; None when
/// there is none.
fn lowest(points: &VecDeque<(i64, f64)>) -> Option<(i64, f64)> {
    points
        .iter()
        .copied()
        .reduce(|low, point| if point.1 < low.1 { point } else { low })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detector::{DetectorConfig, Fired, parse_config};
    use crate::message::ReplayMessage;
    use crate::robust_z::tests::{
        AFTER, MINUTE, SECOND, SPIKE, T, TOMCAT, USER_TIME, config_of, feed, metric, params,
        refused, section, tomcat_at, warmed_with,
    };
    use crate::robust_z::{EpisodeKey, RobustZ, RobustZParams};

    /// No event time decides.
    const NONE: [i64; 0] = [];
    const IG02: &str = "IG02";
    const IG01: &str = "IG01";
    const FS_CAPACITY: &str = "OSLinux-OSLinux_FILESYSTEM_-tomcat_FSCapacity";
    const FS_CAPACITY_HOME: &str = "OSLinux-OSLinux_FILESYSTEM_-home_FSCapacity";
    const CPU_ONLY: &str = r#"{"cpu": ["CPU_CPU_CPUUserTime", "_JVM_CPULoad"]}"#;

    fn rise_params() -> RiseParams {
        RiseParams {
            family: "disk_space".into(),
            suffix: "_FSCapacity".into(),
            rise_min: 5.0,
            within_minutes: 5,
        }
    }

    // The table.

    fn rise_table() -> Json {
        json!({"family": "disk_space", "suffix": "_FSCapacity", "rise_min": 5.0, "within_minutes": 5})
    }

    /// The test section without its disk space family, with `table` as its rise table.
    fn with_table(table: Json) -> Json {
        let families = serde_json::from_str(CPU_ONLY).unwrap();
        section(&[("families", Some(families)), ("rise", Some(table))])
    }

    /// The test section with the rise table, `key` set to `value` (None removes it).
    fn with_rise_key(key: &str, value: Option<Json>) -> Json {
        let mut table = rise_table();
        match value {
            Some(value) => table[key] = value,
            None => drop(table.as_object_mut().unwrap().remove(key)),
        }
        with_table(table)
    }

    fn read_rise(section: &Json) -> Vec<RiseParams> {
        match config_of(section) {
            Ok(Some(DetectorConfig::RobustZ(read))) => read.rise,
            other => panic!("{section}: expected robust_z, got {other:?}"),
        }
    }

    fn refused_section(section: &Json) -> String {
        let families = section["families"].clone();
        let rise = section.get("rise").cloned();
        refused(&[("families", Some(families)), ("rise", rise)])
    }

    #[test]
    fn the_rise_table_is_read_with_its_values_and_is_optional() {
        assert_eq!(read_rise(&with_table(rise_table())), [rise_params()]);
        assert_eq!(read_rise(&section(&[])), []);
    }

    #[test]
    fn each_invalid_rise_value_is_refused_naming_its_key() {
        let invalid = [
            (
                "rise_min",
                vec![json!(0), json!(-1.5), json!("5"), json!(null)],
            ),
            (
                "within_minutes",
                vec![json!(0), json!(1.5), json!(-1), json!("5")],
            ),
            ("family", vec![json!(""), json!(3), json!(null)]),
            ("suffix", vec![json!(""), json!(["_FSCapacity"])]),
        ];
        let cases = invalid
            .into_iter()
            .flat_map(|(key, values)| values.into_iter().map(move |value| (key, value)));
        for (key, value) in cases {
            let message = refused_section(&with_rise_key(key, Some(value.clone())));
            let expected = format!("rise.{key} = {value}: expected");
            assert!(message.starts_with(&expected), "{message}");
        }
    }

    #[test]
    fn the_lowest_rise_values_allowed_are_accepted() {
        let mut table = rise_table();
        table["rise_min"] = json!(0.001);
        table["within_minutes"] = json!(1);
        let read = read_rise(&with_table(table)).remove(0);
        assert_eq!((read.rise_min, read.within_minutes), (0.001, 1));
    }

    #[test]
    fn an_unknown_or_missing_rise_key_or_a_table_of_another_form_is_refused() {
        let message = refused_section(&with_rise_key("rise_mni", Some(json!(5))));
        assert!(message.contains("unknown field `rise_mni`"), "{message}");
        let message = refused_section(&with_rise_key("suffix", None));
        assert!(message.contains("missing field `suffix`"), "{message}");
        for table in [json!(null), json!("_FSCapacity")] {
            let message = refused_section(&with_table(table));
            let expected = "expected rise as a table of family, suffix, rise_min and \
                            within_minutes, or an array of such tables";
            assert!(message.ends_with(expected), "{message}");
        }
    }

    // The array of tables.

    const READ_WRITE: &str = "LOCALDISK-sdb_DSKReadWrite";

    fn disk_io_params() -> RiseParams {
        RiseParams {
            family: "disk_io".into(),
            suffix: READ_WRITE.into(),
            rise_min: 20_000.0,
            within_minutes: 5,
        }
    }

    fn disk_io_table() -> Json {
        json!({"family": "disk_io", "suffix": READ_WRITE, "rise_min": 20_000.0, "within_minutes": 5})
    }

    #[test]
    fn an_array_of_rise_tables_is_read_as_its_rules_in_its_order() {
        let both = with_table(json!([rise_table(), disk_io_table()]));
        assert_eq!(read_rise(&both), [rise_params(), disk_io_params()]);
        let reversed = with_table(json!([disk_io_table(), rise_table()]));
        assert_eq!(read_rise(&reversed), [disk_io_params(), rise_params()]);
        let one = with_table(json!([rise_table()]));
        assert_eq!(read_rise(&one), [rise_params()], "an array of one");
    }

    #[test]
    fn an_empty_rise_array_is_refused() {
        let message = refused_section(&with_table(json!([])));
        assert!(
            message.starts_with("rise is empty: expected at least one table"),
            "{message}"
        );
    }

    #[test]
    fn a_rise_array_holding_a_value_of_another_form_or_an_invalid_table_is_refused() {
        for element in [json!(null), json!("_FSCapacity"), json!(5)] {
            let message = refused_section(&with_table(json!([rise_table(), element])));
            let expected =
                "expected rise as a table of family, suffix, rise_min and within_minutes";
            assert!(message.ends_with(expected), "{message}");
        }
        let mut misspelt = disk_io_table();
        misspelt["rise_mni"] = json!(5);
        let message = refused_section(&with_table(json!([rise_table(), misspelt])));
        assert!(message.contains("unknown field `rise_mni`"), "{message}");
        let mut invalid = disk_io_table();
        invalid["rise_min"] = json!(0);
        let message = refused_section(&with_table(json!([rise_table(), invalid])));
        assert!(
            message.starts_with("rise.rise_min = 0: expected"),
            "{message}"
        );
    }

    /// The test section with the disk space rule, then `second`, as its rise array.
    fn with_second(second: Json) -> Json {
        with_table(json!([rise_table(), second]))
    }

    #[test]
    fn two_rise_rules_of_one_family_are_refused_naming_it() {
        let mut second = disk_io_table();
        second["family"] = json!("disk_space");
        let message = refused_section(&with_second(second));
        let expected = "rise.family = disk_space is the family of two rise rules: expected";
        assert!(message.starts_with(expected), "{message}");
    }

    #[test]
    fn a_suffix_overlapping_another_rise_rule_s_either_way_is_refused_naming_both() {
        let cases = [
            ("_FSCapacity", "_FSCapacity"),
            ("Capacity", "_FSCapacity"),
            ("-tomcat_FSCapacity", "_FSCapacity"),
        ];
        for (suffix, other) in cases {
            let mut second = disk_io_table();
            second["suffix"] = json!(suffix);
            let message = refused_section(&with_second(second));
            let expected = format!(
                "rise.suffix = {suffix} and suffix {other} of the rise rule of family disk_space: \
                 one ends with the other"
            );
            assert!(message.starts_with(&expected), "{message}");
        }
    }

    #[test]
    fn each_rule_of_a_rise_array_is_checked_against_families() {
        let mut second = disk_io_table();
        second["family"] = json!("cpu");
        let message = refused_section(&with_second(second));
        let expected = "rise.family = cpu is the name of a family of families";
        assert!(message.starts_with(expected), "{message}");
        let mut second = disk_io_table();
        second["suffix"] = json!("_JVM_CPULoad");
        let message = refused_section(&with_second(second));
        let expected = "rise.suffix = _JVM_CPULoad and entry _JVM_CPULoad of family cpu: one ends";
        assert!(message.starts_with(expected), "{message}");
    }

    #[test]
    fn a_suffix_overlapping_an_entry_of_families_either_way_is_refused_naming_both() {
        let cases = [
            ("_FSCapacity", "_FSCapacity"),
            ("Capacity", "_FSCapacity"),
            ("-tomcat_FSCapacity", "_FSCapacity"),
        ];
        for (suffix, entry) in cases {
            let mut section = with_rise_key("suffix", Some(json!(suffix)));
            section["families"]["disk_used"] = json!(["_FSUsedSpace", entry]);
            let message = refused_section(&section);
            let expected = format!(
                "rise.suffix = {suffix} and entry {entry} of family disk_used: one ends with the other"
            );
            assert!(message.starts_with(&expected), "{message}");
        }
    }

    #[test]
    fn a_rise_family_named_as_a_family_of_families_is_refused() {
        let mut section = with_table(rise_table());
        section["families"]["disk_space"] = json!(["_FSUsedSpace"]);
        let message = refused_section(&section);
        assert!(
            message.starts_with("rise.family = disk_space is the name of a family of families"),
            "{message}"
        );
        section["rise"]["family"] = json!("disk_fill");
        assert_eq!(read_rise(&section).len(), 1, "no overlap, another name");
    }

    #[test]
    fn families_stay_required_beside_a_rise_table() {
        let mut section = with_table(rise_table());
        section["families"] = json!({});
        assert!(refused_section(&section).contains("families is empty"));
        drop(section.as_object_mut().unwrap().remove("families"));
        let message = match config_of(&section) {
            Err(crate::detector::ConfigError::Invalid(message)) => message,
            other => panic!("expected Invalid, got {other:?}"),
        };
        assert!(message.contains("missing field `families`"), "{message}");
    }

    // The rule, on one series.

    fn row(component: &str, value: f64) -> MetricContainer {
        MetricContainer {
            timestamp: 0,
            cmdb_id: component.into(),
            kpi_name: FS_CAPACITY.into(),
            value,
        }
    }

    /// The event times among `points` (component, event time, value) that decide, the clock
    /// being the event time.
    fn deciding(rise: &mut Rise, points: &[(&str, i64, f64)]) -> Vec<i64> {
        points
            .iter()
            .filter_map(|(component, at, value)| {
                let point = Point {
                    event_ms: *at,
                    clock_ms: *at,
                    value: *value,
                };
                rise.decides(&row(component, *value), point).map(|_| *at)
            })
            .collect()
    }

    /// The same on IG02 alone, with a fresh rule.
    fn deciding_on_ig02(points: &[(i64, f64)]) -> Vec<i64> {
        let points: Vec<(&str, i64, f64)> = points
            .iter()
            .map(|(at, value)| (IG02, *at, *value))
            .collect();
        deciding(&mut Rise::new(&rise_params()), &points)
    }

    #[test]
    fn a_rise_of_exactly_rise_min_decides_and_just_under_does_not() {
        let at = T + MINUTE;
        assert_eq!(deciding_on_ig02(&[(T, 10.0), (at, 15.0)]), [at]);
        assert_eq!(
            deciding_on_ig02(&[(T, 10.0), (at, 15.0_f64.next_down())]),
            NONE
        );
    }

    #[test]
    fn a_low_point_at_exactly_t_minus_within_counts_and_one_just_older_does_not() {
        let at = T + 5 * MINUTE;
        assert_eq!(deciding_on_ig02(&[(T, 10.0), (at, 20.0)]), [at]);
        let mut rise = Rise::new(&rise_params());
        assert_eq!(
            deciding(&mut rise, &[(IG02, T, 10.0), (IG02, at + 1, 20.0)]),
            NONE
        );
        let kept = &rise.series[&(IG02.to_owned(), FS_CAPACITY.to_owned())];
        assert_eq!(
            kept.iter().collect::<Vec<_>>(),
            [&(at + 1, 20.0)],
            "older dropped"
        );
    }

    #[test]
    fn the_rise_is_against_the_lowest_point_of_the_window_not_the_previous_one() {
        // A ramp of 2 + 2 + 2 points over 4 minutes: 6 above its lowest at the third step.
        let ramp = [
            (T, 10.0),
            (T + 80 * SECOND, 12.0),
            (T + 160 * SECOND, 14.0),
            (T + 240 * SECOND, 16.0),
        ];
        assert_eq!(deciding_on_ig02(&ramp), [T + 240 * SECOND]);
        // Nor the first one: 3 above the first, 2 above the previous, 5 above the lowest.
        let dip = [
            (T, 12.0),
            (T + MINUTE, 10.0),
            (T + 2 * MINUTE, 13.0),
            (T + 3 * MINUTE, 15.0),
        ];
        assert_eq!(deciding_on_ig02(&dip), [T + 3 * MINUTE]);
    }

    #[test]
    fn a_drop_decides_nothing() {
        assert_eq!(deciding_on_ig02(&[(T, 89.0), (T + 2 * MINUTE, 15.0)]), NONE);
    }

    #[test]
    fn no_earlier_point_in_the_window_decides_nothing() {
        assert_eq!(deciding_on_ig02(&[(T, 89.0)]), NONE);
        assert_eq!(deciding_on_ig02(&[(T, 10.0), (T + 6 * MINUTE, 89.0)]), NONE);
    }

    #[test]
    fn a_point_not_after_its_series_last_is_ignored() {
        let last = T + 2 * MINUTE;
        let mut rise = Rise::new(&rise_params());
        let points = [
            (IG02, T, 10.0),
            (IG02, last, 11.0),
            (IG02, last, 89.0),
            (IG02, last - MINUTE, 89.0),
        ];
        assert_eq!(deciding(&mut rise, &points), NONE);
        let kept = &rise.series[&(IG02.to_owned(), FS_CAPACITY.to_owned())];
        assert_eq!(kept.iter().collect::<Vec<_>>(), [&(T, 10.0), &(last, 11.0)]);
    }

    #[test]
    fn a_level_held_after_a_step_decides_again_only_while_its_low_point_is_in_the_window() {
        let held = [
            (T, 15.0),
            (T + 2 * MINUTE, 89.0),
            (T + 4 * MINUTE, 89.1),
            (T + 6 * MINUTE, 89.2),
        ];
        assert_eq!(deciding_on_ig02(&held), [T + 2 * MINUTE, T + 4 * MINUTE]);
    }

    #[test]
    fn a_series_is_its_component_and_its_kpi_name() {
        let mut rise = Rise::new(&rise_params());
        let points = [(IG02, T, 10.0), (IG01, T + MINUTE, 20.0)];
        assert_eq!(deciding(&mut rise, &points), NONE, "two components");
        let at = T + MINUTE;
        let home = Point {
            event_ms: at,
            clock_ms: at,
            value: 20.0,
        };
        let mut other = row(IG02, 20.0);
        other.kpi_name = FS_CAPACITY_HOME.into();
        assert_eq!(rise.decides(&other, home), None, "two KPI names");
    }

    #[test]
    fn of_equal_lowest_values_the_earliest_is_named() {
        let mut rise = Rise::new(&rise_params());
        for (at, value) in [(T, 10.0), (T + MINUTE, 10.0)] {
            assert_eq!(
                rise.decides(
                    &row(IG02, value),
                    Point {
                        event_ms: at,
                        clock_ms: at,
                        value
                    }
                ),
                None
            );
        }
        let at = T + 2 * MINUTE;
        let point = Point {
            event_ms: at,
            clock_ms: at,
            value: 16.0,
        };
        let evidence = rise.decides(&row(IG02, 16.0), point).unwrap();
        assert_eq!(evidence["lowest_event_time"], "2021-03-04T02:00:00.000Z");
    }

    // The rule in the method.

    /// The test parameters with one agreeing series, CPU and memory families only, the rise
    /// rule, grouped by `key`.
    fn method_params(key: EpisodeKey) -> RobustZParams {
        let mut params = params();
        params.agreeing_series = 1;
        params.episode_key = key;
        drop(params.families.remove("disk_space"));
        params.rise = vec![rise_params()];
        params
    }

    /// What a rise on Tomcat01 at AFTER, then a CPU spike 5 minutes later, open under `key`.
    fn rise_then_cpu(key: EpisodeKey) -> Vec<(i64, Option<String>)> {
        let mut method = warmed_with(&method_params(key), &[(TOMCAT, USER_TIME)]);
        let rows = [
            metric(TOMCAT, FS_CAPACITY, AFTER - MINUTE, 15.4),
            metric(TOMCAT, FS_CAPACITY, AFTER, 89.3),
            metric(TOMCAT, USER_TIME, AFTER + 5 * MINUTE, SPIKE),
        ];
        feed(&mut method, &rows)
            .into_iter()
            .map(|fired| (fired.detected_at_ms, fired.component))
            .collect()
    }

    #[test]
    fn under_component_a_rise_shares_the_episode_of_its_component() {
        assert_eq!(rise_then_cpu(EpisodeKey::Component), [tomcat_at(AFTER)]);
    }

    #[test]
    fn under_component_family_a_rise_has_an_episode_of_its_own_family() {
        let opened = rise_then_cpu(EpisodeKey::ComponentFamily);
        assert_eq!(opened, [tomcat_at(AFTER), tomcat_at(AFTER + 5 * MINUTE)]);
    }

    #[test]
    fn a_non_finite_value_is_not_a_rise_point() {
        let mut method = RobustZ::new(&method_params(EpisodeKey::ComponentFamily));
        let at = T + MINUTE;
        let mut rows = vec![metric(IG02, FS_CAPACITY, T, 10.0)];
        for odd in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            rows.push(metric(IG02, FS_CAPACITY, at, odd));
        }
        rows.push(metric(IG02, FS_CAPACITY, at, 20.0));
        let fired = feed(&mut method, &rows);
        assert_eq!(
            fired
                .iter()
                .map(|fired| fired.detected_at_ms)
                .collect::<Vec<_>>(),
            [at]
        );
    }

    #[test]
    fn rise_evidence_names_the_rule_the_point_its_low_point_and_the_parameters() {
        let mut method = RobustZ::new(&method_params(EpisodeKey::ComponentFamily));
        let rows = [
            metric(IG02, FS_CAPACITY, T, 15.5),
            metric(IG02, FS_CAPACITY, T + 2 * MINUTE, 89.25),
        ];
        let fired: Vec<Fired> = rows
            .iter()
            .flat_map(|row| method.observe(row.event_time_ms + 250, row))
            .collect();
        let expected = json!({
            "family": "disk_space",
            "rule": "rise",
            "episode_key": "component_family",
            "kpi_name": FS_CAPACITY,
            "value": 89.25,
            "event_time": "2021-03-04T02:02:00.000Z",
            "lowest": 15.5,
            "lowest_event_time": "2021-03-04T02:00:00.000Z",
            "rise": 73.75,
            "rise_min": 5.0,
            "within_minutes": 5,
            "decided_at": "2021-03-04T02:02:00.250Z",
        });
        assert_eq!(fired.len(), 1);
        assert_eq!(
            (fired[0].detected_at_ms, &fired[0].evidence),
            (T + 2 * MINUTE + 250, &expected)
        );
    }

    // Two rules in the method.

    const READ_WRITE_KPI: &str = "OSLinux-OSLinux_LOCALDISK_LOCALDISK-sdb_DSKReadWrite";

    /// The method parameters with two rise rules: disk space, then disk I/O.
    fn two_rule_params(key: EpisodeKey) -> RobustZParams {
        let mut params = method_params(key);
        params.rise = vec![rise_params(), disk_io_params()];
        params
    }

    /// On Tomcat01: the filesystem steps at AFTER, the disk volume jumps 2 minutes later, then
    /// both again inside the quiet period, each still above its low point.
    fn space_then_io() -> [ReplayMessage; 6] {
        [
            metric(TOMCAT, FS_CAPACITY, AFTER - MINUTE, 15.4),
            metric(TOMCAT, READ_WRITE_KPI, AFTER - MINUTE, 300.0),
            metric(TOMCAT, FS_CAPACITY, AFTER, 89.3),
            metric(TOMCAT, READ_WRITE_KPI, AFTER + 2 * MINUTE, 60_000.0),
            metric(TOMCAT, FS_CAPACITY, AFTER + 3 * MINUTE, 89.4),
            metric(TOMCAT, READ_WRITE_KPI, AFTER + 4 * MINUTE, 61_000.0),
        ]
    }

    /// The (clock, family, KPI name, rise_min) of each detection.
    fn decided(fired: &[Fired]) -> Vec<(i64, Json, Json, Json)> {
        let field = |fired: &Fired, key: &str| fired.evidence[key].clone();
        fired
            .iter()
            .map(|fired| {
                let named = (field(fired, "family"), field(fired, "kpi_name"));
                (
                    fired.detected_at_ms,
                    named.0,
                    named.1,
                    field(fired, "rise_min"),
                )
            })
            .collect()
    }

    /// A detection as `decided` gives it.
    fn decision(at: i64, family: &str, kpi_name: &str, rise_min: f64) -> (i64, Json, Json, Json) {
        (at, json!(family), json!(kpi_name), json!(rise_min))
    }

    #[test]
    fn two_rise_rules_each_decide_on_their_own_series_with_their_own_family_and_evidence() {
        let mut method = RobustZ::new(&two_rule_params(EpisodeKey::ComponentFamily));
        let fired = feed(&mut method, &space_then_io());
        let expected = [
            decision(AFTER, "disk_space", FS_CAPACITY, 5.0),
            decision(AFTER + 2 * MINUTE, "disk_io", READ_WRITE_KPI, 20_000.0),
        ];
        assert_eq!(decided(&fired), expected);
        let evidence = json!({
            "family": "disk_io",
            "rule": "rise",
            "episode_key": "component_family",
            "kpi_name": READ_WRITE_KPI,
            "value": 60_000.0,
            "event_time": "2021-03-04T02:36:00.000Z",
            "lowest": 300.0,
            "lowest_event_time": "2021-03-04T02:33:00.000Z",
            "rise": 59_700.0,
            "rise_min": 20_000.0,
            "within_minutes": 5,
            "decided_at": "2021-03-04T02:36:00.000Z",
        });
        assert_eq!(fired[1].evidence, evidence);
    }

    #[test]
    fn one_rise_rule_s_series_never_feeds_the_other() {
        let mut method = RobustZ::new(&two_rule_params(EpisodeKey::ComponentFamily));
        // A disk volume up by 10, twice the disk space rule's rise_min: under its own 20,000.
        let rows = [
            metric(TOMCAT, READ_WRITE_KPI, AFTER - MINUTE, 300.0),
            metric(TOMCAT, READ_WRITE_KPI, AFTER, 310.0),
            metric(TOMCAT, FS_CAPACITY, AFTER, 15.4),
            metric(TOMCAT, FS_CAPACITY, AFTER + MINUTE, 89.3),
        ];
        let fired = feed(&mut method, &rows);
        assert_eq!(
            decided(&fired),
            [decision(AFTER + MINUTE, "disk_space", FS_CAPACITY, 5.0)]
        );
        let kept: Vec<Vec<&(String, String)>> = method
            .rises()
            .iter()
            .map(|rule| rule.series.keys().collect())
            .collect();
        let series = |kpi: &str| (TOMCAT.to_owned(), kpi.to_owned());
        assert_eq!(
            kept,
            [[&series(FS_CAPACITY)], [&series(READ_WRITE_KPI)]],
            "each rule keeps its own series"
        );
    }

    #[test]
    fn two_rise_rules_open_their_own_component_family_episodes() {
        let opened = |key: EpisodeKey| {
            let mut method = RobustZ::new(&two_rule_params(key));
            let fired = feed(&mut method, &space_then_io());
            fired
                .into_iter()
                .map(|fired| (fired.detected_at_ms, fired.component))
                .collect::<Vec<_>>()
        };
        let both = [tomcat_at(AFTER), tomcat_at(AFTER + 2 * MINUTE)];
        assert_eq!(opened(EpisodeKey::ComponentFamily), both);
        assert_eq!(opened(EpisodeKey::Component), [tomcat_at(AFTER)]);
    }

    #[test]
    fn a_row_is_read_by_one_rise_rule_at_most_the_first_of_the_array_that_watches_it() {
        // The parameters refuse two suffixes of which one ends with the other; built by hand,
        // the dispatch alone must still hand a row to one rule, the first in the array.
        let mut params = method_params(EpisodeKey::ComponentFamily);
        let mut fill = rise_params();
        fill.family = "disk_fill".into();
        fill.suffix = "Capacity".into();
        params.rise = vec![rise_params(), fill];
        let mut method = RobustZ::new(&params);
        let rows = [
            metric(IG02, FS_CAPACITY, T, 10.0),
            metric(IG02, FS_CAPACITY, T + MINUTE, 20.0),
        ];
        let fired = feed(&mut method, &rows);
        let expected = [decision(T + MINUTE, "disk_space", FS_CAPACITY, 5.0)];
        assert_eq!(decided(&fired), expected);
        assert!(method.rises()[1].series.is_empty());
    }

    /// The detections of the two rules on `space_then_io`, fresh, as a row would hold them.
    fn two_rule_rows() -> Vec<(i64, Option<String>, String)> {
        let mut method = RobustZ::new(&two_rule_params(EpisodeKey::ComponentFamily));
        let fired = feed(&mut method, &space_then_io());
        let row = |fired: Fired| {
            let evidence = fired.evidence.to_string();
            (fired.detected_at_ms, fired.component, evidence)
        };
        fired.into_iter().map(row).collect()
    }

    #[test]
    fn the_same_stream_twice_gives_byte_identical_detections_under_two_rise_rules() {
        let first = two_rule_rows();
        assert_eq!(first.len(), 2);
        assert_eq!(two_rule_rows(), first);
    }

    // The experiment file and the labelled fault.

    const RISE5: &str = include_str!("../../experiments/robust-z-z20-k3-w30-rise5.toml");
    const W30: &str = include_str!("../../experiments/robust-z-z20-k3-w30.toml");

    fn detector_section(text: &str) -> Json {
        let table: toml::Table = text.parse().unwrap();
        serde_json::to_value(table).unwrap()["detector"].clone()
    }

    #[test]
    fn the_rise5_experiment_is_the_w30_one_with_the_two_decisions_of_2026_12_15() {
        let mut expected = detector_section(W30);
        drop(
            expected["families"]
                .as_object_mut()
                .unwrap()
                .remove("disk_space"),
        );
        expected["episode_key"] = json!("component_family");
        expected["rise"] = rise_table();
        assert_eq!(detector_section(RISE5), expected);
    }

    /// The parameters of the experiment file `text`.
    fn parsed(text: &str) -> RobustZParams {
        let config = json!({"name": "x", "detector": detector_section(text)});
        match parse_config(&config.to_string()) {
            Ok(Some(DetectorConfig::RobustZ(params))) => *params,
            other => panic!("expected robust_z, got {other:?}"),
        }
    }

    fn rise5_params() -> RobustZParams {
        parsed(RISE5)
    }

    /// 2021-03-06T03:00:00Z: a synthetic time on the day of the labelled fault.
    const MARCH_6: i64 = 1_614_999_600_000;

    /// The labelled disk space fault of IG02 (2021-03-06) in production shape: the /tomcat
    /// filesystem read every 120 s, climbing slowly, one step to 89%, held, then back.
    fn ig02_fault() -> Vec<ReplayMessage> {
        let values = [15.40, 15.43, 15.46, 89.28, 89.31, 89.33, 15.57];
        (0_i64..)
            .zip(values)
            .map(|(index, value)| metric(IG02, FS_CAPACITY, MARCH_6 + index * 120 * SECOND, value))
            .collect()
    }

    #[test]
    fn the_labelled_fault_of_ig02_is_one_detection_at_its_step_under_the_rise5_experiment() {
        let fired = feed(&mut RobustZ::new(&rise5_params()), &ig02_fault());
        assert_eq!(fired.len(), 1, "{fired:?}");
        let step = MARCH_6 + 3 * 120 * SECOND;
        assert_eq!(
            (fired[0].detected_at_ms, fired[0].component.as_deref()),
            (step, Some(IG02))
        );
        let evidence = &fired[0].evidence;
        assert_eq!(
            (&evidence["family"], &evidence["value"]),
            (&json!("disk_space"), &json!(89.28))
        );
        assert_eq!(evidence["lowest"], json!(15.43));
        assert_eq!(
            feed(&mut RobustZ::new(&rise5_params()), &ig02_fault()),
            fired
        );
    }

    /// The detection of `ig02_fault` under the rise5 experiment as the single rise table
    /// wrote it before a rise could be an array: the replayed experiments' rows, which must
    /// not move.
    const IG02_FAULT_EVIDENCE: &str = r#"{"decided_at":"2021-03-06T03:06:00.000Z","episode_key":"component_family","event_time":"2021-03-06T03:06:00.000Z","family":"disk_space","kpi_name":"OSLinux-OSLinux_FILESYSTEM_-tomcat_FSCapacity","lowest":15.43,"lowest_event_time":"2021-03-06T03:02:00.000Z","rise":73.85,"rise_min":5.0,"rule":"rise","value":89.28,"within_minutes":5}"#;

    #[test]
    fn the_single_rise_table_writes_the_detection_it_wrote_before_arrays_byte_for_byte() {
        let fired = feed(&mut RobustZ::new(&rise5_params()), &ig02_fault());
        assert_eq!(fired.len(), 1, "{fired:?}");
        assert_eq!(fired[0].evidence.to_string(), IG02_FAULT_EVIDENCE);
        assert_eq!(
            (fired[0].detected_at_ms, fired[0].component.as_deref()),
            (MARCH_6 + 3 * 120 * SECOND, Some(IG02))
        );
    }

    // The experiment files of the disk I/O rule.

    const APACHE03: &str =
        include_str!("../../experiments/robust-z-floor1-gap1000-share20-apache03.toml");
    /// Each file of the disk I/O rule with its rise_min.
    const DISK_IO: [(&str, f64); 2] = [
        (
            include_str!("../../experiments/robust-z-floor1-gap1000-share20-apache03-rw20k.toml"),
            20_000.0,
        ),
        (
            include_str!("../../experiments/robust-z-floor1-gap1000-share20-apache03-rw50k.toml"),
            50_000.0,
        ),
    ];

    #[test]
    fn the_disk_io_experiments_are_the_apache03_one_with_disk_io_as_a_second_rise_rule() {
        for (text, rise_min) in DISK_IO {
            let mut expected = detector_section(APACHE03);
            let families = expected["families"].as_object_mut().unwrap();
            assert!(families.remove("disk_io").is_some());
            let disk_io = json!({"family": "disk_io", "suffix": READ_WRITE, "rise_min": rise_min,
                                 "within_minutes": 5});
            expected["rise"] = json!([expected["rise"], disk_io]);
            assert_eq!(detector_section(text), expected, "{rise_min}");
            assert_eq!(
                expected.to_string().matches("disk_io").count(),
                1,
                "nothing but the rise rule names disk_io"
            );
            let mut rule = disk_io_params();
            rule.rise_min = rise_min;
            assert_eq!(parsed(text).rise, [rise_params(), rule]);
        }
        assert_eq!(parsed(APACHE03).rise, [rise_params()]);
    }

    #[test]
    fn the_disk_space_rule_first_in_the_array_writes_the_bytes_of_the_single_table() {
        for (text, rise_min) in DISK_IO {
            let fired = feed(&mut RobustZ::new(&parsed(text)), &ig02_fault());
            let written: Vec<String> = fired
                .iter()
                .map(|fired| fired.evidence.to_string())
                .collect();
            assert_eq!(written, [IG02_FAULT_EVIDENCE], "{rise_min}");
            assert_eq!(fired[0].detected_at_ms, MARCH_6 + 3 * 120 * SECOND);
        }
    }

    /// A Tomcat's disk volume at 300, then at `peak` two minutes later.
    fn disk_volume_to(peak: f64) -> [ReplayMessage; 2] {
        [
            metric(TOMCAT, READ_WRITE_KPI, MARCH_6, 300.0),
            metric(TOMCAT, READ_WRITE_KPI, MARCH_6 + 2 * MINUTE, peak),
        ]
    }

    #[test]
    fn the_smallest_fault_peak_is_decided_by_both_files_and_a_nightly_write_by_rw20k_only() {
        let families = |text: &str, peak: f64| -> Vec<Json> {
            let fired = feed(&mut RobustZ::new(&parsed(text)), &disk_volume_to(peak));
            fired
                .iter()
                .map(|fired| fired.evidence["family"].clone())
                .collect()
        };
        let [(rw20k, _), (rw50k, _)] = DISK_IO;
        for text in [rw20k, rw50k] {
            assert_eq!(families(text, 57_000.0), [json!("disk_io")]);
        }
        assert_eq!(families(rw20k, 25_000.0), [json!("disk_io")]);
        assert_eq!(families(rw50k, 25_000.0), Vec::<Json>::new());
    }

    // The parity fixture of the Python reference (`tests/fixtures/generate_rises.py`).

    /// The rise rules of the fixture, in its order.
    fn fixture_rises(fixture: &Json) -> Vec<Rise> {
        let rule = |rise: &Json| {
            let within = rise["within_minutes"].as_u64().unwrap();
            Rise::new(&RiseParams {
                family: rise["family"].as_str().unwrap().into(),
                suffix: rise["suffix"].as_str().unwrap().into(),
                rise_min: rise["rise_min"].as_f64().unwrap(),
                within_minutes: u32::try_from(within).unwrap(),
            })
        };
        fixture["rises"]
            .as_array()
            .unwrap()
            .iter()
            .map(rule)
            .collect()
    }

    /// A container row of the fixture and its point: the row's event time, the row's
    /// available time as the clock.
    fn fixture_point(row: &Json) -> (MetricContainer, Point) {
        let metric = MetricContainer {
            timestamp: row["timestamp"].as_i64().unwrap(),
            cmdb_id: row["cmdb_id"].as_str().unwrap().into(),
            kpi_name: row["kpi_name"].as_str().unwrap().into(),
            value: row["value"].as_f64().unwrap(),
        };
        let point = Point {
            event_ms: row["event_time_ms"].as_i64().unwrap(),
            clock_ms: row["available_time_ms"].as_i64().unwrap(),
            value: metric.value,
        };
        (metric, point)
    }

    /// The fixture's rows as the method hands them to a rise rule, the first that watches the
    /// KPI: (family, component, KPI, event time, rise) of each that decides.
    fn fixture_decisions(fixture: &Json) -> Vec<(String, String, String, i64, f64)> {
        let mut rises = fixture_rises(fixture);
        let mut decide = |(metric, point): (MetricContainer, Point)| {
            let rise = rises
                .iter_mut()
                .find(|rise| rise.watches(&metric.kpi_name))?;
            let rise_value = rise.decides(&metric, point)?["rise"].as_f64().unwrap();
            let family = rise.family().to_owned();
            Some((
                family,
                metric.cmdb_id,
                metric.kpi_name,
                point.event_ms,
                rise_value,
            ))
        };
        let rows = fixture["container"].as_array().unwrap();
        rows.iter()
            .map(fixture_point)
            .filter_map(&mut decide)
            .collect()
    }

    #[test]
    fn a_rise_decides_the_points_of_the_parity_fixture() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/rises.json");
        let fixture: Json = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let tolerance = fixture["relative_tolerance"].as_f64().unwrap();
        let mut decided = fixture_decisions(&fixture);
        decided.sort_by(|a, b| (a.3, &a.0, &a.1, &a.2).cmp(&(b.3, &b.0, &b.1, &b.2)));
        let expected = fixture["decisions"].as_array().unwrap();
        assert_eq!(decided.len(), expected.len(), "{decided:?}");
        for (found, row) in decided.iter().zip(expected) {
            let key = (
                row["family"].as_str().unwrap(),
                row["component"].as_str().unwrap(),
                row["series"].as_str().unwrap(),
                row["at_ms"].as_i64().unwrap(),
            );
            assert_eq!(
                (
                    found.0.as_str(),
                    found.1.as_str(),
                    found.2.as_str(),
                    found.3
                ),
                key
            );
            let rise = row["rise"].as_f64().unwrap();
            assert!(
                (found.4 - rise).abs() <= tolerance * rise.abs(),
                "{found:?} {row}"
            );
        }
    }
}
