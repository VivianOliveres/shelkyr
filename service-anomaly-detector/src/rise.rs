//! The rise rule of the `robust_z` method (`.claude/decisions/architecture.md`, 2026-12-15,
//! "Disk space is detected by a rise of the percentage used"): a filesystem fills in one step,
//! and its two readings of one quantity could never meet the agreement of the z rule.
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
//! The decision carries `family` and goes through the episodes of the method (`robust_z.rs`).
//! Nothing here reads the wall clock; the maps are ordered.

use std::collections::{BTreeMap, VecDeque};

use serde::Deserialize;
use serde_json::{Value as Json, json};

use crate::consumer::rfc3339;
use crate::message::MetricContainer;
use crate::robust_z::{MS_PER_MINUTE, ParamsError, Point, count};

/// The rule of the rise decisions, in their evidence.
const RULE: &str = "rise";

/// The `[detector.rise]` table of a `robust_z` experiment.
#[derive(Clone, Debug, PartialEq)]
pub struct RiseParams {
    /// The family its decisions carry; not the name of a family of `families`.
    pub family: String,
    /// A KPI name ending with it is read by this rule; it overlaps no entry of `families`.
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

impl TryFrom<RawRise> for RiseParams {
    type Error = ParamsError;

    fn try_from(raw: RawRise) -> Result<Self, ParamsError> {
        Ok(Self {
            family: name(&raw.family, "family")?,
            suffix: name(&raw.suffix, "suffix")?,
            // JSON holds no NaN nor infinity: a number read is finite.
            rise_min: raw
                .rise_min
                .as_f64()
                .filter(|rise_min| *rise_min > 0.0)
                .ok_or_else(|| ParamsError::RiseMin(raw.rise_min.to_string()))?,
            within_minutes: count(&raw.within_minutes, "rise.within_minutes", 1)?,
        })
    }
}

fn name(value: &Json, key: &'static str) -> Result<String, ParamsError> {
    value
        .as_str()
        .filter(|name| !name.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| ParamsError::RiseName {
            key,
            found: value.to_string(),
        })
}

impl RiseParams {
    /// The rule beside the z families: its family is not one of theirs, so that a detection's
    /// family says which rule decided, and its suffix overlaps none of their entries (neither
    /// ends with the other), so that a KPI name is read by one rule only.
    pub(crate) fn check_against(
        &self,
        families: &BTreeMap<String, Vec<String>>,
    ) -> Result<(), ParamsError> {
        if families.contains_key(&self.family) {
            return Err(ParamsError::RiseFamilyTaken(self.family.clone()));
        }
        let suffix = self.suffix.as_str();
        let overlap = families
            .iter()
            .flat_map(|(family, entries)| entries.iter().map(move |entry| (family, entry)))
            .find(|(_, entry)| entry.ends_with(suffix) || suffix.ends_with(entry.as_str()));
        match overlap {
            None => Ok(()),
            Some((family, entry)) => Err(ParamsError::RiseOverlap {
                suffix: self.suffix.clone(),
                family: family.clone(),
                entry: entry.clone(),
            }),
        }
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
        if points
            .back()
            .is_some_and(|(last, _)| *last >= point.event_ms)
        {
            return None;
        }
        let oldest = point.event_ms.saturating_sub(self.within_ms);
        while points.front().is_some_and(|(at, _)| *at < oldest) {
            points.pop_front();
        }
        let lowest = lowest(points);
        points.push_back((point.event_ms, point.value));
        let lowest = lowest?;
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

    fn read_rise(section: &Json) -> Option<RiseParams> {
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
        assert_eq!(read_rise(&with_table(rise_table())), Some(rise_params()));
        assert_eq!(read_rise(&section(&[])), None);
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
        let read = read_rise(&with_table(table)).unwrap();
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
            let expected =
                "expected rise as a table of family, suffix, rise_min and within_minutes";
            assert!(message.ends_with(expected), "{message}");
        }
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
        assert!(read_rise(&section).is_some(), "no overlap, another name");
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
        params.rise = Some(rise_params());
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
            .filter_map(|row| method.observe(row.event_time_ms + 250, row))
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

    fn rise5_params() -> RobustZParams {
        let config =
            json!({"name": "robust-z-z20-k3-w30-rise5", "detector": detector_section(RISE5)});
        match parse_config(&config.to_string()) {
            Ok(Some(DetectorConfig::RobustZ(params))) => params,
            other => panic!("expected robust_z, got {other:?}"),
        }
    }

    /// 2021-03-06T03:00:00Z: a synthetic time on the day of the labelled fault.
    const MARCH_6: i64 = 1_614_999_600_000;

    /// The labelled disk space fault of IG02 (2021-03-06) in production shape: the /tomcat
    /// filesystem read every 120 s, climbing slowly, one step to 89%, held, then back.
    fn ig02_fault() -> Vec<crate::message::ReplayMessage> {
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
}
