//! The minimum deviation of the `robust_z` method (`.claude/decisions/architecture.md`,
//! 2026-12-15, "Step 4 is a minimum deviation on the memory family"): a move of a few hundred
//! of a memory KPI against a 30-minute scale of a few units has a z of 20 to 1000, and is not
//! a fault.
//!
//! - With a `[detector.min_deviation]` table, a point of a series of a family it lists
//!   deviates only when its z reaches `z_min` AND `|value - median| >= spreads x spread`, the
//!   median being its reference's (`robust_z.rs`) and `spread` the value of its series
//!   (`cmdb_id`, `kpi_name`) in the normal state version `normal_state`. A spread of 0 (a
//!   series constant on the days fitted) is no floor. A series of a listed family with no
//!   row in the version never deviates. The series of the other families are unchanged, and
//!   every point joins its series' history after its test, deviating or not.
//! - The spread is fitted offline on train days (`pipelines/src/steps/fit_series_spread.py`,
//!   payload kind `PAYLOAD_KIND`). The consumer reads the rows of the version at the start of
//!   a run, before its first row (`store.rs`), and hands them to the method: this module holds
//!   them and reads nothing. A run whose version cannot be read is in error, never defaulted.
//!
//! The spreads are kept in an ordered map; nothing here reads the wall clock.

use std::collections::BTreeMap;

use serde::Deserialize;
use serde_json::Value as Json;

use crate::rise::RiseParams;
use crate::robust_z::ParamsError;

/// The payload kind of a series spread row: the fit step's `PAYLOAD_KIND`, held equal by
/// `tests/contract.rs`.
pub const PAYLOAD_KIND: &str = "series_spread.v1";

/// The `[detector.min_deviation]` table of a `robust_z` experiment.
#[derive(Clone, Debug, PartialEq)]
pub struct MinDeviationParams {
    /// Families of `families` the floor applies to; none twice, no rise rule's.
    pub families: Vec<String>,
    /// The floor, in spreads of the series; above 0.
    pub spreads: f64,
    /// The normal state version holding the spreads; not empty.
    pub normal_state: String,
}

/// The table as written, every value checked by `TryFrom` so that a refusal names its key.
#[derive(Deserialize)]
#[serde(
    deny_unknown_fields,
    expecting = "min_deviation as a table of families, spreads and normal_state"
)]
pub(crate) struct RawMinDeviation {
    families: Json,
    spreads: Json,
    normal_state: Json,
}

impl TryFrom<RawMinDeviation> for MinDeviationParams {
    type Error = ParamsError;

    fn try_from(raw: RawMinDeviation) -> Result<Self, ParamsError> {
        Ok(Self {
            families: family_names(&raw.families)?,
            // JSON holds no NaN nor infinity: a number read is finite.
            spreads: raw
                .spreads
                .as_f64()
                .filter(|spreads| *spreads > 0.0)
                .ok_or_else(|| ParamsError::MinDeviationSpreads(raw.spreads.to_string()))?,
            normal_state: raw
                .normal_state
                .as_str()
                .filter(|version| !version.is_empty())
                .map(str::to_owned)
                .ok_or_else(|| {
                    ParamsError::MinDeviationNormalState(raw.normal_state.to_string())
                })?,
        })
    }
}

/// A non-empty list of names, none empty.
fn family_names(value: &Json) -> Result<Vec<String>, ParamsError> {
    let refused = || ParamsError::MinDeviationFamilies(value.to_string());
    let names = value
        .as_array()
        .filter(|names| !names.is_empty())
        .ok_or_else(refused)?;
    names
        .iter()
        .map(|name| {
            name.as_str()
                .filter(|name| !name.is_empty())
                .map(str::to_owned)
                .ok_or_else(refused)
        })
        .collect()
}

impl MinDeviationParams {
    /// Each family listed is a family of `families`, read by the z rule, and listed once.
    pub(crate) fn check_against(
        &self,
        families: &BTreeMap<String, Vec<String>>,
        rise: &[RiseParams],
    ) -> Result<(), ParamsError> {
        self.families
            .iter()
            .enumerate()
            .try_for_each(|(index, name)| self.check_family(index, name, (families, rise)))
    }

    /// The family listed at `index`, `name`, in the order the refusals are checked.
    fn check_family(
        &self,
        index: usize,
        name: &String,
        (families, rise): (&BTreeMap<String, Vec<String>>, &[RiseParams]),
    ) -> Result<(), ParamsError> {
        if rise.iter().any(|rise| rise.family == *name) {
            return Err(ParamsError::MinDeviationRiseFamily(name.clone()));
        }
        if !families.contains_key(name) {
            let known: Vec<&str> = families.keys().map(String::as_str).collect();
            return Err(ParamsError::MinDeviationUnknownFamily {
                name: name.clone(),
                known: known.join(", "),
            });
        }
        if self.families[..index].contains(name) {
            return Err(ParamsError::MinDeviationDuplicateFamily(name.clone()));
        }
        Ok(())
    }
}

/// The spread of each series of a normal state version, by (component, series).
pub type SeriesSpreads = BTreeMap<(String, String), f64>;

/// The payload of a row of kind `PAYLOAD_KIND`: the one struct for that kind.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SeriesSpreadV1 {
    spread: f64,
    #[expect(dead_code, reason = "part of the kind; the rule reads the spread only")]
    points: u64,
}

/// The spread a `PAYLOAD_KIND` payload holds, or why it is not one. serde_json refuses a
/// number out of the range of an f64 and JSON has no NaN: a spread read is finite.
pub(crate) fn spread_of(payload: &str) -> Result<f64, String> {
    let read: SeriesSpreadV1 = serde_json::from_str(payload).map_err(|error| error.to_string())?;
    if read.spread >= 0.0 {
        return Ok(read.spread);
    }
    Err(format!(
        "spread = {}: expected a number, at least 0",
        read.spread
    ))
}

/// What a run must read before its first row: the version, and the KPI name suffixes of the
/// families the floor applies to (the rows of other series are not needed).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NormalStateRequest {
    pub version: String,
    pub suffixes: Vec<String>,
}

/// The floor of one series: its spread, and `spreads` x that spread.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Floor {
    pub(crate) spread: f64,
    pub(crate) min_deviation: f64,
}

/// The rule in a run: its parameters, the families it applies to, the spreads once loaded.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct MinDeviation {
    spreads: f64,
    normal_state: String,
    /// Indices in the method's families, as `robust_z.rs` numbers them.
    families: Vec<usize>,
    suffixes: Vec<String>,
    /// None until the consumer hands the version over.
    loaded: Option<SeriesSpreads>,
}

impl MinDeviation {
    /// The rule of `params` over the method's `families` (name, entries), in their order.
    pub(crate) fn new(params: &MinDeviationParams, families: &[(String, Vec<String>)]) -> Self {
        let listed = |name: &String| params.families.contains(name);
        let indices = families
            .iter()
            .enumerate()
            .filter(|(_, (name, _))| listed(name))
            .map(|(index, _)| index)
            .collect();
        let suffixes = families
            .iter()
            .filter(|(name, _)| listed(name))
            .flat_map(|(_, entries)| entries.iter().cloned())
            .collect();
        Self {
            spreads: params.spreads,
            normal_state: params.normal_state.clone(),
            families: indices,
            suffixes,
            loaded: None,
        }
    }

    pub(crate) fn applies_to(&self, family: usize) -> bool {
        self.families.contains(&family)
    }

    pub(crate) fn normal_state(&self) -> &str {
        &self.normal_state
    }

    /// The version to read, until it is loaded.
    pub(crate) fn needed(&self) -> Option<NormalStateRequest> {
        self.loaded.is_none().then(|| NormalStateRequest {
            version: self.normal_state.clone(),
            suffixes: self.suffixes.clone(),
        })
    }

    pub(crate) fn load(&mut self, spreads: SeriesSpreads) {
        self.loaded = Some(spreads);
    }

    /// The floor of the series (`cmdb_id`, `kpi_name`) when `deviation`, its point's
    /// `|value - median|`, reaches it; None when it does not, or the series has no spread in
    /// the version (or none is loaded): the point then does not deviate.
    pub(crate) fn cleared(&self, cmdb_id: &str, kpi_name: &str, deviation: f64) -> Option<Floor> {
        let key = (cmdb_id.to_owned(), kpi_name.to_owned());
        let spread = *self.loaded.as_ref()?.get(&key)?;
        let floor = Floor {
            spread,
            min_deviation: self.spreads * spread,
        };
        (deviation >= floor.min_deviation).then_some(floor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    use crate::detector::{ConfigError, DetectorConfig, Fired, parse_config};
    use crate::robust_z::tests::{
        AFTER, BASELINE_POINTS, CPU_FAULT_EVIDENCE, SPIKE, TOMCAT, baselines, config_of,
        cpu_fault_evidence_with, feed, metric, params, section, tomcat_at,
    };
    use crate::robust_z::{RobustZ, RobustZParams};

    const VERSION: &str = "series-spread-test-v1";
    const MG: &str = "MG01";
    const USED_MEM: &str = "OSLinux-OSLinux_MEMORY_MEMORY_MEMUsedMemPerc";
    const CACHE_MEM: &str = "OSLinux-OSLinux_MEMORY_MEMORY_CacheMem";
    const MEMORY: [&str; 2] = ["MEMORY_MEMORY_MEMUsedMemPerc", "MEMORY_MEMORY_CacheMem"];
    /// `|SPIKE - median|` against a baseline, whose median is 40.
    const SPIKE_DEVIATION: f64 = 55.0;
    /// No detection time.
    const NONE: [i64; 0] = [];

    // The table.

    fn table() -> Json {
        json!({"families": ["memory"], "spreads": 0.5, "normal_state": VERSION})
    }

    /// The test section with a memory family and `table` as its min_deviation table.
    fn with_table(table: Json) -> Json {
        let families = json!({
            "cpu": ["CPU_CPU_CPUUserTime", "_JVM_CPULoad"],
            "disk_space": ["_FSUsedSpace", "_FSCapacity"],
            "memory": MEMORY,
        });
        section(&[("families", Some(families)), ("min_deviation", Some(table))])
    }

    /// The same with the table's `key` set to `value` (None removes it).
    fn with_key(key: &str, value: Option<Json>) -> Json {
        let mut table = table();
        match value {
            Some(value) => table[key] = value,
            None => drop(table.as_object_mut().unwrap().remove(key)),
        }
        with_table(table)
    }

    fn read(section: &Json) -> Option<MinDeviationParams> {
        match config_of(section) {
            Ok(Some(DetectorConfig::RobustZ(read))) => read.min_deviation,
            other => panic!("{section}: expected robust_z, got {other:?}"),
        }
    }

    fn refusal(section: &Json) -> String {
        match config_of(section) {
            Err(ConfigError::Invalid(message)) => message,
            other => panic!("{section}: expected Invalid, got {other:?}"),
        }
    }

    #[test]
    fn the_table_is_read_with_its_values_and_is_optional() {
        let expected = MinDeviationParams {
            families: vec!["memory".into()],
            spreads: 0.5,
            normal_state: VERSION.into(),
        };
        assert_eq!(read(&with_table(table())), Some(expected));
        assert_eq!(read(&section(&[])), None);
    }

    #[test]
    fn the_lowest_spreads_and_every_family_are_accepted() {
        let mut table = table();
        table["spreads"] = json!(0.001);
        table["families"] = json!(["memory", "cpu", "disk_space"]);
        let read = read(&with_table(table)).unwrap();
        assert_eq!(read.spreads, 0.001);
        assert_eq!(read.families, ["memory", "cpu", "disk_space"]);
    }

    #[test]
    fn each_invalid_value_is_refused_naming_its_key() {
        let invalid = [
            (
                "spreads",
                vec![json!(0), json!(-0.5), json!("1"), json!(null)],
            ),
            ("normal_state", vec![json!(""), json!(3), json!(null)]),
            (
                "families",
                vec![
                    json!("memory"),
                    json!([]),
                    json!([""]),
                    json!(["memory", 3]),
                    json!(null),
                    json!({"memory": true}),
                ],
            ),
        ];
        let cases = invalid
            .into_iter()
            .flat_map(|(key, values)| values.into_iter().map(move |value| (key, value)));
        for (key, value) in cases {
            let message = refusal(&with_key(key, Some(value.clone())));
            let expected = format!("min_deviation.{key} = {value}: expected");
            assert!(message.starts_with(&expected), "{message}");
        }
    }

    #[test]
    fn a_family_not_in_families_is_refused_naming_it_and_the_families() {
        let message = refusal(&with_key("families", Some(json!(["memory", "memroy"]))));
        assert_eq!(
            message,
            "min_deviation.families names memroy, which is not a family of families: expected \
             one of cpu, disk_space, memory"
        );
    }

    #[test]
    fn a_family_listed_twice_is_refused_naming_it() {
        let message = refusal(&with_key(
            "families",
            Some(json!(["memory", "cpu", "memory"])),
        ));
        assert_eq!(
            message,
            "min_deviation.families names memory twice: expected each family once"
        );
    }

    #[test]
    fn the_family_of_the_rise_rule_is_refused_naming_it() {
        let mut section = with_key("families", Some(json!(["memory", "disk_fill"])));
        section["rise"] = json!({"family": "disk_fill", "suffix": "_FSCapacity", "rise_min": 5.0, "within_minutes": 5});
        section["families"]["disk_space"] = json!(["_FSUsedSpace"]);
        let message = refusal(&section);
        assert!(
            message.starts_with(
                "min_deviation.families names disk_fill, the family of the rise rule: expected"
            ),
            "{message}"
        );
        // The second rule of an array, as the first.
        let first = json!({"family": "disk_io", "suffix": "_DSKReadWrite", "rise_min": 20000.0,
                           "within_minutes": 5});
        let mut second = section.clone();
        second["rise"] = json!([first, section["rise"]]);
        assert_eq!(refusal(&second), message);
        section["min_deviation"]["families"] = json!(["memory"]);
        assert!(read(&section).is_some(), "the rise rule beside the floor");
    }

    #[test]
    fn an_unknown_or_missing_key_or_a_table_of_another_form_is_refused() {
        let message = refusal(&with_key("spread", Some(json!(1.0))));
        assert!(message.contains("unknown field `spread`"), "{message}");
        for key in ["families", "spreads", "normal_state"] {
            let message = refusal(&with_key(key, None));
            assert!(
                message.contains(&format!("missing field `{key}`")),
                "{message}"
            );
        }
        for table in [json!(null), json!("memory"), json!(["memory"])] {
            let message = refusal(&with_table(table));
            let expected =
                "expected min_deviation as a table of families, spreads and normal_state";
            assert!(message.ends_with(expected), "{message}");
        }
    }

    // The rule.

    /// The test parameters with a memory family of two series and a floor of `spreads` on it,
    /// `agreeing` series to agree.
    fn floored(spreads: f64, agreeing: u32) -> RobustZParams {
        let mut params = params();
        params.agreeing_series = agreeing;
        params
            .families
            .insert("memory".into(), MEMORY.map(String::from).to_vec());
        params.min_deviation = Some(MinDeviationParams {
            families: vec!["memory".into()],
            spreads,
            normal_state: VERSION.into(),
        });
        params
    }

    fn spreads_of(rows: &[(&str, &str, f64)]) -> SeriesSpreads {
        rows.iter()
            .map(|(component, series, spread)| {
                (((*component).to_owned(), (*series).to_owned()), *spread)
            })
            .collect()
    }

    /// A method of `params` with `spreads` loaded.
    fn loaded(params: &RobustZParams, spreads: &[(&str, &str, f64)]) -> RobustZ {
        let mut method = RobustZ::new(params);
        method.load_normal_state(spreads_of(spreads));
        method
    }

    /// The same, having read the baselines of Tomcat01's two memory series, firing nothing.
    fn warmed(params: &RobustZParams, spreads: &[(&str, &str, f64)]) -> RobustZ {
        let mut method = loaded(params, spreads);
        let series = [(TOMCAT, USED_MEM), (TOMCAT, CACHE_MEM)];
        assert_eq!(feed(&mut method, &baselines(&series)), []);
        method
    }

    fn opened(method: &mut RobustZ, rows: &[crate::message::ReplayMessage]) -> Vec<i64> {
        feed(method, rows)
            .into_iter()
            .map(|fired| fired.detected_at_ms)
            .collect()
    }

    /// What a spike of the used memory at AFTER opens, one series agreeing, its spread being
    /// `spread` and the floor half of it.
    fn used_memory_spike(spread: f64) -> Vec<i64> {
        let mut method = warmed(&floored(0.5, 1), &[(TOMCAT, USED_MEM, spread)]);
        opened(&mut method, &[metric(TOMCAT, USED_MEM, AFTER, SPIKE)])
    }

    #[test]
    fn a_z_reached_deviates_at_the_floor_exactly_and_not_under_it() {
        assert_eq!(used_memory_spike(2.0 * SPIKE_DEVIATION), [AFTER]);
        assert_eq!(used_memory_spike((2.0 * SPIKE_DEVIATION).next_up()), NONE);
    }

    #[test]
    fn a_spread_of_zero_is_no_floor() {
        assert_eq!(used_memory_spike(0.0), [AFTER]);
    }

    #[test]
    fn a_series_without_a_spread_never_deviates_and_still_joins_its_history() {
        // The version holds the same KPI on another component, and another KPI here.
        let others = [(MG, USED_MEM, 0.0), (TOMCAT, CACHE_MEM, 0.0)];
        let mut method = warmed(&floored(0.5, 1), &others);
        let spikes = [
            metric(TOMCAT, USED_MEM, AFTER, SPIKE),
            metric(TOMCAT, USED_MEM, AFTER + 60_000, SPIKE),
        ];
        assert_eq!(opened(&mut method, &spikes), NONE);
        let kept = method.series_state(TOMCAT, USED_MEM);
        assert_eq!(kept, Some((BASELINE_POINTS + 2, false)));
    }

    #[test]
    fn a_point_under_the_floor_joins_its_history_without_deviating() {
        let spread = (2.0 * SPIKE_DEVIATION).next_up();
        let mut method = warmed(&floored(0.5, 1), &[(TOMCAT, USED_MEM, spread)]);
        assert_eq!(
            opened(&mut method, &[metric(TOMCAT, USED_MEM, AFTER, SPIKE)]),
            NONE
        );
        let kept = method.series_state(TOMCAT, USED_MEM);
        assert_eq!(kept, Some((BASELINE_POINTS + 1, false)));
    }

    #[test]
    fn a_family_the_floor_does_not_list_decides_and_writes_as_without_it() {
        // No spread of any CPU series in the version, and a floor that would stop them all.
        let method = loaded(&floored(1000.0, 2), &[(TOMCAT, USED_MEM, 1.0)]);
        let fired = cpu_fault_evidence_with(method);
        assert_eq!(fired.evidence.to_string(), CPU_FAULT_EVIDENCE);
    }

    /// What both memory series of Tomcat01 spiking at AFTER open, two series to agree, with
    /// the cache memory's spread `cache_spread` and a floor of one spread.
    fn both_memory_series(cache_spread: f64) -> Vec<Fired> {
        let spreads = [(TOMCAT, USED_MEM, 50.0), (TOMCAT, CACHE_MEM, cache_spread)];
        let mut method = warmed(&floored(1.0, 2), &spreads);
        let spikes = [
            metric(TOMCAT, USED_MEM, AFTER, SPIKE),
            metric(TOMCAT, CACHE_MEM, AFTER + 60_000, SPIKE),
        ];
        feed(&mut method, &spikes)
    }

    #[test]
    fn the_agreement_counts_only_the_series_that_pass_both_tests() {
        // The cache memory's z reaches z_min in both cases; its floor is 56, then 55.
        assert_eq!(both_memory_series(56.0), []);
        let fired = both_memory_series(55.0);
        let opened: Vec<_> = fired
            .iter()
            .map(|fired| (fired.detected_at_ms, fired.component.clone()))
            .collect();
        assert_eq!(opened, [tomcat_at(AFTER + 60_000)]);
    }

    #[test]
    fn the_evidence_of_a_floored_family_names_the_version_and_each_series_floor() {
        let evidence = both_memory_series(55.0).remove(0).evidence;
        assert_eq!(
            (&evidence["family"], &evidence["normal_state"]),
            (&json!("memory"), &json!(VERSION))
        );
        let floors: Vec<(&Json, &Json, &Json)> = evidence["series"]
            .as_array()
            .unwrap()
            .iter()
            .map(|series| {
                (
                    &series["kpi_name"],
                    &series["spread"],
                    &series["min_deviation"],
                )
            })
            .collect();
        let (cache, used) = (json!(CACHE_MEM), json!(USED_MEM));
        let expected = [
            (&cache, &json!(55.0), &json!(55.0)),
            (&used, &json!(50.0), &json!(50.0)),
        ];
        assert_eq!(floors, expected);
    }

    #[test]
    fn a_floored_series_carries_its_spread_and_floor_beside_the_fields_it_had() {
        let evidence = both_memory_series(55.0).remove(0).evidence;
        let keys: Vec<&String> = evidence["series"][0].as_object().unwrap().keys().collect();
        let expected = [
            "deviated_at",
            "event_time",
            "kpi_name",
            "median",
            "min_deviation",
            "scale",
            "spread",
            "value",
            "z",
        ];
        assert_eq!(keys, expected);
    }

    #[test]
    fn the_floor_is_spreads_times_the_spread_in_the_evidence() {
        let mut method = warmed(&floored(0.5, 1), &[(TOMCAT, USED_MEM, 3.0)]);
        let fired = feed(&mut method, &[metric(TOMCAT, USED_MEM, AFTER, SPIKE)]);
        let series = &fired[0].evidence["series"][0];
        assert_eq!(
            (&series["spread"], &series["min_deviation"]),
            (&json!(3.0), &json!(1.5))
        );
    }

    #[test]
    fn the_method_asks_for_its_version_and_the_suffixes_of_its_families_until_loaded() {
        let mut method = RobustZ::new(&floored(0.5, 2));
        let expected = NormalStateRequest {
            version: VERSION.into(),
            suffixes: MEMORY.map(String::from).to_vec(),
        };
        assert_eq!(method.normal_state_needed(), Some(expected));
        method.load_normal_state(SeriesSpreads::new());
        assert_eq!(method.normal_state_needed(), None);
        assert_eq!(RobustZ::new(&params()).normal_state_needed(), None);
    }

    #[test]
    fn the_suffixes_asked_are_those_of_the_listed_families_only() {
        let mut params = floored(0.5, 2);
        params.min_deviation.as_mut().unwrap().families = vec!["memory".into(), "cpu".into()];
        let asked = RobustZ::new(&params).normal_state_needed().unwrap();
        let expected = ["CPU_CPU_CPUUserTime", "CPU_CPU_CPUCpuUtil", "_JVM_CPULoad"]
            .into_iter()
            .chain(MEMORY);
        assert_eq!(
            asked.suffixes,
            expected.map(String::from).collect::<Vec<_>>()
        );
    }

    // The payload.

    #[test]
    fn a_payload_of_the_kind_gives_its_spread() {
        assert_eq!(spread_of(r#"{"spread": 0.42, "points": 2880}"#), Ok(0.42));
        assert_eq!(spread_of(r#"{"points": 1, "spread": 0}"#), Ok(0.0));
    }

    #[test]
    fn a_payload_not_of_the_kind_is_refused_saying_why() {
        let cases = [
            (
                r#"{"spread": 0.4, "points": 3, "median": 2}"#,
                "unknown field `median`",
            ),
            (r#"{"spread": 0.4}"#, "missing field `points`"),
            (r#"{"spread": "0.4", "points": 3}"#, "invalid type: string"),
            (r#"{"spread": 1e400, "points": 3}"#, "number out of range"),
            (
                r#"{"spread": 0.4, "points": -3}"#,
                "invalid value: integer `-3`",
            ),
            (
                r#"{"spread": -0.4, "points": 3}"#,
                "spread = -0.4: expected a number, at least 0",
            ),
        ];
        for (payload, expected) in cases {
            let refused = spread_of(payload).unwrap_err();
            assert!(refused.contains(expected), "{payload}: {refused}");
        }
    }

    // The experiment files.

    const RISE5: &str = include_str!("../../experiments/robust-z-z20-k3-w30-rise5.toml");
    const FLOORS: [(&str, f64); 3] = [
        (
            include_str!("../../experiments/robust-z-z20-k3-w30-rise5-floor05.toml"),
            0.5,
        ),
        (
            include_str!("../../experiments/robust-z-z20-k3-w30-rise5-floor1.toml"),
            1.0,
        ),
        (
            include_str!("../../experiments/robust-z-z20-k3-w30-rise5-floor2.toml"),
            2.0,
        ),
    ];

    fn detector_section(text: &str) -> Json {
        let table: toml::Table = text.parse().unwrap();
        serde_json::to_value(table).unwrap()["detector"].clone()
    }

    #[test]
    fn the_floor_experiments_are_the_rise5_one_with_a_floor_on_memory() {
        for (text, spreads) in FLOORS {
            let mut expected = detector_section(RISE5);
            expected["min_deviation"] = json!({
                "families": ["memory"],
                "spreads": spreads,
                "normal_state": "series-spread-train-v2",
            });
            assert_eq!(detector_section(text), expected, "{spreads}");
            let config = json!({"name": "x", "detector": detector_section(text)});
            let parsed = parse_config(&config.to_string());
            assert!(
                matches!(parsed, Ok(Some(DetectorConfig::RobustZ(_)))),
                "{parsed:?}"
            );
        }
    }
}
