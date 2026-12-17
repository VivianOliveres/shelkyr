"""The fit of the rule levels on train days (`steps.fit_rule_levels`): the refusals before
anything is read, the levels on hand-computed series and normal periods, the read of bronze
Parquet and of the labels under `tmp_path`, and the rows built for `normal_state`. What
Postgres does with them is held by `tests/integration/test_steps_fit_rule_levels.py`; the
readings themselves by `test_ml_rule_features.py`."""

import hashlib
import math
from datetime import date, datetime, timedelta

import polars as pl
import pytest
from normal_state_db import Answers, Connection, Forbidden
from replayer_bronze import at, capture, container, span, write_bronze
from scoring_labels import label, write_labels

from config import get_config
from ml.abnormal_windows import AbnormalWindow
from ml.rule_features import READINGS_SCHEMA, TIER_SHARE
from steps import fit_rule_levels
from steps.fit_rule_levels import (
    MIN_DISTINCT,
    MIN_NORMAL_POINTS,
    MIN_READINGS,
    PAYLOAD_KIND,
    EmptySourceError,
    fit_counts,
    fit_levels,
    is_normal,
    main,
    read_normal_period,
    read_readings,
    removed_readings,
    rule_quantile,
    state_rows,
)
from storage.s3_client import MissingPartitionError, S3Client

D04, D05 = date(2021, 3, 4), date(2021, 3, 5)
CPU = "OSLinux-CPU_CPU_CPUCpuUtil"
NOCACHE = "OSLinux-OSLinux_MEMORY_MEMORY_NoCacheMemPerc"
USER_CPU = "OSLinux-CPU_CPU_CPUUserTime"
JVM_CPU = "JVM-Operating System_7778_JVM_JVM_CPULoad"
ABNORMAL = """
[[window]]
id = "a-fault"
component = "IG02"
start = 2021-03-04T12:00:00+08:00
end = 2021-03-04T12:10:00+08:00
reason = "invented"
"""
EXCLUSION = """
[[exclusion]]
name = "a-failure"
category = "strict"
first_wrong = 2021-03-04T12:00:00+08:00
back_at_level = 2021-03-04T12:10:00+08:00
why = "invented"
"""


@pytest.fixture(autouse=True)
def lock_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("SHELKYR_PIPELINE_LOCK_DIR", str(tmp_path / "locks"))
    get_config.cache_clear()
    yield
    get_config.cache_clear()


def minute(m: float) -> datetime:
    """`m` minutes after 03-04 00:00 UTC+8."""
    return at(4, 0) + timedelta(minutes=m)


def readings(rule: str, series: str, values: list[float], component: str = "Tomcat01"):
    """One reading a minute from 03-04 00:00 UTC+8, as `READINGS_SCHEMA`."""
    rows = [(rule, component, series, minute(m), v) for m, v in enumerate(values)]
    return pl.DataFrame(rows, schema=READINGS_SCHEMA, orient="row")


def levels_of(frame: pl.DataFrame) -> dict[tuple[str, str], tuple[float, int]]:
    return {
        (c, s): (lvl, n)
        for c, s, lvl, n in frame.select("component", "series", "level", "points").iter_rows()
    }


# --- The level ------------------------------------------------------------------------


def test_fit_levels_take_the_quantile_of_the_values_with_linear_interpolation():
    values = [float(v) for v in range(MIN_READINGS)]  # 0 .. 199

    found = fit_levels(readings("cpu_high", CPU, values), [], (), 0.9)

    # position 0.9 x 199 = 179.1: 179 + 0.1 x (180 - 179)
    assert levels_of(found) == {("Tomcat01", CPU): (pytest.approx(179.1), MIN_READINGS)}
    assert found["quantile"].to_list() == [0.9]


def test_fit_levels_write_no_row_of_a_rule_whose_level_is_static():
    values = [v / 1000 for v in range(MIN_READINGS)]
    both = pl.concat(
        [
            readings("tier_share_low", TIER_SHARE, values),
            readings("cpu_high", CPU, [float(v) for v in range(MIN_READINGS)]),
        ]
    ).sort("rule", "component", "series", "at")

    found = fit_levels(both, [], (), 0.9)

    assert found["rule"].to_list() == ["cpu_high"]


def test_rule_quantile_is_exact_for_the_default_below():
    assert rule_quantile("tier_share_low", 0.999) == 0.001
    assert rule_quantile("cpu_high", 0.999) == 0.999


def test_fit_levels_of_a_rise_rule_fit_the_rises_not_the_values():
    # a steady climb of 1 a minute: every rise over the 5 minutes before is 5, but the first
    # 5 readings (rises 1 2 3 4, and none for the first)
    values = [float(v) for v in range(MIN_READINGS)]

    found = fit_levels(readings("memory_rise", NOCACHE, values), [], (), 0.5)

    assert levels_of(found) == {("Tomcat01", NOCACHE): (5.0, MIN_READINGS - 1)}


def test_fit_levels_leave_out_the_readings_inside_a_window_both_bounds_included():
    values = [1.0] * MIN_READINGS
    values[10:21] = [1000.0] * 11  # minutes 10 to 20
    values[30] = 2.0
    windows = [(minute(10), minute(20))]

    found = fit_levels(readings("cpu_high", CPU, values), windows, (), 0.999999)

    assert levels_of(found)[("Tomcat01", CPU)] == (pytest.approx(2.0, rel=1e-3), MIN_READINGS - 11)


def test_fit_levels_need_min_readings_and_min_distinct_values():
    frame = pl.concat(
        [
            readings("cpu_high", CPU, [float(v % 7) for v in range(MIN_READINGS)], "Tomcat01"),
            readings("cpu_high", CPU, [float(v % 7) for v in range(MIN_READINGS - 1)], "Tomcat02"),
            readings("cpu_high", CPU, [3.0] * (MIN_READINGS + 10), "Tomcat03"),
            readings("cpu_high", CPU, [3.0] * MIN_READINGS + [4.0], "Tomcat04"),
        ]
    ).sort("rule", "component", "series", "at")

    found = fit_levels(frame, [], (), 0.9)

    assert set(levels_of(found)) == {("Tomcat01", CPU), ("Tomcat04", CPU)}
    assert MIN_DISTINCT == 2


def test_fit_levels_need_min_normal_points_counted_outside_the_windows():
    values = [float(v % 7) for v in range(MIN_READINGS)]
    frame = pl.concat(
        [
            readings("cpu_high", CPU, values, "Tomcat01"),
            readings("cpu_high", CPU, values, "Tomcat02"),
        ]
    )
    # Tomcat01 keeps MIN_NORMAL_POINTS readings, Tomcat02 one fewer: its own later window.
    windows = [(minute(MIN_NORMAL_POINTS), minute(MIN_READINGS))]
    shifted = frame.with_columns(
        pl.when(pl.col("component") == "Tomcat02")
        .then(pl.col("at") + timedelta(minutes=1))
        .otherwise(pl.col("at"))
    )

    found = fit_levels(shifted.sort("rule", "component", "series", "at"), windows, (), 0.9)

    assert {c: n for (c, _s), (_l, n) in levels_of(found).items()} == {
        "Tomcat01": MIN_NORMAL_POINTS
    }


def frame_of(*parts: pl.DataFrame) -> pl.DataFrame:
    return pl.concat(parts).sort("rule", "component", "series", "at")


def window(component: str, first: int, last: int) -> AbnormalWindow:
    """An abnormal window of `component` from minute `first` to minute `last`."""
    return AbnormalWindow(minute(first), minute(last), component, f"w-{component}", "invented")


def test_fit_levels_of_a_pooled_rule_write_the_type_level_in_each_member_row():
    ig01 = [float(v) for v in range(MIN_READINGS)]  # 0 .. 199
    ig02 = [float(v) + 1000 for v in range(MIN_READINGS)]  # 1000 .. 1199
    frame = frame_of(
        readings("user_cpu_high", USER_CPU, ig01, "IG01"),
        readings("user_cpu_high", USER_CPU, ig02, "IG02"),
    )

    found = fit_levels(frame, [], (), 0.5)

    # The 400 values pooled: position 0.5 x 399 = 199.5, between 199 and 1000. Per
    # component, the levels would be 99.5 and 1099.5.
    pooled = (pytest.approx(599.5), 2 * MIN_READINGS)
    assert levels_of(found) == {("IG01", USER_CPU): pooled, ("IG02", USER_CPU): pooled}
    assert found["rule"].to_list() == ["user_cpu_high", "user_cpu_high"]
    assert found["quantile"].to_list() == [0.5, 0.5]


def test_fit_levels_pool_jvm_cpu_on_ig_but_not_on_mg_nor_another_rule_on_ig():
    low = [float(v) for v in range(MIN_READINGS)]
    high = [float(v) + 1000 for v in range(MIN_READINGS)]
    frame = frame_of(
        readings("jvm_cpu_high", JVM_CPU, low, "IG01"),
        readings("jvm_cpu_high", JVM_CPU, high, "IG02"),
        readings("jvm_cpu_high", JVM_CPU, low, "MG01"),
        readings("jvm_cpu_high", JVM_CPU, high, "MG02"),
        readings("memory_rise", NOCACHE, low, "IG01"),  # rises of 5
        readings("memory_rise", NOCACHE, [2 * v for v in low], "IG02"),  # rises of 10
    )

    found = levels_of(fit_levels(frame, [], (), 0.5))

    assert found[("IG01", JVM_CPU)] == found[("IG02", JVM_CPU)] == (599.5, 2 * MIN_READINGS)
    assert found[("MG01", JVM_CPU)] == (99.5, MIN_READINGS)
    assert found[("MG02", JVM_CPU)] == (1099.5, MIN_READINGS)
    assert found[("IG01", NOCACHE)] == (5.0, MIN_READINGS - 1)
    assert found[("IG02", NOCACHE)] == (10.0, MIN_READINGS - 1)


def test_fit_levels_of_a_pooled_rule_pool_only_the_members_with_enough_readings():
    frame = frame_of(
        readings("user_cpu_high", USER_CPU, [float(v) for v in range(MIN_READINGS)], "IG01"),
        readings("user_cpu_high", USER_CPU, [float(v) for v in range(MIN_READINGS - 1)], "IG02"),
    )

    found = fit_levels(frame, [], (), 0.5)

    assert levels_of(found) == {("IG01", USER_CPU): (99.5, MIN_READINGS)}


def test_fit_levels_of_a_pooled_rule_count_min_normal_points_over_the_pool():
    # Each member keeps half the normal points it would need alone; the pool has enough.
    kept = MIN_NORMAL_POINTS // 2 + 1
    values = [float(v % 7) for v in range(MIN_READINGS)]
    frame = frame_of(
        readings("user_cpu_high", USER_CPU, values, "IG01"),
        readings("user_cpu_high", USER_CPU, values, "IG02"),
        readings("cpu_high", CPU, values, "Tomcat01"),
    )

    found = fit_levels(frame, [(minute(kept), minute(MIN_READINGS))], (), 0.9)

    assert {key: n for key, (_level, n) in levels_of(found).items()} == {
        ("IG01", USER_CPU): 2 * kept,
        ("IG02", USER_CPU): 2 * kept,
    }


def test_fit_levels_leave_out_an_abnormal_window_of_its_component_only():
    values = [1.0] * MIN_READINGS
    values[10:21] = [1000.0] * 11  # minutes 10 to 20
    values[30] = 2.0
    frame = frame_of(
        readings("cpu_high", CPU, values, "Tomcat01"),
        readings("cpu_high", CPU, values, "Tomcat02"),
    )

    found = fit_levels(frame, [], (window("Tomcat01", 10, 20),), 0.999999)

    assert levels_of(found) == {
        ("Tomcat01", CPU): (pytest.approx(2.0, rel=1e-3), MIN_READINGS - 11),
        ("Tomcat02", CPU): (pytest.approx(1000.0, rel=1e-3), MIN_READINGS),
    }


def test_fit_levels_leave_out_an_abnormal_window_before_pooling():
    values = [float(v % 7) for v in range(MIN_READINGS)]
    spiked = [1000.0 if 10 <= m <= 20 else v for m, v in enumerate(values)]
    frame = frame_of(
        readings("user_cpu_high", USER_CPU, values, "IG01"),
        readings("user_cpu_high", USER_CPU, spiked, "IG02"),
    )

    found = fit_levels(frame, [], (window("IG02", 10, 20),), 0.999999)

    assert levels_of(found)[("IG01", USER_CPU)] == (pytest.approx(6.0), 2 * MIN_READINGS - 11)


def test_removed_readings_count_per_listed_component_the_normal_readings_in_its_windows():
    values = [float(v % 7) for v in range(MIN_READINGS)]
    frame = frame_of(
        readings("cpu_high", CPU, values, "Tomcat01"),
        readings("memory_rise", NOCACHE, values, "Tomcat01"),
        readings("cpu_high", CPU, values, "Tomcat02"),  # same minutes, not listed
    )
    # Minutes 12 to 20 of Tomcat01, 12 to 14 already out (an incident's window): 6 minutes
    # of 2 series. IG02 is listed and has no reading.
    abnormal = (window("Tomcat01", 12, 20), window("IG02", 12, 20))

    removed = removed_readings(frame, [(minute(10), minute(14))], abnormal)

    assert removed == {"IG02": 0, "Tomcat01": 12}


def test_is_normal_without_windows_keeps_everything():
    frame = readings("cpu_high", CPU, [1.0, 2.0])

    assert frame.filter(is_normal([])).height == 2


def test_fit_levels_are_sorted_by_component_then_series():
    values = [float(v % 7) for v in range(MIN_READINGS)]
    frame = pl.concat(
        [
            readings("memory_rise", NOCACHE, values, "Tomcat01"),
            readings("cpu_high", CPU, values, "Tomcat01"),
            readings("memory_rise", NOCACHE, values, "Redis01"),
        ]
    ).sort("rule", "component", "series", "at")

    found = fit_levels(frame, [], (), 0.9)

    # By series alone, Tomcat01's CPU would come first; by component alone, either.
    assert found.select("component", "series").rows() == [
        ("Redis01", NOCACHE),
        ("Tomcat01", CPU),
        ("Tomcat01", NOCACHE),
    ]


# --- Bronze and the labels ----------------------------------------------------------------


def cpu_rows(day: int, values: list[float]) -> list[dict]:
    return [
        {**container(at(day, 10) + timedelta(minutes=m), CPU), "value": v}
        for m, v in enumerate(values)
    ]


def roots(day: int, count: int) -> list[dict]:
    """`count` root spans of Tomcat01 in the minute from 03-<day> 10:00:30 UTC+8."""
    return [{**span(at(day, 10, 0, 30), f"{n}", 10), "parent_id": f"{n}"} for n in range(count)]


def test_read_readings_read_the_kpis_and_the_spans_of_each_day_asked(tmp_path):
    s3 = S3Client.for_directory(tmp_path / "store")
    write_bronze(s3, "metric_container", D04, cpu_rows(4, [1.0, math.nan, 3.0]))
    write_bronze(s3, "trace_span", D04, roots(4, 20))
    write_bronze(s3, "metric_container", D05, cpu_rows(5, [9.0]))
    write_bronze(s3, "trace_span", D05, [])

    found = read_readings(s3, [D04])

    assert found.filter(pl.col("rule") == "cpu_high")["value"].to_list() == [1.0, 3.0]
    shares = found.filter(pl.col("rule") == "tier_share_low")
    assert shares.select("component", "value").rows() == [
        ("Tomcat01", 1.0),
        ("Tomcat02", 0.0),
        ("Tomcat03", 0.0),
        ("Tomcat04", 0.0),
    ]


def test_read_readings_with_a_span_day_missing_raises_before_reading(tmp_path):
    s3 = S3Client.for_directory(tmp_path / "store")
    for day in (D04, D05):
        write_bronze(s3, "metric_container", day, cpu_rows(day.day, [1.0]))
    write_bronze(s3, "trace_span", D04, [])

    with pytest.raises(MissingPartitionError, match="2021-03-05"):
        read_readings(s3, [D04, D05])


def test_read_readings_with_no_reading_on_any_day_raises_empty_source(tmp_path):
    s3 = S3Client.for_directory(tmp_path / "store")
    write_bronze(s3, "metric_container", D04, cpu_rows(4, [math.nan]))
    write_bronze(s3, "trace_span", D04, roots(4, 19))  # under min_tier_spans: no reading

    with pytest.raises(EmptySourceError, match=r"1 day\(s\) \['2021-03-04'\]"):
        read_readings(s3, [D04])


def test_read_readings_log_the_rows_spans_and_readings_of_each_day(tmp_path, monkeypatch):
    s3 = S3Client.for_directory(tmp_path / "store")
    write_bronze(s3, "metric_container", D04, cpu_rows(4, [1.0, 2.0]))
    write_bronze(s3, "trace_span", D04, roots(4, 3))
    records = capture(monkeypatch, fit_rule_levels.logger)

    read_readings(s3, [D04])

    assert any("2021-03-04: 2 KPI rows, 3 spans, 2 readings" in record for record in records)


def test_read_normal_period_gives_the_incident_and_exclusion_windows(tmp_path):
    s3 = S3Client.for_directory(tmp_path / "store")
    t0 = at(4, 9)
    write_labels(s3, D04, [label(t0, "Tomcat01", "network delay")])
    exclusions = tmp_path / "exclusions.toml"
    exclusions.write_text(EXCLUSION, encoding="utf-8")

    windows = read_normal_period(s3, [D04], exclusions)

    assert windows == [
        (t0 - timedelta(minutes=1), t0 + timedelta(minutes=15)),
        (at(4, 11, 59), at(4, 12, 25)),
    ]


# --- The rows written ---------------------------------------------------------------------


def test_state_rows_give_the_rule_level_quantile_and_points_as_payload():
    levels = pl.DataFrame(
        [("cpu_high", "Tomcat01", CPU, 77.5, 0.999, 3221)],
        schema={
            "rule": pl.String,
            "component": pl.String,
            "series": pl.String,
            "level": pl.Float64,
            "quantile": pl.Float64,
            "points": pl.UInt32,
        },
        orient="row",
    )

    rows = state_rows("v1", levels)

    assert [(r[0], r[1], r[2], r[3], r[4].obj) for r in rows] == [
        (
            "v1",
            "Tomcat01",
            CPU,
            "rule_level.v1",
            {"rule": "cpu_high", "level": 77.5, "quantile": 0.999, "points": 3221},
        )
    ]
    assert PAYLOAD_KIND == "rule_level.v1"
    assert type(rows[0][4].obj["points"]) is int


def test_fit_counts_count_the_series_of_each_rule_and_the_points():
    levels = pl.DataFrame(
        {"rule": ["cpu_high", "cpu_high", "memory_rise"], "points": [10, 20, 5]},
        schema={"rule": pl.String, "points": pl.UInt32},
    )

    counts = fit_counts(levels, {"IG02": 17, "Tomcat01": 0})

    assert counts["series"] == 3
    assert counts["series_cpu_high"] == 2
    assert counts["series_memory_rise"] == 1
    assert counts["series_nonheap_rise"] == 0
    assert counts["series_user_cpu_high"] == 0
    assert "series_tier_share_low" not in counts
    assert counts["points"] == 35
    assert counts["abnormal_removed_IG02"] == 17
    assert counts["abnormal_removed_Tomcat01"] == 0


# --- The refusals ---------------------------------------------------------------------


@pytest.fixture
def nothing_opened(monkeypatch):
    monkeypatch.setattr(fit_rule_levels.S3Client, "from_config", Forbidden("the object store"))
    monkeypatch.setattr(fit_rule_levels.psycopg, "connect", Forbidden("the database"))


def args(start: str, end: str, version_id: str = "v1") -> list[str]:
    return ["--start-date", start, "--end-date", end, "--version-id", version_id]


def test_main_with_a_range_holding_a_day_that_is_not_train_exits_1_naming_it(
    nothing_opened, monkeypatch
):
    records = capture(monkeypatch, fit_rule_levels.logger)

    assert main(args("2021-03-07", "2021-03-09")) == 1

    refusal = " ".join(records)
    assert "2021-03-09 (tuning)" in refusal
    assert "2021-03-07 (" not in refusal


def test_main_with_an_eval_day_exits_1_before_opening_anything(nothing_opened, monkeypatch):
    records = capture(monkeypatch, fit_rule_levels.logger)

    assert main(args("2021-03-23", "2021-03-23")) == 1
    assert "2021-03-23 (eval)" in " ".join(records)


def test_main_with_an_existing_version_exits_1_before_reading_bronze(monkeypatch):
    monkeypatch.setattr(fit_rule_levels.S3Client, "from_config", Forbidden("the object store"))
    monkeypatch.setattr(fit_rule_levels, "require_shelkyr_endpoints", lambda config: None)
    db = Answers(("rule_level",))
    monkeypatch.setattr(fit_rule_levels.psycopg, "connect", lambda *a, **k: Connection(db))
    records = capture(monkeypatch, fit_rule_levels.logger)

    assert main(args("2021-03-04", "2021-03-07", "taken")) == 1
    assert "'taken' already exists" in " ".join(records)


def test_check_quantile_accepts_a_value_between_half_and_one():
    assert fit_rule_levels.check_quantile("0.99") == 0.99


def test_fit_params_record_what_defines_the_levels(tmp_path, monkeypatch):
    exclusions = tmp_path / "exclusions.toml"
    exclusions.write_text(EXCLUSION, encoding="utf-8")
    monkeypatch.setattr(fit_rule_levels, "exclusions_path", lambda: exclusions)
    abnormal = tmp_path / "abnormal.toml"
    abnormal.write_text(ABNORMAL, encoding="utf-8")
    monkeypatch.setattr(fit_rule_levels, "abnormal_windows_path", lambda: abnormal)

    params = fit_rule_levels.fit_params("v1", [D04, D05], 0.99)

    assert params["version_id"] == "v1"
    assert params["kind"] == "rule_level"
    assert params["payload_kind"] == "rule_level.v1"
    assert params["days"] == "2021-03-04,2021-03-05"
    assert params["quantile"] == 0.99
    assert params["rules"] == (
        "cpu_high,jvm_cpu_high,inbound_gap_high,memory_rise,nonheap_rise,user_cpu_high"
    )
    assert params["rules_not_fitted"] == "tier_share_low"
    assert params["pooled_levels"] == "jvm_cpu_high=IG;user_cpu_high=IG"
    assert params["tiers"] == "MG=MG01,MG02;Tomcat=Tomcat01,Tomcat02,Tomcat03,Tomcat04"
    assert (params["min_calls"], params["pairing_minutes"], params["min_tier_spans"]) == (
        10,
        10,
        20,
    )
    assert (params["readings"], params["rise_within_minutes"]) == (3, 5)
    assert (params["min_readings"], params["min_distinct"], params["min_normal_points"]) == (
        MIN_READINGS,
        MIN_DISTINCT,
        MIN_NORMAL_POINTS,
    )
    assert (params["window_before_t0_s"], params["window_after_t0_s"]) == (60.0, 900.0)
    assert len(params["exclusions_sha256"]) == 64
    assert params["abnormal_windows_sha256"] == hashlib.sha256(abnormal.read_bytes()).hexdigest()
    assert params["abnormal_windows"] == 1


@pytest.mark.parametrize("quantile", ["0.5", "1", "1.5", "0.2"])
def test_main_with_a_quantile_outside_the_open_half_to_one_stops_before_opening_anything(
    nothing_opened, quantile
):
    with pytest.raises(SystemExit) as stopped:
        main([*args("2021-03-04", "2021-03-04"), "--quantile", quantile])

    assert stopped.value.code == 2


@pytest.mark.parametrize(
    "argv",
    [
        ["--start-date", "2021-03-04", "--end-date", "2021-03-04"],  # no version id
        ["--start-date", "2021-03-04", "--end-date", "2021-03-04", "--version-id", "Bad Id"],
    ],
)
def test_main_without_a_valid_version_id_stops_before_opening_anything(nothing_opened, argv):
    with pytest.raises(SystemExit) as stopped:
        main(argv)

    assert stopped.value.code == 2


def test_main_without_both_dates_stops_before_opening_anything(nothing_opened):
    with pytest.raises(SystemExit, match="--start-date and --end-date"):
        main(["--start-date", "2021-03-04", "--version-id", "v1"])


def test_main_with_the_end_before_the_start_stops(nothing_opened):
    with pytest.raises(SystemExit, match="before"):
        main(args("2021-03-05", "2021-03-04"))


def test_main_dry_run_fits_and_logs_the_counts_but_writes_nothing(tmp_path, monkeypatch):
    s3 = S3Client.for_directory(tmp_path / "store")
    write_bronze(
        s3, "metric_container", D04, cpu_rows(4, [float(v % 7) for v in range(MIN_READINGS)])
    )
    write_bronze(s3, "trace_span", D04, [])
    write_labels(s3, D04, [])
    exclusions = tmp_path / "exclusions.toml"
    exclusions.write_text(EXCLUSION, encoding="utf-8")
    monkeypatch.setattr(fit_rule_levels, "exclusions_path", lambda: exclusions)
    abnormal = tmp_path / "abnormal.toml"
    # Tomcat01 from 11:00 to 11:09: 10 readings of the normal period.
    tomcat = ABNORMAL.replace("IG02", "Tomcat01").replace("T12:00", "T11:00")
    abnormal.write_text(tomcat.replace("T12:10", "T11:09"), encoding="utf-8")
    monkeypatch.setattr(fit_rule_levels, "abnormal_windows_path", lambda: abnormal)
    monkeypatch.setattr(fit_rule_levels.S3Client, "from_config", lambda config: s3)
    monkeypatch.setattr(fit_rule_levels, "require_shelkyr_endpoints", lambda config: None)
    db = Answers(None)
    monkeypatch.setattr(fit_rule_levels.psycopg, "connect", lambda *a, **k: Connection(db))
    records = capture(monkeypatch, fit_rule_levels.logger)

    assert main([*args("2021-03-04", "2021-03-04"), "--dry-run"]) == 0

    # The existence check only: no INSERT, and no transaction (Answers has none).
    assert [params for _, params in db.statements] == [("v1",)]
    assert any("'series': 1" in r and "'series_cpu_high': 1" in r for r in records)
    assert any("'abnormal_removed_Tomcat01': 10" in r for r in records)
    assert any("1 abnormal window(s)" in r for r in records)


def test_main_with_an_invalid_abnormal_window_file_exits_1_before_reading_bronze(
    tmp_path, monkeypatch
):
    s3 = S3Client.for_directory(tmp_path / "store")  # empty: a read would miss a partition
    abnormal = tmp_path / "abnormal.toml"
    abnormal.write_text(ABNORMAL.replace("2021-03-04", "2021-03-09"), encoding="utf-8")
    monkeypatch.setattr(fit_rule_levels, "abnormal_windows_path", lambda: abnormal)
    monkeypatch.setattr(fit_rule_levels.S3Client, "from_config", lambda config: s3)
    monkeypatch.setattr(fit_rule_levels, "require_shelkyr_endpoints", lambda config: None)
    monkeypatch.setattr(
        fit_rule_levels.psycopg, "connect", lambda *a, **k: Connection(Answers(None))
    )
    records = capture(monkeypatch, fit_rule_levels.logger)

    assert main([*args("2021-03-04", "2021-03-04"), "--dry-run"]) == 1

    refusal = " ".join(records)
    assert "AbnormalWindowFileError" in refusal
    assert "2021-03-09 (tuning)" in refusal
    assert "MissingPartitionError" not in refusal
