"""The readings and decisions of the rule table (`ml.rule_features`), on frames of the bronze
schema with invented values: what the fit of the levels reads and what the parity fixture
pins for the Rust service. The fixture itself is held by `test_rule_levels_fixture.py`."""

import math
import tomllib
from datetime import datetime, timedelta

import polars as pl
import pytest
from replayer_bronze import REPO, at, container, log, span

from ml import rule_features
from ml.rule_features import (
    INBOUND_GAP,
    LOG_SHARE_DROP,
    MIN_CALLS,
    MIN_TIER_SPANS,
    PAIRING_MINUTES,
    READINGS,
    READINGS_SCHEMA,
    RISE_WITHIN_MINUTES,
    TIER_SHARE,
    TIERS,
    LogShareDrop,
    RuleSettings,
    component_type,
    decisions,
    inbound_call_gaps,
    inbound_calls,
    kpi_filter,
    kpi_readings,
    log_share_decisions,
    log_share_lines,
    log_share_readings,
    restarts,
    span_filter,
    statistics,
    tier_spans,
    trace_readings,
)
from storage.datasets import build_frame

CPU = "OSLinux-CPU_CPU_CPUCpuUtil"
USER_CPU = "OSLinux-CPU_CPU_CPUUserTime"
JVM_CPU = "JVM-Operating_JVM_JVM_CPULoad"
NOCACHE = "OSLinux-OSLinux_MEMORY_MEMORY_NoCacheMemPerc"
NONHEAP = "JVM-Memory_7779_JVM_Memory_NoHeapMemoryUsed"
UPTIME = "JVM-Runtime_7779_JVM_JVM_Uptime"
OTHER_UPTIME = "JVM-Runtime_7778_JVM_JVM_Uptime"
# The experiment whose edge gap and tier share the trace features take their parameters from.
FROZEN = REPO / "experiments/robust-z-floor1-gap1000-share20-apache03-rw50k-gate.toml"


def points(rows: list[tuple[str, str, int, float]]) -> pl.DataFrame:
    """Container rows of the bronze schema: (component, kpi, minute after 03-04 10:00, value)."""
    return build_frame(
        "bronze_bank_metric_container",
        [
            {**container(at(4, 10, minute), kpi), "cmdb_id": component, "value": value}
            for component, kpi, minute, value in rows
        ],
    )


def spans(rows: list[dict]) -> pl.DataFrame:
    return build_frame("bronze_bank_trace_span", rows)


def a_span(component: str, ids: tuple[str, str], end: tuple[int, float], duration: int):
    """A span of `component`, (`span_id`, `parent_id`) `ids`, ending at 03-04
    10:`end[0]`:`end[1]` UTC+8."""
    span_id, parent_id = ids
    row = span(at(4, 10, end[0], end[1]), span_id, duration)
    return {**row, "cmdb_id": component, "parent_id": parent_id}


def a_call(edge: tuple[str, str], n: int, end: tuple[int, float], gap: int) -> list[dict]:
    """A client span of the caller and the server span of the callee it parents (`edge`),
    both ending at `end`, the client `gap` ms longer."""
    caller, callee = edge
    client = a_span(caller, (f"c{n}", f"{n}0"), end, 100 + gap)
    server = a_span(callee, (f"{n}1", f"c{n}"), end, 100)
    return [client, server]


def minute(m: int) -> datetime:
    """`m` minutes after 03-04 10:00 UTC+8."""
    return at(4, 10) + timedelta(minutes=m)


def readings(rows: list[tuple[str, str, str, int, float]]) -> pl.DataFrame:
    """(rule, component, series, minute after 03-04 10:00, value), as `READINGS_SCHEMA`."""
    return pl.DataFrame(
        [(r, c, s, minute(m), v) for r, c, s, m, v in rows], schema=READINGS_SCHEMA, orient="row"
    ).sort("rule", "component", "series", "at")


def levels(rows: list[tuple[str, str, float]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={"component": pl.String, "series": pl.String, "level": pl.Float64},
        orient="row",
    )


NONE = RuleSettings()


def minutes(frame: pl.DataFrame) -> list[int]:
    """The minutes after 03-04 10:00 UTC+8 of the `at` column."""
    return [int((t - at(4, 10)) / timedelta(minutes=1)) for t in frame["at"]]


# --- Components and KPIs --------------------------------------------------------------


@pytest.mark.parametrize(
    ("component", "expected"),
    [("Tomcat01", "Tomcat"), ("dockerA1", "dockerA"), ("Mysql", "Mysql"), ("IG2b10", "IG2b")],
)
def test_component_type_is_the_cmdb_id_without_its_trailing_digits(component, expected):
    assert pl.select(component_type(pl.lit(component))).item() == expected


def test_kpi_readings_keep_the_suffixes_and_types_of_each_rule_only():
    frame = points(
        [
            ("Tomcat01", CPU, 0, 1.0),  # cpu_high reads every type
            ("dockerA1", CPU, 0, 2.0),  # not a type of the rules
            ("Tomcat01", JVM_CPU, 0, 3.0),  # jvm_cpu_high reads MG and IG only
            ("MG01", JVM_CPU, 0, 4.0),
            ("MG01", f"{JVM_CPU}_other", 0, 5.0),  # the suffix must end the name
            ("Redis01", NOCACHE, 0, 6.0),
        ]
    )

    found = kpi_readings(frame)

    assert found.select("rule", "component", "series", "value").rows() == [
        ("cpu_high", "Tomcat01", CPU, 1.0),
        ("jvm_cpu_high", "MG01", JVM_CPU, 4.0),
        ("memory_rise", "Redis01", NOCACHE, 6.0),
    ]
    assert found.schema == READINGS_SCHEMA
    # The scan filter keeps the same rows.
    assert frame.filter(kpi_filter())["value"].to_list() == [1.0, 4.0, 6.0]


def test_kpi_readings_read_user_cpu_on_ig_and_total_cpu_on_every_other_type():
    frame = points(
        [
            ("IG01", CPU, 0, 1.0),  # cpu_high no longer reads IG
            ("IG01", USER_CPU, 0, 2.0),
            ("Tomcat01", USER_CPU, 0, 3.0),  # user_cpu_high reads IG only
            ("Tomcat01", CPU, 0, 4.0),
            ("apache01", CPU, 0, 5.0),
        ]
    )

    found = kpi_readings(frame)

    assert found.select("rule", "component", "value").rows() == [
        ("cpu_high", "Tomcat01", 4.0),
        ("cpu_high", "apache01", 5.0),
        ("user_cpu_high", "IG01", 2.0),
    ]
    assert frame.filter(kpi_filter())["value"].to_list() == [2.0, 4.0, 5.0]


def test_kpi_readings_drop_non_finite_values_and_sort_by_time():
    frame = points(
        [("Tomcat01", CPU, 2, 3.0), ("Tomcat01", CPU, 0, math.nan), ("Tomcat01", CPU, 1, math.inf)]
        + [("Tomcat01", CPU, 3, 1.0), ("Tomcat01", CPU, 1, 2.0)]
    )

    found = kpi_readings(frame.unique(["timestamp", "kpi_name"], keep="last", maintain_order=True))

    assert minutes(found) == [1, 2, 3]
    assert found["value"].to_list() == [2.0, 3.0, 1.0]


# --- The rise ---------------------------------------------------------------------------


def test_statistics_rise_is_the_value_minus_the_lowest_of_the_minutes_before():
    # minute 0: 10; 1: 7; 6: 9 (lowest of [1, 6): 7, minute 1 is 5 minutes before: included);
    # 7: 12 (lowest of [2, 7): 9, minute 1 is out); 20: 5 (nothing in [15, 20): no rise)
    rows = [
        ("memory_rise", "Tomcat01", NOCACHE, m, v)
        for m, v in [(0, 10), (1, 7), (6, 9), (7, 12), (20, 5)]
    ]

    found = statistics(readings(rows))

    assert found["statistic"].to_list() == [None, -3.0, 2.0, 3.0, None]


def test_kpi_readings_of_two_points_at_one_time_keep_the_first():
    frame = points(
        [("Tomcat01", CPU, 0, 2.0), ("Tomcat01", CPU, 0, 5.0), ("Tomcat01", CPU, 1, 1.0)]
    )

    assert kpi_readings(frame)["value"].to_list() == [2.0, 1.0]


def test_statistics_rise_of_two_series_of_one_component_do_not_mix():
    # Two KPI names with the suffix on one component: each its own lowest.
    other = f"JVM-{NOCACHE}"
    rows = [
        ("memory_rise", "Tomcat01", NOCACHE, 0, 1.0),
        ("memory_rise", "Tomcat01", other, 1, 50.0),
        ("memory_rise", "Tomcat01", NOCACHE, 2, 3.0),
        ("memory_rise", "Tomcat01", other, 3, 52.0),
    ]

    found = statistics(readings(rows)).sort("at")

    assert found["statistic"].to_list() == [None, None, 2.0, 2.0]


def test_statistics_of_a_value_rule_is_its_value_and_series_do_not_mix():
    rows = [
        ("cpu_high", "Tomcat01", CPU, 0, 50.0),
        ("cpu_high", "Tomcat01", CPU, 1, 40.0),
        ("memory_rise", "Tomcat01", NOCACHE, 0, 1.0),
        ("memory_rise", "Tomcat02", NOCACHE, 1, 9.0),  # the lowest of another series is not read
    ]

    found = statistics(readings(rows))

    assert found["statistic"].to_list() == [50.0, 40.0, None, None]


# --- The trace features -----------------------------------------------------------------


def test_inbound_calls_mean_the_gaps_of_the_calls_of_each_callee_and_minute():
    rows = (
        a_call(("apache01", "Tomcat01"), 1, (0, 10), 10)
        + a_call(("Tomcat02", "Tomcat01"), 2, (0, 20), 30)  # another caller counts too
        + a_call(("Tomcat01", "Tomcat01"), 3, (0, 30), 50)  # itself too
        + a_call(("Tomcat01", "MG01"), 4, (0, 40), 7)
        + a_call(("Tomcat01", "Mysql01"), 5, (0, 50), 1000)  # not a type of the rule
    )

    found = inbound_calls(spans(rows))

    assert found.rows() == [
        ("MG01", at(4, 10), 1, 7.0),
        ("Tomcat01", at(4, 10), 3, 30.0),
    ]


def test_inbound_call_gaps_give_each_call_of_a_callee_type_its_gap_at_its_later_span():
    rows = [
        a_span("Tomcat01", ("c1", "10"), (0, 59), 500),
        a_span("MG01", ("11", "c1"), (1, 1), 100),
        *a_call(("Tomcat02", "Tomcat01"), 2, (2, 30), 30),
        *a_call(("Tomcat01", "Mysql01"), 5, (0, 50), 1000),  # not a type of the rule
    ]

    found = inbound_call_gaps(spans(rows)).sort("at")

    assert found.rows() == [
        ("MG01", at(4, 10, 1, 1), 400.0),
        ("Tomcat01", at(4, 10, 2, 30), 30.0),
    ]


def test_inbound_calls_count_a_call_in_the_minute_of_its_later_span_in_either_order():
    client_first = [
        a_span("Tomcat01", ("c1", "10"), (0, 59), 500),
        a_span("MG01", ("11", "c1"), (1, 1), 100),
    ]
    server_first = [
        a_span("MG01", ("21", "c2"), (2, 59), 100),
        a_span("Tomcat01", ("c2", "20"), (3, 1), 300),
    ]

    found = inbound_calls(spans(client_first + server_first))

    assert found.select("minute", "gap").rows() == [(at(4, 10, 1), 400.0), (at(4, 10, 3), 200.0)]


def test_inbound_calls_pair_spans_at_most_the_pairing_apart():
    limit = PAIRING_MINUTES
    rows = [
        a_span("Tomcat01", ("c1", "10"), (0, 0), 500),
        a_span("MG01", ("11", "c1"), (limit, 0), 100),  # exactly the pairing after: a call
        a_span("MG01", ("21", "c2"), (0, 0), 100),
        a_span("Tomcat01", ("c2", "20"), (limit, 0.001), 500),  # 1 ms more: none
    ]

    found = inbound_calls(spans(rows))

    assert found.select("minute", "calls").rows() == [(at(4, 10, limit), 1)]


def test_inbound_calls_ignore_a_root_and_a_server_span_of_a_numeric_parent():
    rows = [
        a_span("Tomcat01", ("c1", "10"), (0, 0), 500),
        a_span(
            "MG01", ("r1", "r1"), (0, 0), 100
        ),  # a root (it names itself), also a client span: no callee
        a_span("MG01", ("31", "30"), (0, 0), 100),  # parent is a number: not a callee
    ]

    assert inbound_calls(spans(rows)).is_empty()


def test_tier_spans_count_server_spans_of_members_with_zero_for_a_silent_member():
    rows = [
        a_span("MG01", ("11", "c1"), (0, 5), 10),  # callee
        a_span("MG01", ("12", "12"), (0, 6), 10),  # root
        a_span("MG01", ("13", "4"), (0, 7), 10),  # a numeric parent: not a server span
        a_span("MG02", ("c9", "14"), (0, 8), 10),  # a client span of MG02, parent numeric
        a_span("dockerA1", ("15", "c1"), (0, 9), 10),  # not a member of a tier
    ]

    found = tier_spans(spans(rows))

    assert found.rows() == [
        ("MG", "MG01", at(4, 10), 2, 2),
        ("MG", "MG02", at(4, 10), 0, 2),
    ]


def test_trace_readings_need_min_calls_and_min_tier_spans_and_sit_at_the_minute_end():
    calls = [
        row
        for n in range(MIN_CALLS - 1)
        for row in a_call(("apache01", "Tomcat01"), n, (0, 1), 100)
    ]
    calls += [
        row
        for n in range(MIN_CALLS)
        for row in a_call(("apache01", "Tomcat01"), 100 + n, (1, 1), 100)
    ]
    # Tomcat01's callee spans are server spans of its tier: 9 in minute 0, 10 in minute 1.
    roots = [a_span("Tomcat02", (f"9{n}", f"9{n}"), (1, 2), 5) for n in range(MIN_TIER_SPANS - 10)]
    roots += [a_span("Tomcat03", (f"8{n}", f"8{n}"), (0, 2), 5) for n in range(MIN_TIER_SPANS - 10)]

    found = trace_readings(spans(calls + roots))

    gap = found.filter(pl.col("series") == INBOUND_GAP)
    assert (minutes(gap), gap["value"].to_list()) == ([2], [100.0])
    share = found.filter(pl.col("series") == TIER_SHARE)
    assert share.select("component", "value").rows() == [
        ("Tomcat01", 0.5),
        ("Tomcat02", 0.5),
        ("Tomcat03", 0.0),
        ("Tomcat04", 0.0),
    ]
    assert minutes(share) == [2, 2, 2, 2]
    assert found.schema == READINGS_SCHEMA


def test_span_filter_keeps_every_span_a_trace_reading_needs_and_drops_others():
    calls = [row for n in range(MIN_CALLS) for row in a_call(("Tomcat01", "MG01"), n, (0, 1), 70)]
    roots = [a_span("Tomcat02", (f"9{n}", f"9{n}"), (0, 2), 5) for n in range(MIN_TIER_SPANS)]
    others = [
        a_span("Mysql01", ("71", "c0"), (0, 3), 5),  # a callee of a type no rule reads
        a_span("Tomcat02", ("72", "70"), (0, 3), 5),  # a numeric parent: no server span
    ]
    frame = spans(calls + roots + others)

    kept = frame.filter(span_filter())

    assert trace_readings(kept).equals(trace_readings(frame))
    assert not trace_readings(kept).is_empty()
    assert kept.height == frame.height - len(others)


# --- The decisions ----------------------------------------------------------------------


def test_decisions_of_a_value_rule_need_three_readings_at_or_above_the_level():
    values = [9.0, 10.0, 10.0, 8.0, 10.0, 11.0, 10.0, 12.0]
    gapped = [0, 1, 2, 3, 4, 30, 90, 91]  # the time between readings does not matter
    rows = [("cpu_high", "Tomcat01", CPU, m, v) for m, v in zip(gapped, values, strict=True)]

    found = decisions(readings(rows), levels([("Tomcat01", CPU, 10.0)]), NONE)

    assert minutes(found) == [90, 91]
    assert found.select("rule", "family").unique().rows() == [("cpu_high", "cpu")]


def test_decisions_of_a_below_rule_need_three_readings_at_or_below_the_level():
    values = [0.2, 0.1, 0.1, 0.1, 0.3, 0.05]
    rows = [("tier_share_low", "MG01", TIER_SHARE, m, v) for m, v in enumerate(values)]

    found = decisions(
        readings(rows), levels([]), RuleSettings(static_levels={"tier_share_low": 0.1})
    )

    assert minutes(found) == [3]
    assert found["family"].to_list() == ["network"]


def test_decisions_of_a_rise_rule_need_one_rise_at_or_above_the_level():
    values = [10.0, 12.0, 11.0, 15.0]  # rises: none, 2, 1, 5
    rows = [("memory_rise", "Redis01", NOCACHE, m, v) for m, v in enumerate(values)]

    found = decisions(readings(rows), levels([("Redis01", NOCACHE, 2.0)]), NONE)

    assert minutes(found) == [1, 3]
    assert found["family"].to_list() == ["memory", "memory"]


def test_decisions_count_the_readings_of_each_component_apart_on_one_series_name():
    # Tomcat01: 2 readings above; Tomcat02: then 1 above. Neither holds 3 of its own.
    rows = [
        ("cpu_high", "Tomcat01", CPU, 0, 50.0),
        ("cpu_high", "Tomcat01", CPU, 1, 50.0),
        ("cpu_high", "Tomcat02", CPU, 2, 50.0),
        ("cpu_high", "Tomcat02", CPU, 3, 1.0),
    ]
    levels_both = levels([("Tomcat01", CPU, 10.0), ("Tomcat02", CPU, 10.0)])

    assert decisions(readings(rows), levels_both, NONE).is_empty()


def test_decisions_of_a_series_without_a_level_are_none_and_levels_are_per_series():
    rows = [("cpu_high", c, CPU, m, 50.0) for c in ("Tomcat01", "Tomcat02") for m in range(3)]

    found = decisions(readings(rows), levels([("Tomcat02", CPU, 10.0)]), NONE)

    assert found.select("component").unique().rows() == [("Tomcat02",)]


def test_decisions_of_a_floored_rule_compare_with_the_larger_of_its_level_and_floor():
    # Redis01: level 0.5 under the floor 2; rises none, 1 (above the level, under the floor),
    # 2 (the floor), 1.5. Tomcat01: level 3 above the floor; rises none, 2.5, 3.
    rows = [
        ("memory_rise", "Redis01", NOCACHE, m, v) for m, v in enumerate([10.0, 11.0, 12.0, 11.5])
    ] + [("memory_rise", "Tomcat01", NOCACHE, m, v) for m, v in enumerate([40.0, 42.5, 43.0])]
    floored = levels([("Redis01", NOCACHE, 0.5), ("Tomcat01", NOCACHE, 3.0)])

    found = decisions(readings(rows), floored, RuleSettings(floors={"memory_rise": 2.0}))

    assert found.select("component", "at").rows() == [
        ("Redis01", minute(2)),
        ("Tomcat01", minute(2)),
    ]


def test_decisions_of_a_floored_value_rule_hold_the_larger_of_level_and_floor():
    values = [50.0, 50.0, 60.0, 60.0, 60.0]
    rows = [("cpu_high", "Tomcat01", CPU, m, v) for m, v in enumerate(values)]

    found = decisions(
        readings(rows), levels([("Tomcat01", CPU, 10.0)]), RuleSettings(floors={"cpu_high": 60.0})
    )

    assert minutes(found) == [4]


def test_decisions_floor_only_the_rule_it_names():
    rows = [("memory_rise", "Redis01", NOCACHE, m, v) for m, v in enumerate([10.0, 11.0])]

    found = decisions(
        readings(rows),
        levels([("Redis01", NOCACHE, 0.5)]),
        RuleSettings(floors={"nonheap_rise": 5.0}),
    )

    assert minutes(found) == [1]


def test_decisions_with_a_floor_of_an_unknown_rule_raise_naming_it():
    rows = [("memory_rise", "Redis01", NOCACHE, 0, 10.0)]

    with pytest.raises(ValueError, match="'memory_rize'") as refused:
        decisions(
            readings(rows), levels([("Redis01", NOCACHE, 0.5)]), RuleSettings({"memory_rize": 2.0})
        )

    # The rules that may have a floor are named: those firing above, not tier_share_low.
    assert "'memory_rise'" in str(refused.value)
    assert "'tier_share_low'" not in str(refused.value)


def test_rule_settings_with_a_floor_on_a_below_rule_raise_naming_it():
    with pytest.raises(ValueError, match="'tier_share_low'"):
        RuleSettings(floors={"tier_share_low": 0.2})


# --- The parameters are the detector's ---------------------------------------------------


def test_trace_parameters_are_those_of_the_frozen_detector_experiment():
    detector = tomllib.loads(FROZEN.read_text())["detector"]

    assert MIN_CALLS == detector["edge_gap"]["min_calls"]
    assert PAIRING_MINUTES == detector["edge_gap"]["pairing_minutes"]
    assert MIN_TIER_SPANS == detector["tier_share"]["min_tier_spans"]
    tiers = detector["tier_share"]["tiers"]
    assert {name: tuple(tiers[name]) for name in TIERS} == TIERS
    assert {rise["within_minutes"] for rise in detector["rise"]} == {RISE_WITHIN_MINUTES}


def test_rule_families_are_families_of_the_detector_and_names_are_unique():
    assert {rule.family for rule in rule_features.RULES} == {"cpu", "memory", "network"}
    assert len(rule_features.RULE_BY_NAME) == len(rule_features.RULES)


def test_rules_give_each_series_of_a_type_to_one_rule():
    pairs = [(kind, rule.series) for rule in rule_features.RULES for kind in rule.types]

    assert len(pairs) == len(set(pairs))
    # No suffix of a rule ends another's on a shared type: a KPI name is read by one rule.
    for one in rule_features.RULES:
        for other in rule_features.RULES:
            shared = set(one.types) & set(other.types)
            assert one is other or not shared or not one.series.endswith(other.series)


def test_rules_read_user_cpu_on_ig_and_total_cpu_on_every_other_type():
    by_name = rule_features.RULE_BY_NAME

    assert by_name["user_cpu_high"].types == ("IG",)
    assert by_name["user_cpu_high"].series == "CPU_CPU_CPUUserTime"
    assert (by_name["user_cpu_high"].family, by_name["user_cpu_high"].statistic) == ("cpu", "value")
    assert by_name["user_cpu_high"].direction == "above"
    assert set(by_name["cpu_high"].types) == set(rule_features.ALL_TYPES) - {"IG"}


def test_levels_are_one_per_type_for_user_and_jvm_cpu_on_ig_only():
    pooled = {(rule.name, kind) for rule in rule_features.RULES for kind in rule.pooled_types}

    assert pooled == {("user_cpu_high", "IG"), ("jvm_cpu_high", "IG")}
    assert all(set(rule.pooled_types) <= set(rule.types) for rule in rule_features.RULES)


# --- Static levels -------------------------------------------------------------------------


def test_decisions_of_a_static_rule_take_its_static_level_and_never_its_fitted_row():
    # Tomcat03 holds 0.05 (at the level) for 3 readings; Tomcat04 holds 0.06 (just above) with
    # a fitted row of 0.1 under which it would decide: the row is not read.
    rows = [("tier_share_low", "Tomcat03", TIER_SHARE, m, 0.05) for m in range(3)]
    rows += [("tier_share_low", "Tomcat04", TIER_SHARE, m, 0.06) for m in range(3)]
    fitted = levels([("Tomcat04", TIER_SHARE, 0.1)])

    found = decisions(readings(rows), fitted, RuleSettings(static_levels={"tier_share_low": 0.05}))

    assert found.select("component", "at").rows() == [("Tomcat03", minute(2))]


def test_decisions_of_a_static_rule_without_its_static_level_decide_nothing():
    rows = [("tier_share_low", "Tomcat03", TIER_SHARE, m, 0.0) for m in range(3)]

    found = decisions(readings(rows), levels([("Tomcat03", TIER_SHARE, 0.1)]), NONE)

    assert found.is_empty()


def test_rules_are_fitted_but_the_tier_share_whose_level_is_static():
    assert [rule.name for rule in rule_features.RULES if not rule.fitted] == ["tier_share_low"]
    assert rule_features.FITTED_RULES == tuple(r for r in rule_features.RULES if r.fitted)


@pytest.mark.parametrize(
    ("static_levels", "named"),
    [
        ({"cpu_high": 50.0}, "'cpu_high'"),  # a fitted rule
        ({"tier_share_lo": 0.05}, "'tier_share_lo'"),  # not a rule of the table
        ({"tier_share_low": -0.01}, "-0.01"),
        ({"tier_share_low": math.nan}, "nan"),
        ({"tier_share_low": math.inf}, "inf"),
    ],
)
def test_rule_settings_with_a_wrong_static_level_raise_naming_it(static_levels, named):
    with pytest.raises(ValueError, match=named):
        RuleSettings(static_levels=static_levels)


def test_rule_settings_accept_a_static_level_of_zero_and_a_silence_of_one_minute():
    settings = RuleSettings(static_levels={"tier_share_low": 0.0}, restart_silence_minutes=1)

    assert settings.static_levels == {"tier_share_low": 0.0}
    assert settings.restart_silence_minutes == 1


def test_rule_settings_with_a_static_level_of_a_fitted_rule_name_the_static_rules():
    with pytest.raises(ValueError, match=r"Expected one of \['tier_share_low'\]"):
        RuleSettings(static_levels={"cpu_high": 50.0})


# --- Floors of the inbound gap and the non-heap rise ----------------------------------------


def test_decisions_floor_the_inbound_gap_held_and_the_nonheap_rise():
    # Gap level 450 under the floor 500: 499.5 is between the two and breaks the hold.
    gaps = [700.0, 500.0, 499.5, 500.0, 500.0, 500.0]
    rows = [("inbound_gap_high", "MG01", INBOUND_GAP, m, v) for m, v in enumerate(gaps)]
    # Non-heap level 1e5 under the floor 2e6: rises none, 1e5, 2e6 - 1, 2e6.
    heap = [5.0e7, 5.01e7, 51_999_999.0, 5.2e7]
    rows += [("nonheap_rise", "MG01", NONHEAP, 10 + m, v) for m, v in enumerate(heap)]
    floored = levels([("MG01", INBOUND_GAP, 450.0), ("MG01", NONHEAP, 1e5)])
    settings = RuleSettings(floors={"inbound_gap_high": 500.0, "nonheap_rise": 2e6})

    found = decisions(readings(rows), floored, settings)

    assert found.select("rule", "at").rows() == [
        ("inbound_gap_high", minute(5)),
        ("nonheap_rise", minute(13)),
    ]


# --- Restarts and the silence after them -----------------------------------------------------


def test_restarts_are_the_uptime_points_lower_than_their_series_previous_point():
    frame = points(
        [
            ("MG02", UPTIME, 1, 160.0),  # out of time order: compared in time order
            ("MG02", UPTIME, 0, 100.0),  # the first point of a series is no restart
            ("MG02", UPTIME, 2, 160.0),  # equal: no restart
            ("MG02", UPTIME, 3, 5.0),  # lower: a restart
            ("MG02", UPTIME, 4, math.nan),  # not a point: 6 is compared with 5
            ("MG02", UPTIME, 5, 6.0),
            ("MG02", UPTIME, 6, 4.0),
            ("MG02", f"{UPTIME}_other", 6, 1.0),  # another KPI name: not the suffix
            ("MG02", OTHER_UPTIME, 8, 200.0),  # another series of MG02: 100 is not after it
            ("MG01", UPTIME, 7, 500.0),  # MG01's points: 100 of MG02 is not after them
            ("MG01", UPTIME, 8, 400.0),
            ("Tomcat01", CPU, 7, 1.0),
        ]
    )

    found = restarts(frame)

    assert found.rows() == [
        ("MG01", UPTIME, minute(8)),
        ("MG02", UPTIME, minute(3)),
        ("MG02", UPTIME, minute(6)),
    ]


def test_restarts_of_two_points_at_one_time_keep_the_first():
    frame = points(
        [("MG02", UPTIME, 0, 100.0), ("MG02", UPTIME, 1, 160.0), ("MG02", UPTIME, 1, 1.0)]
    )

    assert restarts(frame).is_empty()


def restart_at(component: str, m: int) -> pl.DataFrame:
    return pl.DataFrame(
        [(component, UPTIME, minute(m))],
        schema={"component": pl.String, "series": pl.String, "at": rule_features.TIME},
        orient="row",
    )


def rises_at(component: str, at_minutes: list[int], series: str = NOCACHE) -> list[tuple]:
    """Readings of `component` giving a rise of 3 at each of `at_minutes` (from 10 to 13)."""
    rule = "memory_rise" if series == NOCACHE else "nonheap_rise"
    return [
        (rule, component, series, m, v)
        for at in at_minutes
        for m, v in ((at - 1, 10.0), (at, 13.0))
    ]


SILENCE = RuleSettings(floors={"memory_rise": 2.0}, restart_silence_minutes=60)


def test_decisions_of_a_silent_rule_are_dropped_from_the_restart_for_the_silence():
    # Restart at minute 3: a rise before it decides, one at its time (the restart counts
    # first) and one 30 minutes after are silenced, one 60 minutes after decides.
    rows = rises_at("MG02", [1, 3, 33, 63])

    found = decisions(
        readings(rows), levels([("MG02", NOCACHE, 1.0)]), SILENCE, restart_at("MG02", 3)
    )

    assert found["at"].to_list() == [minute(1), minute(63)]


def test_decisions_of_a_silent_rule_1_ms_short_of_the_silence_are_dropped():
    short = minute(63) - timedelta(milliseconds=1)
    frame = pl.DataFrame(
        [("memory_rise", "MG02", NOCACHE, t, v) for t, v in ((minute(62), 10.0), (short, 13.0))],
        schema=READINGS_SCHEMA,
        orient="row",
    )

    found = decisions(frame, levels([("MG02", NOCACHE, 1.0)]), SILENCE, restart_at("MG02", 3))

    assert found.is_empty()


def test_decisions_are_silenced_by_the_component_s_last_restart_at_or_before_them():
    rows = rises_at("MG02", [80])
    two = pl.concat([restart_at("MG02", 3), restart_at("MG02", 70)])

    found = decisions(readings(rows), levels([("MG02", NOCACHE, 1.0)]), SILENCE, two)

    assert found.is_empty()


def test_decisions_keep_a_rule_not_silent_another_component_and_a_run_without_silence():
    rows = rises_at("MG02", [5]) + rises_at("MG01", [5]) + rises_at("MG02", [6], NONHEAP)
    rows += [("jvm_cpu_high", "MG02", JVM_CPU, m, 9.0) for m in (4, 5, 6)]
    both = levels(
        [("MG02", NOCACHE, 1.0), ("MG01", NOCACHE, 1.0), ("MG02", NONHEAP, 1.0)]
        + [("MG02", JVM_CPU, 2.0)]
    )

    silenced = decisions(readings(rows), both, SILENCE, restart_at("MG02", 3))
    loud = decisions(readings(rows), both, RuleSettings(), restart_at("MG02", 3))

    assert silenced.select("rule", "component").rows() == [
        ("memory_rise", "MG01"),
        ("jvm_cpu_high", "MG02"),
    ]
    assert loud.height == 4


def test_rules_silent_after_a_restart_are_the_memory_rises():
    silent = {rule.name for rule in rule_features.RULES if rule.silent_after_restart}

    assert silent == {"memory_rise", "nonheap_rise"}


@pytest.mark.parametrize("minutes_", [0, -5, 1.5, True])
def test_rule_settings_with_a_silence_that_is_not_an_integer_of_at_least_1_raise(minutes_):
    with pytest.raises(ValueError, match=f"{minutes_!r} minutes"):
        RuleSettings(restart_silence_minutes=minutes_)


# --- The log share drop ----------------------------------------------------------------------

DROP = LogShareDrop(
    family="network",
    log_name="apache_access_log",
    components=("apache01", "apache02"),
    min_lines=5,
    level=0.2,
    hold_readings=3,
    prior_minutes=6,
    prior_level=0.25,
    min_prior_readings=4,
)


def logs(counts: dict[int, tuple[int, int]], extra: list[dict] | None = None) -> pl.DataFrame:
    """Access-log lines of the bronze schema: by minute after 03-04 10:00 UTC+8, (apache01's,
    apache02's) lines, at its 30th second."""
    rows = [
        {**log(at(4, 10, m, 30), f"{m}-{c}-{n}"), "cmdb_id": c, "log_name": "apache_access_log"}
        for m, pair in counts.items()
        for c, count in zip(("apache01", "apache02"), pair, strict=True)
        for n in range(count)
    ]
    return build_frame("bronze_bank_log_service", rows + (extra or []))


def test_log_share_lines_count_each_component_with_zero_for_a_silent_one_and_nothing_else():
    others = [
        {**log(at(4, 10, 0, 1), "x1"), "cmdb_id": "apache01", "log_name": "apache_error_log"},
        {**log(at(4, 10, 0, 2), "x2"), "cmdb_id": "Tomcat01", "log_name": "apache_access_log"},
        {**log(at(4, 10, 3, 2), "x3"), "cmdb_id": "Tomcat01", "log_name": "apache_access_log"},
    ]

    found = log_share_lines(logs({0: (3, 0), 1: (1, 1)}, others), DROP)

    assert found.rows() == [
        ("apache01", minute(0), 3, 3),
        ("apache01", minute(1), 1, 2),
        ("apache02", minute(0), 0, 3),
        ("apache02", minute(1), 1, 2),
    ]


def test_log_share_readings_need_min_lines_and_sit_at_the_minute_end():
    found = log_share_readings(logs({0: (4, 0), 1: (4, 1), 2: (0, 5)}), DROP)

    assert found.select("component", "at", "value").rows() == [
        ("apache01", minute(2), 0.8),
        ("apache01", minute(3), 0.0),
        ("apache02", minute(2), 0.2),
        ("apache02", minute(3), 1.0),
    ]
    assert set(found["rule"]) == {LOG_SHARE_DROP}
    assert set(found["series"]) == {"log_share:apache_access_log"}
    assert found.schema == READINGS_SCHEMA


def share_readings(values: dict[int, float], component: str = "apache02") -> pl.DataFrame:
    rows = [(LOG_SHARE_DROP, component, DROP.series, m, v) for m, v in values.items()]
    return readings(rows)


def test_log_share_decisions_hold_the_level_after_a_prior_share_at_or_above_its_level():
    # Prior of the first held reading (minute 10): minutes 4 to 9, six readings of 0.4.
    values = {m: 0.4 for m in range(4, 10)} | {10: 0.2, 11: 0.0, 12: 0.2, 14: 0.2, 15: 0.3}

    found = log_share_decisions(share_readings(values), DROP)

    # 12: 10 to 12 held, prior 0.4; 14: 11 to 14 held, prior of 11 (5 to 10) still 0.4; 15 at 0.3.
    assert found["at"].to_list() == [minute(12), minute(14)]
    assert found.select("rule", "family", "component", "series").unique().rows() == [
        (LOG_SHARE_DROP, "network", "apache02", DROP.series)
    ]


def test_log_share_decisions_stop_once_the_prior_share_is_under_its_level():
    # A share that stays at 0: the prior of the first held reading falls under 0.25.
    values = {m: 0.4 for m in range(0, 6)} | {m: 0.0 for m in range(6, 14)}

    found = log_share_decisions(share_readings(values), DROP)

    # Prior of 6 (0-5): 0.4; of 7 (1-6): 0.4; of 8 (2-7): median of 0.4 x4, 0 x2 = 0.4;
    # of 9 (3-8): 0.4 x3, 0 x3 = 0.2.
    assert found["at"].to_list() == [minute(8), minute(9), minute(10)]


def test_log_share_decisions_need_min_prior_readings_in_the_prior_minutes():
    # Prior of the first held reading 10: minutes 4 to 9 hold 3 readings, then 4 for reading 11.
    values = {3: 0.4, 7: 0.4, 8: 0.4, 9: 0.4, 10: 0.2, 11: 0.2, 12: 0.2, 13: 0.2}

    found = log_share_decisions(share_readings(values), DROP)

    # Reading 13: first held 11, prior of 5 to 10: 0.4 x3, 0.2: 4 readings, median 0.4.
    assert found["at"].to_list() == [minute(13)]


def test_log_share_decisions_take_the_mean_of_the_two_middle_values_of_an_even_prior():
    # Priors of 10 (4-9): 0.25 x2 and 0.24 x2 = 0.245, under; of 11 (5-10): 0.25 x2, 0.24, 0.2
    # sorted 0.2, 0.24, 0.25, 0.25: (0.24 + 0.25) / 2, under.
    values = {6: 0.24, 7: 0.25, 8: 0.24, 9: 0.25, 10: 0.2, 11: 0.2, 12: 0.2}
    values_at = {6: 0.26, 7: 0.25, 8: 0.24, 9: 0.25, 10: 0.2, 11: 0.2, 12: 0.2}

    assert log_share_decisions(share_readings(values), DROP).is_empty()
    # 0.24, 0.25, 0.25, 0.26: (0.25 + 0.25) / 2 = 0.25, at the level.
    assert log_share_decisions(share_readings(values_at), DROP)["at"].to_list() == [minute(12)]


def test_log_share_decisions_count_the_series_of_each_component_apart():
    values = {m: 0.4 for m in range(0, 6)}
    frame = pl.concat(
        [share_readings(values, "apache01"), share_readings({6: 0.1, 7: 0.1, 8: 0.1})]
    ).sort("rule", "component", "series", "at")

    assert log_share_decisions(frame, DROP).is_empty()


@pytest.mark.parametrize(
    ("change", "named"),
    [
        ({"min_lines": 0}, "min_lines 0"),
        ({"hold_readings": 0}, "hold_readings 0"),
        ({"prior_minutes": 0}, "prior_minutes 0"),
        ({"min_prior_readings": 0}, "min_prior_readings 0"),
        ({"min_lines": 2.5}, "min_lines 2.5"),
        ({"family": ""}, "family and log_name"),
        ({"log_name": ""}, "family and log_name"),
        ({"components": ("apache01",)}, "components"),
        ({"components": ("apache01", "apache01")}, "components"),
        ({"level": -0.1}, "level -0.1"),
        ({"level": 0.3}, "level 0.3"),
        ({"level": 0.25}, "level 0.25"),
        ({"prior_level": 1.5}, "prior_level 1.5"),
        ({"min_prior_readings": 7}, "min_prior_readings above prior_minutes"),
    ],
)
def test_log_share_drop_with_a_wrong_parameter_raises_naming_it(change, named):
    with pytest.raises(ValueError, match=named):
        LogShareDrop(**{**DROP.__dict__, **change})


def test_log_share_drop_accepts_its_bounds():
    bounds = LogShareDrop(**{**DROP.__dict__, "level": 0.0, "prior_level": 1.0})
    shortest = LogShareDrop(**{**DROP.__dict__, "min_prior_readings": 6, "prior_minutes": 6})
    ones = ("min_lines", "hold_readings", "prior_minutes", "min_prior_readings")
    least = LogShareDrop(**{**DROP.__dict__, **dict.fromkeys(ones, 1)})

    assert (bounds.level, bounds.prior_level, shortest.min_prior_readings) == (0.0, 1.0, 6)
    assert (least.min_lines, least.hold_readings, least.prior_minutes) == (1, 1, 1)


# --- The experiment of these rules -------------------------------------------------------------


def test_rule_levels_v4_experiment_is_valid_for_the_reference():
    detector = tomllib.loads((REPO / "experiments/rule-levels-v4.toml").read_text())["detector"]
    table = detector["rule_levels"]

    settings = RuleSettings(
        floors=table["floors"],
        static_levels=table["static_levels"],
        restart_silence_minutes=table["restart_silence_minutes"],
    )
    drop = LogShareDrop(
        **{
            **detector["log_share_drop"],
            "components": tuple(detector["log_share_drop"]["components"]),
        }
    )

    assert table["rules"] == [rule.name for rule in rule_features.RULES]
    assert set(settings.static_levels) == {r.name for r in rule_features.RULES if not r.fitted}
    assert table["hold_readings"] == READINGS
    assert (drop.family, drop.min_lines) == ("network", MIN_TIER_SPANS)


def test_decisions_with_a_silence_and_no_restart_points_silence_nothing():
    rows = rises_at("MG02", [5])

    found = decisions(readings(rows), levels([("MG02", NOCACHE, 1.0)]), SILENCE)

    assert found["at"].to_list() == [minute(5)]


# --- The rise rules ---------------------------------------------------------------------------

FS = "OSLinux-OSLinux_FILESYSTEM_-tomcat_FSCapacity"
FS_HOME = "OSLinux-OSLinux_FILESYSTEM_-home_FSCapacity"
READ_WRITE = "OSLinux-OSLinux_LOCALDISK_LOCALDISK-sdb_DSKReadWrite"
SPACE = rule_features.Rise("disk_space", "_FSCapacity", 5.0, 5)
IO = rule_features.Rise("disk_io", "LOCALDISK-sdb_DSKReadWrite", 50000.0, 5)


def fs_points(rows: list[tuple[float, float]], component: str = "Tomcat01", kpi: str = FS):
    """Container rows of `kpi` on `component`: (seconds after 03-04 10:00 UTC+8, value)."""
    return build_frame(
        "bronze_bank_metric_container",
        [
            {**container(at(4, 10, second=s), kpi), "cmdb_id": component, "value": v}
            for s, v in rows
        ],
    )


def decided_seconds(frame: pl.DataFrame) -> list[float]:
    return [(t - at(4, 10)).total_seconds() for t in frame["at"]]


def test_rise_decisions_decide_a_rise_at_or_above_rise_min_over_the_lowest_before():
    points = fs_points([(0, 50.0), (60, 52.0), (120, 55.0), (180, 54.999), (240, 59.0)])

    found = rule_features.rise_decisions(points, [SPACE])

    # 55 - 50 = 5 decides; 54.999 - 50 does not; 59 - 50 decides.
    assert decided_seconds(found) == [120, 240]
    assert found["rise"].to_list() == [5.0, 9.0]
    assert found.select("rule", "family").unique().rows() == [("disk_space_rise", "disk_space")]


def test_rise_decisions_read_the_lowest_from_exactly_within_minutes_before_and_not_earlier():
    # The low point at 0 s is in [300 - 300, 300) for the point at 300 s, not for 300.001 s.
    at_bound = fs_points([(0, 50.0), (299, 54.0), (300, 55.0)])
    past_bound = fs_points([(0, 50.0), (299, 54.0), (300.001, 55.0)])

    assert decided_seconds(rule_features.rise_decisions(at_bound, [SPACE])) == [300]
    assert rule_features.rise_decisions(past_bound, [SPACE]).is_empty()


def test_rise_decisions_without_an_earlier_point_or_on_a_drop_decide_nothing():
    alone = fs_points([(0, 90.0)])
    drop = fs_points([(0, 90.0), (60, 50.0), (120, 50.0)])

    assert rule_features.rise_decisions(alone, [SPACE]).is_empty()
    assert rule_features.rise_decisions(drop, [SPACE]).is_empty()


def test_rise_decisions_decide_again_on_a_held_level_while_its_low_point_is_in_the_window():
    points = fs_points([(0, 50.0), (60, 60.0), (120, 60.0), (300, 60.0), (360, 60.0)])

    # The low point at 0 s leaves the window of the point at 360 s.
    assert decided_seconds(rule_features.rise_decisions(points, [SPACE])) == [60, 120, 300]


def test_rise_decisions_keep_the_first_of_equal_times_and_drop_non_finite_values():
    points = fs_points([(0, 50.0), (60, 56.0), (60, 50.0), (120, math.nan), (180, math.inf)])

    found = rule_features.rise_decisions(points, [SPACE])

    assert decided_seconds(found) == [60]


def test_rise_decisions_keep_series_and_components_apart_and_read_any_component():
    points = pl.concat(
        [
            fs_points([(0, 50.0)]),
            fs_points([(60, 56.0)], kpi=FS_HOME),  # another series: no earlier point
            fs_points([(60, 56.0)], component="Tomcat02"),  # another component: none either
            fs_points([(0, 1.0), (60, 7.0)], component="dockerA1"),  # no type filter
        ]
    )

    found = rule_features.rise_decisions(points, [SPACE])

    assert found.select("component", "series").rows() == [("dockerA1", FS)]


def test_rise_decisions_give_each_rule_the_kpis_of_its_suffix_only():
    points = pl.concat(
        [
            fs_points([(0, 50.0), (60, 56.0)]),
            fs_points([(0, 0.0), (60, 50000.0)], kpi=READ_WRITE),
            fs_points([(0, 0.0), (60, 90.0)], kpi="OSLinux-CPU_CPU_CPUCpuUtil"),
        ]
    )

    found = rule_features.rise_decisions(points, [SPACE, IO])

    assert found.select("rule", "series").sort("rule").rows() == [
        ("disk_io_rise", READ_WRITE),
        ("disk_space_rise", FS),
    ]
    assert rule_features.rise_decisions(points, []).columns == found.columns


def test_rises_of_read_one_table_or_an_array_in_its_order():
    space = {"family": "disk_space", "suffix": "_FSCapacity", "rise_min": 5.0, "within_minutes": 5}
    io = {
        "family": "disk_io",
        "suffix": "LOCALDISK-sdb_DSKReadWrite",
        "rise_min": 50000.0,
        "within_minutes": 5,
    }

    assert rule_features.rises_of(space) == (SPACE,)
    assert rule_features.rises_of([io, space]) == (IO, SPACE)


@pytest.mark.parametrize(
    ("section", "named"),
    [
        ([], "non-empty array"),
        ("_FSCapacity", "non-empty array"),
        ({"family": "disk_space", "suffix": "_FSCapacity", "rise_min": 5.0}, "exactly"),
        ({"family": "x", "suffix": "_a", "rise_min": 5.0, "within_minutes": 5, "y": 1}, "exactly"),
        ({"family": "", "suffix": "_a", "rise_min": 5.0, "within_minutes": 5}, "family ''"),
        ({"family": "x", "suffix": "_a", "rise_min": 0, "within_minutes": 5}, "rise_min 0"),
        ({"family": "x", "suffix": "_a", "rise_min": math.inf, "within_minutes": 5}, "rise_min"),
        ({"family": "x", "suffix": "_a", "rise_min": True, "within_minutes": 5}, "rise_min"),
        ({"family": "x", "suffix": "_a", "rise_min": 1.0, "within_minutes": 0}, "within_minutes"),
        ({"family": "x", "suffix": "_a", "rise_min": 1.0, "within_minutes": 1.5}, "within"),
    ],
)
def test_rises_of_a_wrong_section_raise_naming_it(section, named):
    with pytest.raises(ValueError, match=named):
        rule_features.rises_of(section)


def test_rises_of_two_rules_of_one_family_or_of_overlapping_suffixes_raise():
    space = {"family": "disk_space", "suffix": "_FSCapacity", "rise_min": 5.0, "within_minutes": 5}
    longer = {**space, "family": "home", "suffix": "-home_FSCapacity"}

    with pytest.raises(ValueError, match="'disk_space' twice"):
        rule_features.rises_of([space, {**space, "suffix": "_other"}])
    with pytest.raises(ValueError, match="one ends with the other"):
        rule_features.rises_of([space, longer])
    with pytest.raises(ValueError, match="one ends with the other"):
        rule_features.rises_of([longer, space])


def test_rise_accepts_the_lowest_values_allowed():
    least = rule_features.Rise("x", "_a", 0.001, 1)

    assert (least.rise_min, least.within_minutes) == (0.001, 1)
    assert rule_features.Rise("x", "_a", 3, 1).rise_min == 3


def v4_detector() -> dict:
    return tomllib.loads((REPO / "experiments/rule-levels-v4.toml").read_text())["detector"]


def test_detector_rules_of_rule_levels_v4_hold_its_settings_rises_and_log_share_drop():
    found = rule_features.DetectorRules.of_section(v4_detector())

    assert found.normal_state == "rule-levels-train-v4"
    assert found.rises == (SPACE, IO)
    assert found.settings.restart_silence_minutes == 60
    assert dict(found.settings.floors) == {
        "memory_rise": 2.0,
        "inbound_gap_high": 500.0,
        "nonheap_rise": 2000000.0,
    }
    assert dict(found.settings.static_levels) == {"tier_share_low": 0.05}
    assert found.log_share_drop is not None
    assert found.log_share_drop.components == ("apache01", "apache02")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("rules", ["cpu_high"]),
        ("hold_readings", 2),
        ("rise_within_minutes", 10),
        ("min_calls", 5),
        ("pairing_minutes", 5),
        ("min_tier_spans", 10),
        ("tiers", {"MG": ["MG01", "MG02"]}),
    ],
)
def test_detector_rules_of_another_rule_table_raise_naming_the_key(key, value):
    detector = v4_detector()
    detector["rule_levels"][key] = value

    with pytest.raises(ValueError, match=f"rule_levels.{key} = "):
        rule_features.DetectorRules.of_section(detector)


def test_detector_rules_without_rise_log_share_drop_or_settings_have_none():
    detector = v4_detector()
    for key in ("rise", "log_share_drop"):
        del detector[key]
    for key in ("floors", "static_levels", "restart_silence_minutes"):
        del detector["rule_levels"][key]

    found = rule_features.DetectorRules.of_section(detector)

    assert (found.rises, found.log_share_drop) == ((), None)
    assert found.settings == RuleSettings()


def test_rise_decisions_ignore_a_later_point_of_an_equal_time_even_when_it_would_rise():
    points = fs_points([(0, 50.0), (60, 50.0), (60, 56.0)])

    assert rule_features.rise_decisions(points, [SPACE]).is_empty()


# --- The log count drop ---------------------------------------------------------------------

ACCESS = "apache_access_log"
TOMCAT_ACCESS = "localhost_access_log"
APACHES = ("apache01", "apache02")
COUNT_DROP = rule_features.LogCountDrop("network", ACCESS, APACHES, 0.5, 10.0, 30, 10)
GATED = rule_features.LogCountDrop(
    "network",
    ACCESS,
    APACHES,
    0.5,
    10.0,
    30,
    10,
    rule_features.LogCountGate(TOMCAT_ACCESS, ("Tomcat01", "Tomcat02"), 0.5),
)
T0 = at(4, 10)  # 03-04 10:00 UTC+8, a whole minute


def minute_at(index: int) -> datetime:
    return T0 + timedelta(minutes=index)


def lines_of(index: int, counts: dict[tuple[str, str], int]) -> list[dict]:
    """Log rows in minute `index`: `counts` per (component, log name), a tenth of a second
    apart from the minute's first second."""
    rows, n = [], 0
    for (component, log_name), lines in counts.items():
        for _ in range(lines):
            moment = minute_at(index) + timedelta(seconds=1, milliseconds=100 * n)
            rows.append(
                {**log(moment, f"l{index}-{n}"), "cmdb_id": component, "log_name": log_name}
            )
            n += 1
    return rows


def server_spans_of(index: int, counts: dict[str, int], parent: str = "client-1") -> list[dict]:
    """Spans in minute `index` whose parent is `parent`: a client id makes them server spans."""
    rows, n = [], 0
    for component, spans in counts.items():
        for _ in range(spans):
            moment = minute_at(index) + timedelta(seconds=2, milliseconds=100 * n)
            rows.append(
                {**span(moment, f"{index}{n:04d}"), "cmdb_id": component, "parent_id": parent}
            )
            n += 1
    return rows


def apache_minutes(indices: range, lines: int = 20) -> list[dict]:
    return [row for i in indices for row in lines_of(i, {(c, ACCESS): lines for c in APACHES})]


def count_decided(
    logs: list[dict], drop=COUNT_DROP, spans: list[dict] | None = None, end_index: int = 13
) -> list[tuple[int, str]]:
    """(minute index, component) of each decision, read from T0 to the start of `end_index`."""
    found = rule_features.log_count_decisions(
        build_frame("bronze_bank_log_service", logs),
        build_frame("bronze_bank_trace_span", spans or []),
        drop,
        (T0, minute_at(end_index)),
    )
    assert set(found["rule"]) <= {"log_count_drop"} and set(found["family"]) <= {"network"}
    return [
        (int((at_ - T0) / timedelta(minutes=1)) - 1, c)
        for at_, c in found.select("at", "component").rows()
    ]


def test_log_count_decisions_test_a_minute_on_min_points_minutes_before_it_and_not_fewer():
    # Minute 9 has 9 minutes before it, minute 10 has 10.
    nine = count_decided(apache_minutes(range(9)), end_index=10)
    ten = count_decided(apache_minutes(range(10)), end_index=11)

    assert nine == []
    assert ten == [(10, "apache01"), (10, "apache02")]


def test_log_count_decisions_decide_a_count_at_ratio_times_the_median_and_not_one_more():
    logs = apache_minutes(range(12)) + lines_of(
        12, {("apache01", ACCESS): 10, ("apache02", ACCESS): 11}
    )

    assert count_decided(logs) == [(12, "apache01")]


def test_log_count_decisions_test_only_a_median_at_or_above_min_reference():
    at_min = count_decided(apache_minutes(range(12), lines=10))
    # Six minutes of 9 and six of 10: a median of 9.5.
    under = count_decided(
        [row for i in range(12) for row in lines_of(i, {(c, ACCESS): 9 + i % 2 for c in APACHES})]
    )

    assert at_min == [(12, "apache01"), (12, "apache02")]
    assert under == []


def test_log_count_decisions_count_only_the_log_of_a_listed_component():
    logs = apache_minutes(range(12)) + lines_of(
        12, {("apache01", "error_log"): 20, ("Tomcat01", ACCESS): 20, ("apache02", ACCESS): 20}
    )

    assert count_decided(logs) == [(12, "apache01")]


def test_log_count_decisions_read_the_window_before_the_minute_its_first_minute_included():
    short = rule_features.LogCountDrop("network", ACCESS, APACHES, 0.5, 10.0, 3, 3)
    # 20, 20, 20 then 0: minute 3 decides; minute 4 against 20, 20, 0 too; minute 5 against
    # 20, 0, 0 does not (a median of 0).
    decided = count_decided(apache_minutes(range(3)), drop=short, end_index=6)

    assert decided == [(3, "apache01"), (3, "apache02"), (4, "apache01"), (4, "apache02")]


def test_log_count_decisions_judge_a_minute_once_its_end_is_read_and_not_before():
    logs = apache_minutes(range(12))
    open_minute = rule_features.log_count_decisions(
        build_frame("bronze_bank_log_service", logs),
        build_frame("bronze_bank_trace_span", []),
        COUNT_DROP,
        (T0, minute_at(13) - timedelta(milliseconds=1)),
    )

    assert count_decided(logs, end_index=13) == [(12, "apache01"), (12, "apache02")]
    assert open_minute.is_empty()


def test_log_count_decisions_cover_the_minutes_from_the_one_of_the_start():
    # Read from minute 1 on: minute 10 has nine minutes before it, from the start.
    found = rule_features.log_count_decisions(
        build_frame("bronze_bank_log_service", apache_minutes(range(10))),
        build_frame("bronze_bank_trace_span", []),
        COUNT_DROP,
        (minute_at(1) + timedelta(seconds=30), minute_at(11)),
    )

    assert found.is_empty()


GATE_BASELINE = {("Tomcat01", TOMCAT_ACCESS): 10, ("Tomcat02", TOMCAT_ACCESS): 10}


def gated_minutes(indices: range) -> tuple[list[dict], list[dict]]:
    logs = [
        row
        for i in indices
        for row in lines_of(i, {**{(c, ACCESS): 20 for c in APACHES}, **GATE_BASELINE})
    ]
    spans = [row for i in indices for row in server_spans_of(i, {"Tomcat01": 10, "Tomcat02": 10})]
    return logs, spans


@pytest.mark.parametrize(
    ("tomcat_lines", "decided"),
    [
        # Lines at 4 of 20 (0.2) under 0.5 times the spans' 1: the collection looks stopped.
        (2, []),
        # 10 of 20 (0.5): not under 0.5 times 1, the minute is judged.
        (5, [(12, "apache01"), (12, "apache02")]),
    ],
)
def test_log_count_decisions_hold_a_minute_whose_gate_lines_fall_under_its_spans(
    tomcat_lines, decided
):
    logs, spans = gated_minutes(range(12))
    logs += lines_of(
        12, {("Tomcat01", TOMCAT_ACCESS): tomcat_lines, ("Tomcat02", TOMCAT_ACCESS): tomcat_lines}
    )
    spans += server_spans_of(12, {"Tomcat01": 10, "Tomcat02": 10})

    assert count_decided(logs, GATED, spans) == decided


def test_log_count_decisions_gate_count_server_spans_only_and_judge_a_minute_without_any():
    logs, spans = gated_minutes(range(12))
    # Minute 12: no line nor span of the gate at all, both quotients 0: judged.
    silent = count_decided(logs, GATED, spans)
    # Spans of an inner call (a numbered parent) do not count: the gate's spans fall with its
    # lines, nothing looks stopped.
    inner = server_spans_of(12, {"Tomcat01": 10, "Tomcat02": 10}, parent="21030400016288654732")
    with_inner = count_decided(
        logs + lines_of(12, {k: 2 for k in GATE_BASELINE}), GATED, spans + inner
    )

    assert silent == [(12, "apache01"), (12, "apache02")]
    assert with_inner == [(12, "apache01"), (12, "apache02")]


def count_table() -> dict:
    return {
        "family": "network",
        "log_name": ACCESS,
        "components": list(APACHES),
        "ratio": 0.5,
        "min_reference": 10.0,
        "window_minutes": 30,
        "min_points": 10,
    }


def test_log_count_drop_of_table_reads_the_rule_and_its_optional_gate():
    gated = {
        **count_table(),
        "gate": {"log_name": TOMCAT_ACCESS, "components": ["Tomcat01", "Tomcat02"], "ratio": 0.5},
    }

    assert rule_features.LogCountDrop.of_table(count_table()) == COUNT_DROP
    assert rule_features.LogCountDrop.of_table(gated) == GATED


@pytest.mark.parametrize(
    ("change", "named"),
    [
        ({"ratio": 1.0}, "ratio 1.0"),
        ({"ratio": 0}, "ratio 0"),
        ({"min_reference": 0}, "min_reference 0"),
        ({"window_minutes": 0}, "window_minutes 0"),
        ({"min_points": 31}, "min_points 31"),
        ({"components": ["apache01", "apache01"]}, "components"),
        ({"components": []}, "components"),
        ({"family": ""}, "family"),
        ({"tiers": {}}, "log_count_drop.tiers"),
        ({"gate": {"log_name": "x", "components": ["Tomcat01"], "ratio": 1.5}}, "gate: ratio 1.5"),
        ({"gate": {"log_name": "x", "components": ["Tomcat01"], "ratio": 0.5, "z": 1}}, "gate.z"),
    ],
)
def test_log_count_drop_of_a_wrong_table_raises_naming_the_value(change, named):
    with pytest.raises(ValueError, match=named):
        rule_features.LogCountDrop.of_table({**count_table(), **change})


def test_detector_rules_of_rule_levels_v4_hold_its_log_count_drop_and_gate():
    found = rule_features.DetectorRules.of_section(v4_detector())

    assert found.log_count_drop == rule_features.LogCountDrop(
        "network",
        ACCESS,
        APACHES,
        0.3,
        100.0,
        30,
        10,
        rule_features.LogCountGate(
            TOMCAT_ACCESS, ("Tomcat01", "Tomcat02", "Tomcat03", "Tomcat04"), 0.5
        ),
    )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("edge_gap", {"family": "network"}),
        ("tier_share", {"family": "network"}),
        ("families", {"cpu": ["_JVM_CPULoad"]}),
        ("algorithm", "fixed_rate"),
    ],
)
def test_detector_rules_of_a_section_with_rules_without_a_python_form_raise_naming_it(key, value):
    detector = v4_detector()
    detector[key] = value

    with pytest.raises(ValueError, match=f"detector.{key}"):
        rule_features.DetectorRules.of_section(detector)


def test_detector_rules_of_a_gate_whose_server_spans_are_not_read_raise():
    detector = v4_detector()
    detector["log_count_drop"]["gate"]["components"] = ["Tomcat01", "Redis01"]

    with pytest.raises(ValueError, match="Redis01"):
        rule_features.DetectorRules.of_section(detector)


def test_log_count_decisions_gate_without_a_span_reference_has_no_quotient_and_judges():
    # The gate's spans start in minute 12: their reference holds only zeros, a median of 0,
    # so their quotient has no value and the gate holds nothing back.
    logs, _ = gated_minutes(range(12))
    logs += lines_of(12, {k: 2 for k in GATE_BASELINE})
    spans = server_spans_of(12, {"Tomcat01": 10, "Tomcat02": 10})

    assert count_decided(logs, GATED, spans) == [(12, "apache01"), (12, "apache02")]


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        # From the minute of an off-minute start, to the last minute ended by an off-minute end.
        (minute_at(1) + timedelta(seconds=30), minute_at(4) + timedelta(seconds=30), [1, 2, 3]),
        (minute_at(1), minute_at(2), [1]),  # one minute, ended exactly
        (minute_at(1), minute_at(2) - timedelta(milliseconds=1), []),
    ],
)
def test_judged_minutes_are_the_minutes_ended_from_the_minute_of_the_start(start, end, expected):
    found = rule_features.judged_minutes((start, end))

    assert found.name == "minute" and found.dtype == rule_features.TIME
    assert found.to_list() == [minute_at(i) for i in expected]


def gate_stream(lines: tuple[int, int], spans: tuple[int, int]) -> tuple[list[dict], list[dict]]:
    """Twelve minutes of Apache lines and of the gate's lines and server spans (per Tomcat,
    `lines[0]` and `spans[0]`), then minute 12: Apaches silent, the gate at `lines[1]` and
    `spans[1]`."""
    logs, served = [], []
    for i in range(13):
        n_lines, n_spans = (lines[0], spans[0]) if i < 12 else (lines[1], spans[1])
        apaches = {(c, ACCESS): 20 for c in APACHES} if i < 12 else {}
        logs += lines_of(i, {**apaches, **{k: n_lines for k in GATE_BASELINE}})
        served += server_spans_of(i, {"Tomcat01": n_spans})
    return logs, served


@pytest.mark.parametrize(
    ("lines", "spans"),
    [
        # Lines at 10 of 40 (0.25) under 0.5 times the spans' 20 of 20: held back. Lines and
        # spans have different medians: a product in place of the quotient would judge it.
        ((20, 5), (20, 20)),
        # A span median of 1 still gives a quotient: 2 of 20 lines under 0.5 times 1 of 1.
        ((10, 1), (1, 1)),
    ],
)
def test_log_count_decisions_gate_compares_each_count_to_its_own_median(lines, spans):
    logs, served = gate_stream(lines, spans)

    assert count_decided(logs, GATED, served) == []


def test_log_count_decisions_gate_counts_only_its_log_of_its_components():
    logs, served = gate_stream((10, 2), (10, 10))
    # Lines of another component, and another log of a gate component: not the gate's.
    logs += lines_of(12, {("Tomcat03", TOMCAT_ACCESS): 40, ("Tomcat01", "catalina.out"): 40})

    assert count_decided(logs, GATED, served) == []


def test_log_count_decisions_name_their_series_after_the_log():
    found = rule_features.log_count_decisions(
        build_frame("bronze_bank_log_service", apache_minutes(range(12))),
        build_frame("bronze_bank_trace_span", []),
        COUNT_DROP,
        (T0, minute_at(13)),
    )

    assert found.columns == ["rule", "family", "component", "series", "at"]
    assert set(found["series"]) == {"log_count:apache_access_log"}


def test_log_count_drop_of_a_table_missing_a_key_raises_naming_it():
    table = count_table()
    del table["ratio"]

    with pytest.raises(ValueError, match=r"missing \['ratio'\]"):
        rule_features.LogCountDrop.of_table(table)


def test_log_count_drop_takes_the_smallest_values_it_allows():
    small = {**count_table(), "min_reference": 0.5, "window_minutes": 1, "min_points": 1}

    found = rule_features.LogCountDrop.of_table(small)

    assert (found.min_reference, found.window_minutes, found.min_points) == (0.5, 1, 1)


@pytest.mark.parametrize(
    ("change", "named"),
    [
        ({"log_name": ""}, "log_name ''"),
        ({"components": ["apache01", 3]}, "components"),
        ({"min_reference": math.nan}, "min_reference nan"),
        ({"min_reference": "100"}, "min_reference '100'"),
        ({"window_minutes": 30.0}, "window_minutes 30.0"),
    ],
)
def test_log_count_drop_refuses_a_value_of_the_wrong_kind(change, named):
    with pytest.raises(ValueError, match=named):
        rule_features.LogCountDrop.of_table({**count_table(), **change})


def test_detector_rules_of_a_section_without_a_log_count_drop_hold_none():
    detector = v4_detector()
    del detector["log_count_drop"]

    assert rule_features.DetectorRules.of_section(detector).log_count_drop is None
