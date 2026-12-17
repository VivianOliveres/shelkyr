"""The readings and decisions of the rule table (`ml.rule_features`), on frames of the bronze
schema with invented values: what the fit of the levels reads and what the parity fixture
pins for the Rust service. The fixture itself is held by `test_rule_levels_fixture.py`."""

import math
import tomllib
from datetime import datetime, timedelta

import polars as pl
import pytest
from replayer_bronze import REPO, at, container, span

from ml import rule_features
from ml.rule_features import (
    INBOUND_GAP,
    MIN_CALLS,
    MIN_TIER_SPANS,
    PAIRING_MINUTES,
    READINGS_SCHEMA,
    RISE_WITHIN_MINUTES,
    TIER_SHARE,
    TIERS,
    component_type,
    decisions,
    inbound_calls,
    kpi_filter,
    kpi_readings,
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
    return pl.DataFrame(rows, schema=["component", "series", "level"], orient="row")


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

    found = decisions(readings(rows), levels([("Tomcat01", CPU, 10.0)]), {})

    assert minutes(found) == [90, 91]
    assert found.select("rule", "family").unique().rows() == [("cpu_high", "cpu")]


def test_decisions_of_a_below_rule_need_three_readings_at_or_below_the_level():
    values = [0.2, 0.1, 0.1, 0.1, 0.3, 0.05]
    rows = [("tier_share_low", "MG01", TIER_SHARE, m, v) for m, v in enumerate(values)]

    found = decisions(readings(rows), levels([("MG01", TIER_SHARE, 0.1)]), {})

    assert minutes(found) == [3]
    assert found["family"].to_list() == ["network"]


def test_decisions_of_a_rise_rule_need_one_rise_at_or_above_the_level():
    values = [10.0, 12.0, 11.0, 15.0]  # rises: none, 2, 1, 5
    rows = [("memory_rise", "Redis01", NOCACHE, m, v) for m, v in enumerate(values)]

    found = decisions(readings(rows), levels([("Redis01", NOCACHE, 2.0)]), {})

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

    assert decisions(readings(rows), levels_both, {}).is_empty()


def test_decisions_of_a_series_without_a_level_are_none_and_levels_are_per_series():
    rows = [("cpu_high", c, CPU, m, 50.0) for c in ("Tomcat01", "Tomcat02") for m in range(3)]

    found = decisions(readings(rows), levels([("Tomcat02", CPU, 10.0)]), {})

    assert found.select("component").unique().rows() == [("Tomcat02",)]


def test_decisions_of_a_floored_rule_compare_with_the_larger_of_its_level_and_floor():
    # Redis01: level 0.5 under the floor 2; rises none, 1 (above the level, under the floor),
    # 2 (the floor), 1.5. Tomcat01: level 3 above the floor; rises none, 2.5, 3.
    rows = [
        ("memory_rise", "Redis01", NOCACHE, m, v) for m, v in enumerate([10.0, 11.0, 12.0, 11.5])
    ] + [("memory_rise", "Tomcat01", NOCACHE, m, v) for m, v in enumerate([40.0, 42.5, 43.0])]
    floored = levels([("Redis01", NOCACHE, 0.5), ("Tomcat01", NOCACHE, 3.0)])

    found = decisions(readings(rows), floored, {"memory_rise": 2.0})

    assert found.select("component", "at").rows() == [
        ("Redis01", minute(2)),
        ("Tomcat01", minute(2)),
    ]


def test_decisions_of_a_floored_value_rule_hold_the_larger_of_level_and_floor():
    values = [50.0, 50.0, 60.0, 60.0, 60.0]
    rows = [("cpu_high", "Tomcat01", CPU, m, v) for m, v in enumerate(values)]

    found = decisions(readings(rows), levels([("Tomcat01", CPU, 10.0)]), {"cpu_high": 60.0})

    assert minutes(found) == [4]


def test_decisions_floor_only_the_rule_it_names():
    rows = [("memory_rise", "Redis01", NOCACHE, m, v) for m, v in enumerate([10.0, 11.0])]

    found = decisions(readings(rows), levels([("Redis01", NOCACHE, 0.5)]), {"nonheap_rise": 5.0})

    assert minutes(found) == [1]


def test_decisions_with_a_floor_of_an_unknown_rule_raise_naming_it():
    rows = [("memory_rise", "Redis01", NOCACHE, 0, 10.0)]

    with pytest.raises(ValueError, match="'memory_rize'") as refused:
        decisions(readings(rows), levels([("Redis01", NOCACHE, 0.5)]), {"memory_rize": 2.0})

    # The rules that may have a floor are named: those firing above, not tier_share_low.
    assert "'memory_rise'" in str(refused.value)
    assert "'tier_share_low'" not in str(refused.value)


def test_decisions_with_a_floor_on_a_below_rule_raise_naming_it():
    rows = [("tier_share_low", "MG01", TIER_SHARE, 0, 0.1)]

    with pytest.raises(ValueError, match="'tier_share_low'"):
        decisions(readings(rows), levels([("MG01", TIER_SHARE, 0.1)]), {"tier_share_low": 0.2})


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
