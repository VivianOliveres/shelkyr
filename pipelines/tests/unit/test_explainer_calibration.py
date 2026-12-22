"""The control-window method of the explainer (`explainer.calibration`): the window score of a
family, its p and excess against controls, the counters, and the rows of its normal state.
Numbers computed by hand."""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from replayer_bronze import at

from explainer import calibration
from explainer.calibration import (
    CONTROLS_PAYLOAD,
    COUNTER_PAYLOAD,
    MIN_REFERENCE_POINTS,
    REFERENCE_SPAN,
    SERIES_SCORES_SCHEMA,
    TRIGGER_LEAD,
    Z_CAP,
    Calibration,
    CalibrationMismatchError,
    calibration_of,
    calibration_rows,
    counter_series,
    hand_values,
    scoring_values,
    series_scores,
    wait_seconds,
    window_scores,
)
from explainer.families import COUNTERS_SCHEMA, POINTS_SCHEMA

T = at(4, 12)
SEVEN = [11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0]
R = T + timedelta(seconds=300)


def points(rows: list[tuple[str, str, str, str, float, float]]) -> pl.DataFrame:
    """(component, family, series, direction, seconds after T, value), sorted by time."""
    return pl.DataFrame(
        [(c, f, s, d, T + timedelta(seconds=sec), v) for c, f, s, d, sec, v in rows],
        schema=POINTS_SCHEMA,
        orient="row",
    ).sort("at")


def reference(
    values: list[float],
    direction: str = "both",
    key: tuple[str, str, str] = ("Tomcat01", "cpu", "a"),
) -> list[tuple]:
    """`values` one a minute from 60 minutes before T, of the series `key` (component,
    family, series)."""
    component, family, series = key
    return [(component, family, series, direction, -3600 + 60 * i, v) for i, v in enumerate(values)]


def score_of(frame: pl.DataFrame, component: str = "Tomcat01", family: str = "cpu") -> float:
    return frame.filter((pl.col("component") == component) & (pl.col("family") == family))[
        "score"
    ].item()


def test_window_score_is_the_largest_robust_z_against_the_median_and_mad_of_the_hour_before():
    # Reference 11 to 17: median 14, MAD 2 (mean deviation 12/7), scale 1.4826 * 2.
    rows = reference(SEVEN) + [
        ("Tomcat01", "cpu", "a", "both", 30, 20.0),
        ("Tomcat01", "cpu", "a", "both", 120, 26.0),
    ]

    found = window_scores(points(rows), T, R)

    assert score_of(found) == pytest.approx(12 / (1.4826 * 2))


def test_window_score_falls_back_to_the_mean_deviation_then_the_floor_of_the_median():
    # MAD 0 (four 10s and one 15): mean deviation 1, scale 1.2533. All 100: floor 1.
    mean_ad = reference([10, 10, 10, 10, 15]) + [("Tomcat01", "cpu", "a", "both", 30, 12.0)]
    floor = reference([100] * 5, key=("Tomcat01", "memory", "a")) + [
        ("Tomcat01", "memory", "a", "both", 30, 103.0)
    ]

    found = window_scores(points(mean_ad + floor), T, R)

    assert score_of(found) == pytest.approx(2 / 1.2533)
    assert score_of(found, family="memory") == pytest.approx(3.0)


def test_window_score_reads_each_side_and_caps_the_z():
    up = reference(SEVEN, "up", ("Tomcat01", "cpu", "u")) + [
        ("Tomcat01", "cpu", "u", "up", 30, 8.0)
    ]
    down = reference(SEVEN, "down", ("Tomcat01", "memory", "d")) + [
        ("Tomcat01", "memory", "d", "down", 30, 8.0)
    ]
    capped = reference([0] * 5, key=("Tomcat01", "heap", "c")) + [
        ("Tomcat01", "heap", "c", "both", 30, 1.0)
    ]

    found = window_scores(points(up + down + capped), T, R)

    assert score_of(found) == pytest.approx(-6 / (1.4826 * 2))
    assert score_of(found, family="memory") == pytest.approx(6 / (1.4826 * 2))
    assert score_of(found, family="heap") == Z_CAP


def test_window_score_of_a_family_is_the_largest_of_its_series():
    rows = (
        reference(SEVEN)
        + [("Tomcat01", "cpu", "a", "both", 30, 20.0)]
        + reference(SEVEN, key=("Tomcat01", "cpu", "b"))
        + [("Tomcat01", "cpu", "b", "both", 30, 30.0)]
    )

    assert score_of(window_scores(points(rows), T, R)) == pytest.approx(16 / (1.4826 * 2))


def test_window_score_bounds_the_reference_and_the_window_and_needs_min_reference_points():
    lead = -TRIGGER_LEAD.total_seconds()
    start = -REFERENCE_SPAN.total_seconds()
    rows = [
        ("Tomcat01", "cpu", "a", "both", start - 0.001, 1000.0),  # before the reference
        ("Tomcat01", "cpu", "a", "both", start, 10.0),  # first reference point
        *[("Tomcat01", "cpu", "a", "both", start + 60 * i, 14.0) for i in (1, 2, 3)],
        ("Tomcat01", "cpu", "a", "both", lead, 18.0),  # last reference point
        ("Tomcat01", "cpu", "a", "both", lead + 0.001, 15.0),  # first window point
        ("Tomcat01", "cpu", "a", "both", 300, 15.0),  # at the read limit
        ("Tomcat01", "cpu", "a", "both", 300.001, 1000.0),  # after it
    ]
    few = [
        ("Tomcat02", "cpu", "a", "both", start + 60 * i, 14.0)
        for i in range(MIN_REFERENCE_POINTS - 1)
    ] + [("Tomcat02", "cpu", "a", "both", 30, 99.0)]

    found = window_scores(points(rows + few), T, R)

    # Reference 10, 14, 14, 14, 18: median 14, MAD 0, mean deviation 1.6.
    assert score_of(found) == pytest.approx(1 / (1.2533 * 1.6))
    assert found["component"].to_list() == ["Tomcat01"]


def test_window_score_without_a_window_point_gives_no_score():
    found = window_scores(points(reference([10, 12, 14, 16, 18])), T, R)

    assert found.is_empty()
    assert found.schema == calibration.SCORES_SCHEMA


def a_calibration(controls: dict[tuple[str, str, int], list[float]]) -> Calibration:
    return Calibration(
        "v",
        (date(2021, 3, 4),),
        {k: np.sort(np.array(v)) for k, v in controls.items()},
        pl.DataFrame(schema={"component": pl.String, "series": pl.String}),
    )


def scores(rows: list[tuple[str, str, float]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=calibration.SCORES_SCHEMA, orient="row")


def test_judge_gives_p_as_one_plus_the_controls_at_or_above_over_one_plus_the_controls():
    controls = list(map(float, range(1, 100)))  # 1 to 99
    cal = a_calibration({("Tomcat01", "cpu", 300): controls})

    found = cal.judge(scores([("Tomcat01", "cpu", 99.0), ("Tomcat01", "cpu", 100.0)]), 300)

    assert found["p"].to_list() == [2 / 100, 1 / 100]
    # The 0.99 quantile of 1..99 by linear interpolation: 98.02.
    assert found["excess"].to_list() == pytest.approx([99 / 98.02, 100 / 98.02])


def test_judge_drops_a_family_without_controls_and_floors_the_quantile():
    cal = a_calibration({("Tomcat01", "cpu", 300): [0.0, 0.0], ("MG01", "cpu", 180): [1.0]})

    found = cal.judge(
        scores([("Tomcat01", "cpu", 2.0), ("MG01", "cpu", 5.0), ("Tomcat01", "heap", 9.0)]), 300
    )

    assert found.select("component", "family", "p").rows() == [("Tomcat01", "cpu", 1 / 3)]
    assert found["excess"].item() == pytest.approx(2.0 / 1e-9)


def test_judge_at_a_wait_not_fitted_raises_naming_the_fitted_waits():
    cal = a_calibration({("Tomcat01", "cpu", 300): [1.0], ("Tomcat01", "cpu", 180): [1.0]})

    with pytest.raises(ValueError, match=r"Wait 600 s: expected one of \[180, 300\] s"):
        cal.judge(scores([]), 600)


def test_counter_series_need_enough_steps_few_negative_and_enough_positive():
    steps = pl.DataFrame(
        [
            ("a", "at-bounds", 100, 1, 30),
            ("a", "too-few", 19, 0, 19),
            ("a", "exactly-min-steps", 20, 0, 6),
            ("a", "negative", 100, 2, 90),
            ("a", "flat", 100, 0, 29),
        ],
        schema={
            "component": pl.String,
            "series": pl.String,
            "steps": pl.Int64,
            "negative": pl.Int64,
            "positive": pl.Int64,
        },
        orient="row",
    )

    assert counter_series(steps).rows() == [
        ("a", "at-bounds", 100, 1, 30),
        ("a", "exactly-min-steps", 20, 0, 6),
    ]


def test_calibration_rows_give_sorted_controls_per_family_and_wait_and_the_counters():
    controls = pl.DataFrame(
        {
            "component": ["MG01"] * 3 + ["Tomcat01"],
            "family": ["cpu"] * 4,
            "wait_s": [300, 300, 180, 300],
            "score": [5.0, 1.0, 2.0, 3.0],
        }
    )
    counters = pl.DataFrame(
        {
            "component": ["Mysql01"],
            "series": ["Com_select"],
            "steps": [99],
            "negative": [0],
            "positive": [80],
        }
    )

    rows = calibration_rows("v1", controls, counters)

    assert [row[1:4] for row in rows] == [
        ("MG01", "cpu@180s", CONTROLS_PAYLOAD),
        ("MG01", "cpu@300s", CONTROLS_PAYLOAD),
        ("Mysql01", "Com_select", COUNTER_PAYLOAD),
        ("Tomcat01", "cpu@300s", CONTROLS_PAYLOAD),
    ]
    assert rows[1][4] == {
        "family": "cpu",
        "wait_s": 300,
        "scores": [1.0, 5.0],
        "scoring": scoring_values(),
    }
    assert rows[2][4] == {"steps": 99, "negative_steps": 0, "positive_steps": 80}
    loaded = calibration_of("v1", [date(2021, 3, 4)], [row[1:] for row in rows])
    assert loaded.waits == (180, 300)
    assert loaded.controls[("MG01", "cpu", 300)].tolist() == [1.0, 5.0]
    assert loaded.counters.rows() == [("Mysql01", "Com_select")]


def test_calibration_of_controls_scored_with_other_hand_values_or_another_payload_raise():
    other = {**scoring_values(), "z_cap": 10.0}
    payload = {"family": "cpu", "wait_s": 300, "scores": [1.0], "scoring": other}

    with pytest.raises(CalibrationMismatchError, match="refit the calibration"):
        calibration_of("v1", [], [("MG01", "cpu@300s", CONTROLS_PAYLOAD, payload)])
    with pytest.raises(CalibrationMismatchError, match="'rule_level.v1'"):
        calibration_of("v1", [], [("MG01", "x", "rule_level.v1", {})])


def test_hand_values_hold_every_named_parameter_once():
    values = hand_values()

    assert set(scoring_values()) <= set(values)
    assert values["p_abnormal"] == 0.01
    assert values["control_spacing_s"] == 300.0
    assert values["control_margin_s"] == 1800.0
    assert len(values) == 14


@pytest.mark.parametrize(("seconds", "expected"), [(180, 180), (0, 0)])
def test_wait_seconds_is_the_whole_seconds_between_trigger_and_limit(seconds, expected):
    assert wait_seconds(T, T + timedelta(seconds=seconds)) == expected


@pytest.mark.parametrize("wait", [timedelta(seconds=-1), timedelta(milliseconds=1500)])
def test_wait_seconds_of_a_negative_or_fractional_wait_raise(wait):
    with pytest.raises(ValueError, match="whole number of seconds"):
        wait_seconds(T, T + wait)


def test_window_score_of_a_flat_zero_reference_divides_by_the_epsilon_not_by_zero():
    flat = reference([0] * 5, key=("Tomcat01", "heap", "z"))

    found = window_scores(points(flat + [("Tomcat01", "heap", "z", "both", 30, 0.0)]), T, R)

    assert score_of(found, family="heap") == 0.0


def test_calibration_of_a_version_without_counters_holds_an_empty_counter_frame():
    payload = {"family": "cpu", "wait_s": 300, "scores": [1.0], "scoring": scoring_values()}

    loaded = calibration_of("v1", [], [("MG01", "cpu@300s", CONTROLS_PAYLOAD, payload)])

    assert loaded.counters.is_empty()
    assert loaded.counters.schema == pl.Schema(COUNTERS_SCHEMA)


def test_window_score_keeps_every_point_exactly_at_either_bound_of_the_read():
    # Three reference points at exactly T - 60 min and three window points at exactly the
    # read limit: all are read. Without the three first ones the reference is under
    # MIN_REFERENCE_POINTS; without the last window point the largest value is not read.
    start = -REFERENCE_SPAN.total_seconds()
    assert MIN_REFERENCE_POINTS == 5
    rows = [
        *[("Tomcat01", "cpu", "a", "both", start, 10.0) for _ in range(3)],
        ("Tomcat01", "cpu", "a", "both", start + 60, 10.0),
        ("Tomcat01", "cpu", "a", "both", start + 120, 10.0),
        *[("Tomcat01", "cpu", "a", "both", 300, v) for v in (10.0, 10.05, 10.2)],
    ]

    found = window_scores(points(rows), T, R)

    # Median 10, MAD and mean deviation 0: the floor 0.01 * 10 = 0.1; the last point 2 of it.
    assert score_of(found) == pytest.approx(2.0)


# The score of each series, for the evidence pack of the LLM explainer.


def test_series_scores_give_each_series_and_the_family_score_is_the_largest():
    rows = (
        reference(SEVEN)
        + [("Tomcat01", "cpu", "a", "both", 30, 20.0)]
        + reference([100 + value for value in SEVEN], key=("Tomcat01", "cpu", "b"))
        + [("Tomcat01", "cpu", "b", "both", 30, 126.0)]  # against its own hour, not a's
    )

    found = series_scores(points(rows), T, R)

    of = {series: score for _, _, series, score in found.iter_rows()}
    assert of == {
        "a": pytest.approx(6 / (1.4826 * 2)),
        "b": pytest.approx(12 / (1.4826 * 2)),
    }
    assert score_of(window_scores(points(rows), T, R)) == of["b"]


def test_judge_gives_each_series_its_p_against_the_controls_of_its_family():
    scores = pl.DataFrame(
        [("Tomcat01", "cpu", "a", 2.5), ("Tomcat01", "cpu", "b", 9.0), ("IG01", "cpu", "a", 9.0)],
        schema=SERIES_SCORES_SCHEMA,
        orient="row",
    )
    controls = {("Tomcat01", "cpu", 300): np.array([1.0, 2.0, 3.0])}
    calibrated = Calibration("v", (T.date(),), controls, pl.DataFrame(schema=COUNTERS_SCHEMA))

    found = calibrated.judge(scores, 300)

    # One control of three at or over 2.5; IG01 has none and is dropped.
    assert found.select("component", "series", "p").rows() == [
        ("Tomcat01", "a", pytest.approx(2 / 4)),
        ("Tomcat01", "b", pytest.approx(1 / 4)),
    ]
