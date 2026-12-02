"""The deviation test of the train-day profile (`scoring.visibility`), on hand-made series:
the robust z, the sparse, constant and empty cases, the excluded intervals, and the placement
of the control windows."""

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest
from replayer_bronze import at

from scoring.visibility import (
    CONTROL_MARGIN,
    MAD_TO_SIGMA,
    MEAN_AD_TO_SIGMA,
    MIN_REFERENCE_POINTS,
    REASON_KPI_PATTERNS,
    REFERENCE_SPAN,
    SeriesStatus,
    component_kind,
    control_t0s,
    first_over_column,
    is_reason_series,
    reason_patterns,
    series_deviations,
    window_of,
)

MINUTE = timedelta(minutes=1)
T0 = at(4, 12)  # window 11:59 to 12:15, reference 08:59 to 11:59 (excluded)
CPU = "OSLinux-CPU_CPU_CPUCpuUtil"


def points(series: str, rows: list[tuple[datetime, float]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "series": [series] * len(rows),
            "time": [t for t, _ in rows],
            "value": [v for _, v in rows],
        },
        schema={"series": pl.String, "time": pl.Datetime("ms", "UTC"), "value": pl.Float64},
    )


def reference(values: list[float], step: timedelta = 2 * MINUTE) -> list[tuple[datetime, float]]:
    """`values` ending one step before the window starts, `step` apart."""
    start = window_of(T0)[0]
    return [(start - (len(values) - k) * step, v) for k, v in enumerate(values)]


def one(frame: pl.DataFrame) -> dict:
    assert frame.height == 1
    return frame.row(0, named=True)


def test_series_deviations_with_a_spike_in_the_window_scores_its_robust_z_and_first_time():
    # median 11, MAD 1: a point at 41 has z = 30 / 1.4826 = 20.2, over every threshold.
    rows = reference([10.0, 11.0, 12.0] * 10) + [(T0 + 2 * MINUTE, 11.5), (T0 + 4 * MINUTE, 41.0)]

    row = one(series_deviations(points(CPU, rows), T0, []))

    assert row["status"] == SeriesStatus.SCORED
    assert row["level_change"] is False  # reported for a constant reference only
    assert (row["n_reference"], row["n_window"]) == (30, 2)
    assert row["max_z"] == pytest.approx(30 / MAD_TO_SIGMA)
    assert row[first_over_column(5.0)] == T0 + 4 * MINUTE
    assert row[first_over_column(20.0)] == T0 + 4 * MINUTE


def test_series_deviations_with_a_point_under_the_threshold_has_no_first_time():
    # z = 9 / 1.4826 = 6.1: over 5, under 10.
    rows = reference([10.0, 11.0, 12.0] * 10) + [(T0, 20.0)]

    row = one(series_deviations(points(CPU, rows), T0, []))

    assert row[first_over_column(5.0)] == T0
    assert row[first_over_column(10.0)] is None


def test_series_deviations_with_a_mad_of_zero_scales_by_the_mean_absolute_deviation():
    # 27 zeros and 3 ones: median 0, MAD 0, mean absolute deviation 0.1.
    rows = reference([0.0] * 27 + [1.0] * 3) + [(T0, 2.0)]

    row = one(series_deviations(points(CPU, rows), T0, []))

    assert row["status"] == SeriesStatus.SCORED
    assert row["max_z"] == pytest.approx(2.0 / (0.1 * MEAN_AD_TO_SIGMA))


def test_series_deviations_with_a_constant_reference_is_not_scored_and_reports_a_change():
    changed = points(CPU, reference([5.0] * 30) + [(T0, 6.0)])
    same = points(CPU, reference([5.0] * 30) + [(T0, 5.0)])

    row = one(series_deviations(changed, T0, []))

    assert row["status"] == SeriesStatus.CONSTANT
    assert row["max_z"] is None
    assert row[first_over_column(5.0)] is None
    assert row["level_change"] is True
    assert one(series_deviations(same, T0, []))["level_change"] is False


def test_series_deviations_with_fewer_reference_points_than_the_minimum_is_sparse():
    too_few = points(CPU, reference([1.0, 2.0] * 5)[1:] + [(T0, 50.0)])
    enough = points(CPU, reference([1.0, 2.0] * 5) + [(T0, 50.0)])

    assert MIN_REFERENCE_POINTS == 10  # the counts below are built on it
    assert one(series_deviations(too_few, T0, []))["status"] == SeriesStatus.SPARSE
    assert one(series_deviations(enough, T0, []))["status"] == SeriesStatus.SCORED


def test_series_deviations_with_a_single_point_a_day_is_sparse():
    row = one(series_deviations(points(CPU, [(T0, 3.0)]), T0, []))

    assert (row["status"], row["n_reference"]) == (SeriesStatus.SPARSE, 0)
    assert row["level_change"] is False


def test_series_deviations_with_no_point_in_the_window_is_not_scored():
    row = one(series_deviations(points(CPU, reference([10.0, 11.0, 12.0] * 10)), T0, []))

    assert (row["status"], row["n_window"]) == (SeriesStatus.NO_POINT, 0)


def test_series_deviations_counts_the_window_bounds_and_nothing_past_them():
    start, end = window_of(T0)
    base = reference([10.0, 11.0, 12.0] * 10, step=MINUTE)[:-1]  # leaves the start free
    rows = [*base, (start, 100.0), (end, 100.0), (end + timedelta(seconds=1), 100.0)]

    row = one(series_deviations(points(CPU, rows), T0, []))

    assert row["n_window"] == 2
    assert row["n_reference"] == 29  # the point at the window's start is not in the reference
    assert row[first_over_column(5.0)] == start


def test_series_deviations_reference_reads_neither_before_its_span_nor_excluded_intervals():
    start = window_of(T0)[0]
    rows = reference([10.0, 11.0, 12.0] * 10)  # 30 points, from start - 60 min
    older = [(start - REFERENCE_SPAN - MINUTE, 500.0)]
    excluded = (start - 20 * MINUTE, start - 10 * MINUTE)  # holds 6 of the 30, both ends in

    row = one(series_deviations(points(CPU, [*older, *rows, (T0, 11.0)]), T0, [excluded]))

    assert row["n_reference"] == 24


def test_series_deviations_reference_takes_its_first_instant_unless_it_is_excluded():
    start = window_of(T0)[0]
    first = start - REFERENCE_SPAN
    rows = [(first, 11.0), *reference([10.0, 11.0, 12.0] * 10), (T0, 11.0)]
    ending_there = (first - 10 * MINUTE, first)

    assert one(series_deviations(points(CPU, rows), T0, []))["n_reference"] == 31
    assert one(series_deviations(points(CPU, rows), T0, [ending_there]))["n_reference"] == 30


def test_series_deviations_returns_one_row_per_series_sorted():
    frame = pl.concat([points("b", reference([1.0, 2.0] * 6)), points("a", [(T0, 1.0)])])

    assert series_deviations(frame, T0, [])["series"].to_list() == ["a", "b"]


DAY = (datetime(2021, 3, 4, 16, tzinfo=UTC), datetime(2021, 3, 5, 16, tzinfo=UTC))


def test_control_t0s_keep_their_windows_inside_the_day_and_away_from_every_interval():
    avoid = [window_of(at(5, 6)), window_of(at(5, 14))]
    rng = np.random.default_rng(0)

    drawn = control_t0s(DAY, avoid, 200, rng)

    assert len(drawn) == 200
    assert len(set(drawn)) == 200  # without replacement
    assert drawn == sorted(drawn)
    for t0 in drawn:
        start, end = window_of(t0)
        assert DAY[0] <= start and end < DAY[1]
        assert all(end + CONTROL_MARGIN <= lo or start - CONTROL_MARGIN >= hi for lo, hi in avoid)


def test_control_t0s_at_exactly_the_margin_is_allowed_and_one_minute_closer_is_not():
    lo, hi = window_of(at(5, 12))
    # The last allowed window before ends CONTROL_MARGIN before lo; the first after starts
    # CONTROL_MARGIN after hi.
    last_before = lo - CONTROL_MARGIN - (window_of(T0)[1] - T0)
    first_after = hi + CONTROL_MARGIN + (T0 - window_of(T0)[0])
    every = control_t0s(DAY, [(lo, hi)], 10_000, np.random.default_rng(0))

    assert last_before in every and last_before + MINUTE not in every
    assert first_after in every and first_after - MINUTE not in every


def test_control_t0s_with_fewer_candidates_than_asked_returns_them_all():
    # Away from 10:30 and 12:16 by the margin: the windows 11:00-11:16 to 11:30-11:46, the
    # pseudo t0s 11:01 to 11:31.
    avoid = [(DAY[0], at(5, 10, 30)), (at(5, 12, 16), DAY[1])]

    drawn = control_t0s(DAY, avoid, 100, np.random.default_rng(0))

    assert drawn == [at(5, 11, m) for m in range(1, 32)]


def test_control_t0s_first_candidate_is_one_minute_into_the_day():
    # Away from 00:50 by the margin: the pseudo t0s 00:01 to 00:05, none before midnight.
    drawn = control_t0s(DAY, [(at(5, 0, 50), DAY[1])], 100, np.random.default_rng(0))

    assert drawn == [at(5, 0, m) for m in range(1, 6)]


def test_control_t0s_with_the_same_seed_draw_the_same_windows():
    first = control_t0s(DAY, [], 20, np.random.default_rng([42, 3]))
    again = control_t0s(DAY, [], 20, np.random.default_rng([42, 3]))
    other = control_t0s(DAY, [], 20, np.random.default_rng([42, 4]))

    assert first == again
    assert first != other


def test_reason_patterns_with_a_reason_off_the_list_raises_naming_it():
    with pytest.raises(ValueError, match="'disk full'"):
        reason_patterns("disk full")


def test_is_reason_series_keeps_the_series_of_the_reason_only():
    frame = pl.DataFrame(
        {
            "series": [
                CPU,
                "OSLinux-OSLinux_MEMORY_MEMORY_MEMUsedMemPerc",
                "redis-Redis_6379_Redis  (used_cpu_sys)",
                "JVM-Operating System_7778_JVM_JVM_CPULoad",
            ]
        }
    )

    cpu = frame.filter(is_reason_series("high CPU usage"))["series"].to_list()
    jvm = frame.filter(is_reason_series("high JVM CPU load"))["series"].to_list()

    assert cpu == [CPU, "redis-Redis_6379_Redis  (used_cpu_sys)"]
    assert jvm == [CPU, "redis-Redis_6379_Redis  (used_cpu_sys)", frame["series"][3]]


def test_reason_kpi_patterns_cover_the_eight_reasons_of_the_labels():
    assert len(REASON_KPI_PATTERNS) == 8
    assert all(REASON_KPI_PATTERNS.values())


def test_component_kind_drops_the_trailing_number_only():
    assert [component_kind(c) for c in ("Tomcat01", "apache02", "dockerA1", "MG02")] == [
        "Tomcat",
        "apache",
        "dockerA",
        "MG",
    ]
