"""The cases of the episode evidence (`scoring.episode_cases`), on business KPI rows of
production shape (one row per service per minute with traffic, invented values) and real
Parquet under `tmp_path`."""

from datetime import UTC, date, timedelta

import polars as pl
import pytest
from replayer_bronze import at, write_bronze
from scoring_episodes import APP, D09, HEALTHY, app_frame, app_rows, minutes, write_night

from scoring.detection import Incident
from scoring.episode_cases import (
    ALLOWANCE,
    MINUTE,
    START_MARGIN,
    Context,
    Rows,
    build_cases,
    day_cases,
    exclusion_pieces,
    extend,
    group_overlapping,
    is_explained,
    kpi_evidence,
    level_ratio,
    minute_evidence,
    minute_grid,
    neighbours,
    off_level,
    owner_day,
    proposal_of,
    read_rows,
    reference_level,
    telemetry_span,
)
from scoring.user_episodes import LOOSE, STRICT, Episode, find_episodes
from storage.s3_client import MissingPartitionError, S3Client


def episode(rule: str, start, end) -> Episode:
    return Episode(rule, start, end, 5, 11, 11, 0.0, 60_000.0, 0, None)


def test_owner_day_gives_a_dataset_day_itself_and_a_day_just_before_one_to_it():
    assert owner_day(at(9, 10)) == D09
    # 03-09's rows begin at 23:59 on 03-08, a day outside the dataset.
    assert owner_day(at(8, 23, 59)) == D09
    assert owner_day(at(3, 23, 59)) == date(2021, 3, 4)
    assert owner_day(at(14, 12)) is None


def test_group_overlapping_puts_a_strict_episode_with_its_loose_one_and_keeps_touching_apart():
    loose = episode(LOOSE.name, at(4, 10, 10), at(4, 10, 27))
    strict = episode(STRICT.name, at(4, 10, 11), at(4, 10, 25))
    touching = episode(LOOSE.name, at(4, 10, 27), at(4, 10, 30))

    assert group_overlapping([strict, touching, loose]) == [(loose, strict), (touching,)]


def test_extend_crosses_a_hole_of_max_hole_minutes_and_stops_at_a_longer_one():
    off = [at(4, 10, m) for m in (5, 8, 15, 17, 20)]
    scan = (at(4, 9, 40), at(4, 10, 45))

    assert extend(off, (at(4, 10, 10), at(4, 10, 15)), 1, scan) == (at(4, 10, 8), at(4, 10, 18))
    assert extend(off, (at(4, 10, 10), at(4, 10, 15)), 2, scan) == (at(4, 10, 5), at(4, 10, 21))


def test_extend_never_goes_beyond_the_scan():
    off = [at(4, 10, m) for m in range(0, 30)]

    span = extend(off, (at(4, 10, 10), at(4, 10, 15)), 1, (at(4, 10, 7), at(4, 10, 20)))

    assert span == (at(4, 10, 7), at(4, 10, 20))


def test_minute_evidence_flags_each_test_of_an_off_minute_but_never_a_silence():
    reference = minutes(at(4, 9), 30)
    scan = [
        app_rows(at(4, 9, 31), failing=1, down={**HEALTHY, "sr": 90.0}),  # 10 points under
        app_rows(at(4, 9, 32), failing=1, down={**HEALTHY, "sr": 91.0}),  # 9 points under
        app_rows(at(4, 9, 33), {**HEALTHY, "mrt": 600.0}),  # (600 + 1) / (100 + 1) >= 5
        app_rows(at(4, 9, 34), {**HEALTHY, "mrt": 400.0}),
        app_rows(at(4, 9, 35), {**HEALTHY, "cnt": 7}),  # (77 + 1) / (440 + 1) <= 1/5
        app_rows(at(4, 9, 36), {**HEALTHY, "cnt": 10}),
        # 09:37: no row at all.
        app_rows(at(4, 9, 38), failing=1, down={**HEALTHY, "mrt": 10_000.0}),  # loose test
    ]
    app = app_frame(reference + [row for rows in scan for row in rows])
    level = reference_level(app, (at(4, 9), at(4, 9, 30)), [])

    evidence = minute_evidence(app, (at(4, 9, 30), at(4, 9, 40)), level)

    assert evidence["off"].to_list() == [
        False, True, False, True, False, True, False, False, True, False,
    ]  # fmt: skip
    assert evidence.filter(pl.col(MINUTE) == at(4, 9, 37).astimezone(UTC))[
        "services"
    ].to_list() == [0]


def test_reference_level_with_too_few_minutes_leaves_only_the_absolute_test():
    reference = minutes(at(4, 9, 21), 9)
    scan = app_rows(at(4, 9, 31), failing=1, down={**HEALTHY, "sr": 90.0})
    scan += app_rows(at(4, 9, 32), failing=1, down={**HEALTHY, "sr": 80.0})
    app = app_frame(reference + scan)

    level = reference_level(app, (at(4, 9), at(4, 9, 30)), [])
    evidence = minute_evidence(app, (at(4, 9, 31), at(4, 9, 33)), level)

    assert (level.mrt, level.cnt, level.minutes) == (None, None, 9)
    assert evidence["off"].to_list() == [False, True]


def test_reference_level_with_exactly_the_minimum_of_minutes_has_a_level():
    app = app_frame(minutes(at(4, 9, 20), 10))

    level = reference_level(app, (at(4, 9), at(4, 9, 30)), [])

    assert (level.mrt, level.cnt, level.minutes) == (100.0, 440.0, 10)


def test_level_ratio_counts_zero_and_off_level_includes_both_factors():
    frame = pl.DataFrame({"v": [0.0, 1.0, 4.0, 24.0, 9.0, None]})

    ratio = frame.select(level_ratio(pl.col("v"), 4.0).alias("r"))["r"]
    off = frame.select(off_level(level_ratio(pl.col("v"), 4.0)).alias("o"))["o"]

    assert ratio.to_list() == [0.2, 0.4, 1.0, 5.0, 2.0, None]
    assert off.to_list() == [True, False, False, True, False, None]
    without = frame.with_columns(level_ratio(pl.col("v"), None).alias("r"))["r"]
    assert (without.null_count(), without.dtype) == (6, pl.Float64)


def test_kpi_evidence_reads_the_scan_against_the_half_hour_before_it():
    # Healthy at 40 requests a service-minute; ten times that 10:05-10:09; six services down
    # 10:10-10:14. Only the reference level makes the busy minutes off.
    rows = minutes(at(4, 9), 65)
    for k in range(5):
        rows += app_rows(at(4, 10, 5 + k), values={**HEALTHY, "cnt": 400})
    rows += minutes(at(4, 10, 10), 50, dict.fromkeys(range(5), 6))
    app = app_frame(rows)
    episodes = find_episodes(app, STRICT)

    evidence = kpi_evidence(episodes, Context(app, ()))

    assert evidence.level.minutes == 30
    assert evidence.span == (at(4, 10, 5), at(4, 10, 15))


def test_rule_bounds_of_a_case_are_those_of_its_episodes_of_that_rule():
    strict = episode(STRICT.name, at(4, 10, 2), at(4, 10, 7))
    loose = [
        episode(LOOSE.name, at(4, 10), at(4, 10, 8)),
        episode(LOOSE.name, at(4, 10, 9), at(4, 10, 12)),
    ]
    app = app_frame(minutes(at(4, 9), 120))

    evidence = kpi_evidence([*loose, strict], Context(app, ()))

    assert evidence.rule_bounds(STRICT.name) == (at(4, 10, 2), at(4, 10, 7))
    assert evidence.rule_bounds(LOOSE.name) == (at(4, 10), at(4, 10, 12))
    assert evidence.rule_bounds("other") is None
    assert evidence.category == STRICT.name


def test_reference_level_leaves_out_the_quiet_minutes():
    reference = minutes(at(4, 9), 20) + minutes(at(4, 9, 20), 10, dict.fromkeys(range(10), 11))
    app = app_frame(reference)

    level = reference_level(app, (at(4, 9), at(4, 9, 30)), [(at(4, 9, 20), at(4, 9, 30))])

    assert (level.mrt, level.cnt, level.minutes) == (100.0, 440.0, 20)


def test_build_cases_merges_episodes_whose_wider_spans_touch_and_keeps_a_far_one_apart():
    # Six services down 10:20-10:24 and 10:28-10:32, one alone in between; again at 11:30.
    down = {**dict.fromkeys(range(20, 25), 6), **dict.fromkeys(range(25, 28), 1)}
    down |= dict.fromkeys(range(28, 33), 6) | dict.fromkeys(range(90, 95), 6)
    app = app_frame(minutes(at(4, 9, 0), 180, down))
    episodes = find_episodes(app, LOOSE)

    cases = build_cases(episodes, Context(app, ()))

    assert len(episodes) == 3
    assert [len(case.episodes) for case in cases] == [2, 1]
    assert cases[0].span == (at(4, 9, 20), at(4, 9, 33))
    assert cases[1].span == (at(4, 10, 30), at(4, 10, 35))


def test_build_cases_merges_two_cases_whose_spans_only_touch_at_their_scans():
    # Six services down 10:20-10:24 and 11:25-11:29, one service down every minute between:
    # the first span is capped at 10:55 by its scan, the second starts there, capped by its own.
    down = dict.fromkeys(range(80, 145), 1) | dict.fromkeys(range(80, 85), 6)
    down |= dict.fromkeys(range(145, 150), 6)
    app = app_frame(minutes(at(4, 9), 240, down))
    episodes = find_episodes(app, STRICT)

    cases = build_cases(episodes, Context(app, ()))

    assert [(e.start, e.end) for e in episodes] == [
        (at(4, 10, 20), at(4, 10, 25)),
        (at(4, 11, 25), at(4, 11, 30)),
    ]
    assert [len(case.episodes) for case in cases] == [2]
    assert cases[0].span == (at(4, 10, 20), at(4, 11, 30))


def test_is_explained_only_when_every_episode_lies_inside_the_labelled_windows():
    incident = Incident(at(4, 10), "Tomcat01", "network latency")  # window [09:59, 10:15]
    inside = episode(LOOSE.name, at(4, 10), at(4, 10, 5))
    across = episode(LOOSE.name, at(4, 10, 12), at(4, 10, 17))

    assert is_explained([inside], [incident])
    assert not is_explained([inside, across], [incident])


def test_exclusion_pieces_lets_every_labelled_window_win_where_they_overlap():
    proposal = (at(4, 10), at(4, 10, 40))
    middle = Incident(at(4, 10, 16), "Tomcat01", "network latency")  # [10:15, 10:31]
    start = Incident(at(4, 9, 50), "Mysql01", "high CPU usage")  # [09:49, 10:05]
    away = Incident(at(4, 11), "IG01", "high CPU usage")

    assert exclusion_pieces(proposal, [middle, away]) == [
        (at(4, 10), at(4, 10, 15)),
        (at(4, 10, 31), at(4, 10, 40)),
    ]
    assert exclusion_pieces(proposal, [start, middle]) == [
        (at(4, 10, 5), at(4, 10, 15)),
        (at(4, 10, 31), at(4, 10, 40)),
    ]
    assert exclusion_pieces(proposal, [away]) == [proposal]


def test_proposal_of_starts_a_margin_before_the_span_and_ends_the_allowance_after():
    span = (at(4, 10, 10), at(4, 10, 28))

    assert proposal_of(span) == (at(4, 10, 10) - START_MARGIN, at(4, 10, 28) + ALLOWANCE)
    assert (START_MARGIN, ALLOWANCE) == (timedelta(minutes=1), timedelta(minutes=15))


def test_neighbours_lists_the_incidents_within_30_minutes_with_the_exact_overlap():
    app = app_frame(minutes(at(4, 9), 120, dict.fromkeys(range(60, 66), 6)))
    evidence = build_cases(find_episodes(app, STRICT), Context(app, ()))[0]
    overlapping = Incident(at(4, 10, 4), "Tomcat01", "network latency")  # [10:03, 10:19]
    near = Incident(at(4, 9, 15), "Mysql01", "high CPU usage")  # ends 09:30, 30 min before
    far = Incident(at(4, 9, 14), "IG01", "high CPU usage")  # ends 09:29

    rows = neighbours(evidence, [far, near, overlapping])

    assert [row["incident"] for row in rows] == [near, overlapping]
    assert rows[0]["span_overlap"] is None
    assert rows[0]["gap_before_min"] == 30.0
    assert rows[1]["rule_overlap"] == (at(4, 10, 3), at(4, 10, 6))


def test_neighbours_stops_30_minutes_after_the_span_and_a_touching_window_does_not_overlap():
    app = app_frame(minutes(at(4, 9), 120, dict.fromkeys(range(60, 66), 6)))
    evidence = build_cases(find_episodes(app, STRICT), Context(app, ()))[0]  # 10:00-10:06
    touching = Incident(at(4, 9, 45), "Mysql01", "high CPU usage")  # [09:44, 10:00]
    last = Incident(at(4, 10, 36), "Tomcat01", "network latency")  # opens 10:35, 29 min after
    beyond = Incident(at(4, 10, 37), "IG01", "high CPU usage")  # opens 10:36, the reach's end

    rows = neighbours(evidence, [touching, last, beyond])

    assert evidence.span == (at(4, 10), at(4, 10, 6))
    assert [row["incident"] for row in rows] == [touching, last]
    assert rows[0]["span_overlap"] is None
    assert rows[1]["gap_after_min"] == 29.0


def test_telemetry_span_starts_where_the_series_leaves_its_level_before_the_kpis():
    app = app_frame(minutes(at(4, 9), 120, dict.fromkeys(range(70, 75), 6)))
    evidence = build_cases(find_episodes(app, STRICT), Context(app, ()))[0]
    grid = minute_grid((at(4, 9, 10), at(4, 10, 45)))
    # 10 a minute, 0 from 10:04: six minutes before the KPIs at 10:10.
    values = grid.with_columns(
        pl.when(pl.col(MINUTE) >= at(4, 10, 4).astimezone(UTC))
        .then(0.0)
        .otherwise(10.0)
        .alias("threads")
    )

    row = telemetry_span(values, "threads", evidence, [])

    assert (row["onset"], row["lead_min"], row["reference_off_share"]) == (at(4, 10, 4), 6.0, 0.0)
    assert (row["reference_median"], row["off_before"]) == (10.0, 6)


def test_telemetry_span_of_a_series_that_never_leaves_its_level_has_no_onset():
    app = app_frame(minutes(at(4, 9), 120, dict.fromkeys(range(70, 75), 6)))
    evidence = build_cases(find_episodes(app, STRICT), Context(app, ()))[0]
    values = minute_grid((at(4, 9, 10), at(4, 10, 45))).with_columns(threads=pl.lit(10.0))

    row = telemetry_span(values, "threads", evidence, [])

    assert (row["onset"], row["recovery"], row["lead_min"]) == (None, None, None)


def test_read_rows_reads_a_tuning_day_and_skips_a_day_outside_the_dataset(tmp_path):
    s3 = S3Client.for_directory(tmp_path)
    rows = app_rows(at(8, 23, 59)) + app_rows(at(9, 1))
    write_bronze(s3, "metric_app", D09, rows)

    frame = read_rows(s3, Rows(APP, pl.lit(True), ("tc",)), (at(8, 22), at(9, 1, 30)))

    assert frame.height == 22
    assert frame["event_time"].min() == at(8, 23, 59)


def test_read_rows_keeps_the_rows_available_from_the_start_and_before_the_end(tmp_path):
    s3 = S3Client.for_directory(tmp_path)
    rows = [row for k in range(4) for row in app_rows(at(9, 1) + k * timedelta(minutes=1))]
    write_bronze(s3, "metric_app", D09, rows)  # available 01:01 to 01:04

    frame = read_rows(s3, Rows(APP, pl.lit(True), ("tc",)), (at(9, 1, 2), at(9, 1, 4)))

    assert sorted(set(frame["event_time"].to_list())) == [at(9, 1, 1), at(9, 1, 2)]


def test_read_rows_with_a_dataset_day_missing_raises(tmp_path):
    s3 = S3Client.for_directory(tmp_path)
    write_bronze(s3, "metric_app", D09, app_rows(at(9, 23)))

    with pytest.raises(MissingPartitionError):
        read_rows(s3, Rows(APP, pl.lit(True), ("tc",)), (at(9, 22), at(10, 1)))


def test_day_cases_reports_on_its_day_an_episode_starting_the_evening_before(tmp_path):
    s3 = S3Client.for_directory(tmp_path)
    write_night(s3)

    cases, gaps = day_cases(s3, D09, [])

    assert [case.name for case in cases] == ["2021-03-08-2359"]
    case = cases[0]
    assert (case.day, case.kpi.category, case.explained) == (D09, STRICT.name, False)
    assert case.kpi.span == (at(8, 23, 59), at(9, 0, 5))
    assert case.proposal == (at(8, 23, 58), at(9, 0, 20))
    assert case.pieces == [case.proposal]
    assert gaps == []
    assert {row["onset"] for row in case.telemetry_spans} == {None}
