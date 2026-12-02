"""The train-day profile (`scoring.train_profile` and its report): the refusal of any day
that is not a train day, the reading of bronze from real Parquet under `tmp_path`, the
columns of a window, and the counts of the report."""

from datetime import date, timedelta

import polars as pl
import pytest
from replayer_bronze import app, at, container

from scoring.day_roles import DAY_ROLES, DayRole
from scoring.detection import Incident
from scoring.train_profile import (
    APP,
    CONTAINER,
    TRAIN_DAYS,
    Context,
    ProfileWindow,
    TrainDaysOnlyError,
    app_points,
    container_points,
    day_windows,
    examined,
    main,
    read_span,
    require_train_days,
    span_days,
    top_series,
    view_fields,
    window_row,
)
from scoring.train_profile_report import (
    EpisodeRecord,
    Profile,
    counts,
    delay_rows,
    episode_frame,
    headline_rows,
    incident_differences,
    rate_text,
    totals_rows,
)
from scoring.user_episodes import Episode
from scoring.visibility import CONTROLS_PER_INCIDENT, SeriesStatus, first_over_column
from storage.datasets import build_frame, get_spec
from storage.paths import partition_bounds
from storage.s3_client import MissingPartitionError, S3Client

D04, D05, D09 = date(2021, 3, 4), date(2021, 3, 5), date(2021, 3, 9)
MINUTE = timedelta(minutes=1)


def test_train_days_are_the_train_days_of_the_day_roles():
    assert TRAIN_DAYS == tuple(sorted(d for d, r in DAY_ROLES.items() if r is DayRole.TRAIN))
    assert TRAIN_DAYS[0] == D04


def test_require_train_days_with_a_tuning_eval_or_unknown_day_raises_naming_each():
    with pytest.raises(TrainDaysOnlyError) as refused:
        require_train_days([D04, D09, date(2021, 3, 23), date(2021, 3, 8)])

    message = str(refused.value)
    assert "2021-03-09 (tuning)" in message
    assert "2021-03-23 (eval)" in message
    assert "2021-03-08 (no role)" in message
    assert "2021-03-04 (" not in message


def test_require_train_days_returns_the_train_days_sorted_once():
    assert require_train_days([D05, D04, D05]) == [D04, D05]


def test_span_days_skips_a_day_without_role_and_refuses_a_day_of_another_role():
    start = partition_bounds(D04)[0] - timedelta(hours=3)  # reaches 03-03, no role

    assert span_days(start, partition_bounds(D04)[1]) == [D04]
    with pytest.raises(TrainDaysOnlyError, match="2021-03-09"):
        span_days(at(7, 23), at(9, 0, 10))


def test_main_with_a_tuning_day_exits_1_before_reading_anything(caplog):
    assert main(["2021-03-09"]) == 1
    assert "not a train day" in caplog.text


def write_day(s3: S3Client, dataset: str, day: date, rows: list[dict]) -> None:
    key = f"{get_spec(dataset).prefix(day)}/part.parquet"
    s3.write_parquet(build_frame(dataset, rows), key, dataset=dataset)


def test_read_span_reads_the_rows_available_in_the_span_of_each_train_day(tmp_path):
    s3 = S3Client.for_directory(tmp_path)
    day04 = [at(4, 23, 50), at(4, 23, 55), at(4, 23, 59)]
    day05 = [at(5, 0, 5), at(5, 0, 30), at(5, 1)]
    write_day(s3, CONTAINER, D04, [container(moment) for moment in day04])
    write_day(s3, CONTAINER, D05, [container(moment) for moment in day05])

    frame = read_span(s3, CONTAINER, ["available_time"], (at(4, 23, 55), at(5, 0, 30)))

    # The start is included, the end excluded.
    assert frame["available_time"].to_list() == [at(4, 23, 55), at(4, 23, 59), at(5, 0, 5)]


def test_read_span_with_a_train_day_missing_raises(tmp_path):
    s3 = S3Client.for_directory(tmp_path)
    write_day(s3, CONTAINER, D04, [container(at(4, 23, 50))])

    with pytest.raises(MissingPartitionError):
        read_span(s3, CONTAINER, ["available_time"], (at(4, 23), at(5, 1)))


def test_app_points_gives_one_series_per_service_and_kpi_at_its_available_time():
    rows = [app(at(4, 10, 1), "ServiceTest1"), app(at(4, 10, 1), "ServiceTest2")]

    points = app_points(build_frame(APP, rows)).sort("series")

    assert points.height == 8
    assert points["series"].to_list()[:4] == [
        "ServiceTest1/cnt",
        "ServiceTest1/mrt",
        "ServiceTest1/rr",
        "ServiceTest1/sr",
    ]
    assert set(points["time"].to_list()) == {at(4, 10, 1)}


def deviations(rows: list[tuple[str, str, object]]) -> pl.DataFrame:
    """A `series_deviations` frame reduced to what `view_fields` reads."""
    columns = {first_over_column(t): pl.Datetime("ms", "UTC") for t in (5.0, 10.0, 20.0)}
    schema = {"series": pl.String, "status": pl.String, "level_change": pl.Boolean}
    schema |= {"max_z": pl.Float64, **columns}
    data = [
        {"series": s, "status": status, "level_change": False, "max_z": z, **dict.fromkeys(columns)}
        for s, status, z in rows
    ]
    return pl.DataFrame(data, schema=schema)


def test_view_fields_with_no_scored_series_is_not_testable_rather_than_invisible():
    frame = deviations([("a", SeriesStatus.SPARSE, None), ("b", SeriesStatus.CONSTANT, None)])

    fields = view_fields("any", frame, at(4, 12))

    assert (fields["any_series"], fields["any_scored"]) == (2, 0)
    assert fields["any_z5"] is None
    assert fields["any_z5_delay_min"] is None


def test_view_fields_takes_the_earliest_deviating_point_of_any_scored_series():
    frame = deviations([("a", SeriesStatus.SCORED, 12.0), ("b", SeriesStatus.SCORED, 7.0)])
    frame = frame.with_columns(
        pl.Series(first_over_column(5.0), [at(4, 12, 3), at(4, 11, 59)]),
        pl.Series(first_over_column(10.0), [at(4, 12, 3), None]),
    )

    fields = view_fields("any", frame, at(4, 12))

    assert (fields["any_z5"], fields["any_z5_delay_min"]) == (True, -1.0)
    assert (fields["any_z10"], fields["any_z10_delay_min"]) == (True, 3.0)
    assert (fields["any_z20"], fields["any_max_z"]) == (False, 12.0)


def test_day_windows_draw_controls_on_the_incident_s_component_and_day_only():
    incidents = [
        Incident(at(4, 12), "Tomcat01", "high CPU usage"),
        Incident(at(5, 9), "MG01", "network latency"),
    ]

    windows = day_windows(D04, incidents)

    assert [w.kind for w in windows] == ["incident"] + ["control"] * CONTROLS_PER_INCIDENT
    assert {(w.incident, w.component, w.reason) for w in windows} == {
        ("I00", "Tomcat01", "high CPU usage")
    }
    start, end = partition_bounds(D04)
    assert all(start < w.t0 < end for w in windows)
    assert day_windows(D04, incidents) == windows
    # An incident of another day earlier in the list does not end the search.
    assert [w.incident for w in day_windows(D05, incidents)] == ["I01"] * (
        1 + CONTROLS_PER_INCIDENT
    )


def test_counts_leave_the_not_testable_windows_out():
    frame = pl.DataFrame({"v": [True, False, None, True]}, schema={"v": pl.Boolean})

    assert counts(frame, "v") == (2, 3)
    assert rate_text(2, 3) == "2/3 (67%)"
    assert rate_text(0, 0) == "0/0"


def test_incident_differences_pair_each_incident_with_its_own_controls():
    frame = pl.DataFrame(
        {
            "kind": ["incident", "control", "control", "incident", "control", "control"]
            + ["incident", "control"],
            "incident": ["I00", "I00", "I00", "I01", "I01", "I01", "I02", "I02"],
            "v": [True, True, False, False, True, None, True, None],
        }
    )

    # I02 has no scored control: it is left out, not compared with nothing.
    assert incident_differences(frame, "v") == [0.5, -1.0]


def test_container_points_take_the_kpi_as_series_and_the_available_time_as_time():
    rows = [container(at(4, 10), "OSLinux-CPU_CPU_CPUCpuUtil")]

    points = container_points(build_frame(CONTAINER, rows))

    assert points.rows() == [("Tomcat01", "OSLinux-CPU_CPU_CPUCpuUtil", at(4, 10), 12.5)]
    assert points.columns == ["cmdb_id", "series", "time", "value"]


def test_top_series_lists_the_three_largest_z_first():
    frame = pl.DataFrame({"series": ["a", "b", "c", "d"], "max_z": [3.0, 1.0, 40.0, 7.4]})

    assert top_series(frame) == "c (z 40); d (z 7); a (z 3)"


def series(name: str, rows: list[tuple]) -> pl.DataFrame:
    return pl.DataFrame(
        {"series": [name] * len(rows), "time": [t for t, _ in rows], "value": [v for _, v in rows]},
        schema={"series": pl.String, "time": pl.Datetime("ms", "UTC"), "value": pl.Float64},
    )


def test_window_row_scores_the_component_its_reason_series_and_the_business_kpis():
    # Two minutes apart from 09:00: a CPU series that jumps at 12:02, a memory series that
    # stays flat, a business KPI that never moves.
    t0 = at(4, 12)
    calm = [(at(4, 9) + k * 2 * MINUTE, 10.0 + k % 3) for k in range(89)]
    cpu = series("OSLinux-CPU_CPU_CPUCpuUtil", [*calm, (at(4, 12, 2), 90.0)])
    memory = series("OSLinux-OSLinux_MEMORY_MEMORY_MEMUsedMemPerc", [*calm, (at(4, 12, 2), 11.0)])
    business = series("ServiceTest1/sr", [*calm, (at(4, 12, 2), 11.0)])
    context = Context(
        (), ((at(4, 12, 10), at(4, 12, 20)),), {"Tomcat01": pl.concat([cpu, memory])}, business
    )

    cpu_row = window_row(
        ProfileWindow("incident", "I00", "Tomcat01", "high CPU usage", t0), context
    )
    memory_row = window_row(
        ProfileWindow("incident", "I00", "Tomcat01", "high memory usage", t0), context
    )

    assert (cpu_row["any_series"], cpu_row["reason_series"], cpu_row["app_series"]) == (2, 1, 1)
    assert (cpu_row["any_z20"], cpu_row["reason_z20"], cpu_row["app_z5"]) == (True, True, False)
    assert cpu_row["reason_z20_delay_min"] == 2.0
    assert (memory_row["any_z20"], memory_row["reason_z5"]) == (True, False)
    assert cpu_row["in_unlabelled_episode"] is True
    assert (cpu_row["component_kind"], cpu_row["day"]) == ("Tomcat", "2021-03-04")


def test_window_row_of_a_component_without_metrics_is_not_testable():
    context = Context((), (), {}, series("ServiceTest1/sr", []))

    row = window_row(
        ProfileWindow("control", "I00", "Redis01", "high CPU usage", at(4, 12)), context
    )

    assert (row["any_series"], row["any_z5"], row["in_unlabelled_episode"]) == (0, None, False)


def episode(start, minutes: int, services: int, rule: str = "strict") -> Episode:
    return Episode(
        rule, start, start + minutes * MINUTE, minutes, services, services, 0.0, 6e4, 10, 50.0
    )


def test_examined_takes_the_largest_unlabelled_strict_episodes_with_their_rank_in_time():
    a = episode(at(4, 1), 5, 6)
    b = episode(at(4, 2), 14, 11)
    c = episode(at(4, 3), 5, 11)  # as long as a, more services: before it
    d = episode(at(4, 4), 6, 8)
    labelled = episode(at(4, 5), 30, 11)
    loose = episode(at(4, 6), 40, 11, rule="loose")
    incident = Incident(at(4, 5), "Tomcat01", "high CPU usage")
    records = [EpisodeRecord(e, ()) for e in (a, b, c, d, loose)]
    records.append(EpisodeRecord(labelled, (incident,)))

    assert examined(records) == [(2, b), (4, d), (3, c)]


A = Incident(at(4, 12), "Tomcat01", "high CPU usage")
B = Incident(at(4, 20), "MG01", "network latency")


def profile(windows: pl.DataFrame, episodes: list[EpisodeRecord]) -> Profile:
    return Profile([D04], [A, B], windows, episodes, [], [], pl.DataFrame(), pl.DataFrame())


def visibility_frame() -> pl.DataFrame:
    """Two incidents and four controls, every view visible at every threshold as given."""
    kinds = ["incident", "control", "control", "incident", "control", "control"]
    seen = [True, True, False, None, False, False]
    delays = [3.0, None, None, None, None, None]
    columns = {"kind": kinds, "incident": ["I00"] * 3 + ["I01"] * 3}
    columns["in_unlabelled_episode"] = [False, True, False, False, False, False]
    for view in ("any", "reason", "app"):
        for threshold in ("5", "10", "20"):
            columns[f"{view}_z{threshold}"] = seen
            columns[f"{view}_z{threshold}_delay_min"] = delays
    return pl.DataFrame(columns)


def test_headline_rows_count_the_scored_windows_and_pair_each_incident_with_its_controls():
    row = headline_rows(visibility_frame())[0]

    # I01 is not testable: one incident scored, visible; four controls, one visible, and
    # that one is in an unlabelled episode; I00's difference is 1 - 1/2.
    assert row[:3] == ["any", "5", "1/1 (100%)"]
    assert row[4:7] == ["1/4 (25%)", "0/3 (0%)", "+50"]


def test_delay_rows_give_the_delay_quantiles_of_the_visible_incidents_only():
    assert delay_rows(visibility_frame())[0] == ["any", "5", "1", "+3.0", "+3.0"]


def test_totals_rows_count_the_unlabelled_episodes_of_the_day_against_its_normal_period():
    unlabelled = episode(at(4, 15), 10, 11)
    labelled = episode(at(4, 12, 5), 5, 11)
    records = [EpisodeRecord(unlabelled, ()), EpisodeRecord(labelled, (A,))]

    rows = totals_rows(profile(visibility_frame(), records))

    # Normal period: 1,440 minutes less two 16-minute windows.
    assert rows[0] == ["2021-03-04", "strict", "1", "10", "1408", "0.7%", "0"]
    assert rows[1][2:4] == ["0", "0"]


def test_episode_frame_gives_the_gaps_to_the_nearest_incidents_in_minutes():
    frame = episode_frame([EpisodeRecord(episode(at(4, 15), 10, 11), ())], [A, B])

    row = frame.row(0, named=True)
    assert (row["start"], row["end"], row["labelled"]) == (
        "2021-03-04 15:00",
        "2021-03-04 15:10",
        False,
    )
    assert (row["after_incident_min"], row["before_incident_min"]) == (180.0, 290.0)
    assert row["incident_before"] == "2021-03-04 12:00 Tomcat01 high CPU usage"
