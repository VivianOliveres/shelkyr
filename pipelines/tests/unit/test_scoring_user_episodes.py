"""The episode finder of the train-day profile (`scoring.user_episodes`), on business KPI
rows of production shape: one row per service per minute with traffic, invented values."""

from datetime import datetime, timedelta

import polars as pl
import pytest
from replayer_bronze import at

from scoring.detection import Incident
from scoring.user_episodes import (
    LOOSE,
    STRICT,
    covered,
    find_episodes,
    nearest_incidents,
    overlapping_incidents,
    qualifying_minutes,
    silences,
)

MINUTE = timedelta(minutes=1)
SERVICES = [f"ServiceTest{k}" for k in range(1, 12)]
HEALTHY = {"rr": 100.0, "sr": 100.0, "cnt": 40, "mrt": 120.0}
DOWN = {"rr": 0.0, "sr": 0.0, "cnt": 3, "mrt": 60_000.0}


def frame(rows: list[dict]) -> pl.DataFrame:
    """Rows as bronze `metric_app` holds them (`timestamp` and `available_time` included)."""
    schema = {
        "timestamp": pl.Int64,
        "rr": pl.Float64,
        "sr": pl.Float64,
        "cnt": pl.Int64,
        "mrt": pl.Float64,
        "tc": pl.String,
        "event_time": pl.Datetime("ms", "UTC"),
        "available_time": pl.Datetime("ms", "UTC"),
    }
    return pl.DataFrame(rows, schema=schema)


def minute_rows(moment: datetime, failing: int, values: dict = DOWN) -> list[dict]:
    """Every service's row of `moment`, the first `failing` services with `values`."""
    return [
        {
            **(values if k < failing else HEALTHY),
            "tc": service,
            "timestamp": int(moment.timestamp()),
            "event_time": moment,
            "available_time": moment + MINUTE,
        }
        for k, service in enumerate(SERVICES)
    ]


def day(failing_by_minute: dict[int, int]) -> pl.DataFrame:
    """The hour from 10:00, every service present; minute k has the given count of failing
    services (none by default)."""
    rows = []
    for k in range(60):
        rows += minute_rows(at(4, 10, k), failing_by_minute.get(k, 0))
    return frame(rows)


def test_find_episodes_with_six_services_down_for_five_minutes_finds_one_strict_episode():
    app = day(dict.fromkeys(range(20, 25), 6))

    episodes = find_episodes(app, STRICT)

    assert len(episodes) == 1
    episode = episodes[0]

    assert (episode.rule, episode.start, episode.end) == ("strict", at(4, 10, 20), at(4, 10, 25))
    assert (episode.qualifying_minutes, episode.max_services, episode.services) == (5, 6, 6)
    assert (episode.worst_sr, episode.max_mrt) == (0.0, 60_000.0)
    # 5 minutes x (6 x 3 + 5 x 40) requests, against 11 x 40 a minute around it.
    assert episode.requests == 5 * (6 * 3 + 5 * 40)
    assert episode.expected_requests == pytest.approx(5 * 11 * 40)
    assert episode.request_ratio == pytest.approx((6 * 3 + 5 * 40) / (11 * 40))


def test_find_episodes_with_one_service_too_few_or_one_minute_too_short_finds_none():
    assert find_episodes(day(dict.fromkeys(range(20, 25), 5)), STRICT) == []
    assert find_episodes(day(dict.fromkeys(range(20, 24), 6)), STRICT) == []


def test_find_episodes_counts_a_service_as_failing_on_a_slow_response_alone():
    slow = {**HEALTHY, "mrt": 30_000.0}
    rows = [row for k in range(5) for row in minute_rows(at(4, 10, k), 6, slow)]

    assert [e.services for e in find_episodes(frame(rows), STRICT)] == [6]
    assert qualifying_minutes(frame(rows), STRICT)["failing"].to_list() == [6] * 5


def test_find_episodes_with_a_success_rate_at_the_limit_does_not_count_it_as_failing():
    at_limit = {**HEALTHY, "sr": 50.0}  # the strict rule takes a rate below 50 only
    rows = [row for k in range(5) for row in minute_rows(at(4, 10, k), 11, at_limit)]

    assert find_episodes(frame(rows), STRICT) == []


def test_find_episodes_counts_the_services_failing_in_its_qualifying_minutes_only():
    # Six services down 10:00-10:02 and 10:05-10:06; in the hole, 10:03, a seventh fails alone.
    rows = [row for k in (0, 1, 2, 5, 6) for row in minute_rows(at(4, 10, k), 6)]
    hole = minute_rows(at(4, 10, 3), 0) + minute_rows(at(4, 10, 4), 0)
    hole[6] = {**hole[6], **DOWN}

    episodes = find_episodes(frame(rows + hole), STRICT)

    assert [(e.qualifying_minutes, e.services) for e in episodes] == [(5, 6)]


def test_find_episodes_with_a_hole_of_two_minutes_keeps_one_episode_and_of_three_splits():
    two = {**dict.fromkeys(range(20, 23), 6), **dict.fromkeys(range(25, 28), 6)}
    three = {**dict.fromkeys(range(20, 25), 6), **dict.fromkeys(range(28, 33), 6)}

    merged = find_episodes(day(two), STRICT)
    split = find_episodes(day(three), STRICT)

    assert [(e.start, e.end, e.qualifying_minutes) for e in merged] == [
        (at(4, 10, 20), at(4, 10, 28), 6)
    ]
    assert [(e.start, e.end) for e in split] == [
        (at(4, 10, 20), at(4, 10, 25)),
        (at(4, 10, 28), at(4, 10, 33)),
    ]


def test_find_episodes_never_reads_a_missing_minute_as_a_failure():
    # Six services down at 10:20 and 10:21, then no row at all for ten minutes.
    rows = [row for k in (20, 21) for row in minute_rows(at(4, 10, k), 6)]
    rows += [row for k in range(32, 40) for row in minute_rows(at(4, 10, k), 0)]

    assert find_episodes(frame(rows), LOOSE) == []


def test_find_episodes_loose_rule_takes_a_milder_failure_the_strict_one_does_not():
    mild = {**HEALTHY, "sr": 85.0}
    rows = [row for k in range(3) for row in minute_rows(at(4, 10, k), 3, mild)]

    assert len(find_episodes(frame(rows), LOOSE)) == 1
    assert find_episodes(frame(rows), STRICT) == []


def test_find_episodes_expects_the_mean_traffic_of_the_half_hour_on_each_side():
    # 10:00-10:04 down; 30 minutes before at 11 x 40 a minute, 30 after at 11 x 20, and the
    # minutes beyond either half hour at 11 x 1,000, never read.
    rows = [row for k in range(5) for row in minute_rows(at(4, 10, k), 6)]
    for k in range(1, 32):
        rows += [
            {**r, "cnt": 1_000 if k == 31 else 40} for r in minute_rows(at(4, 10) - k * MINUTE, 0)
        ]
    for k in range(5, 36):
        rows += [{**r, "cnt": 1_000 if k == 35 else 20} for r in minute_rows(at(4, 10, k), 0)]

    episodes = find_episodes(frame(rows), STRICT)

    assert [e.expected_requests for e in episodes] == [pytest.approx(5 * 11 * 30)]


def test_find_episodes_with_no_traffic_around_has_no_expected_requests():
    rows = [row for k in range(5) for row in minute_rows(at(4, 10, k), 6)]

    episodes = find_episodes(frame(rows), STRICT)

    assert [(e.expected_requests, e.request_ratio) for e in episodes] == [(None, None)]


def test_silences_lists_the_runs_of_five_minutes_without_any_row_and_no_shorter():
    present = [0, 1, 7, 8, 12]  # holes: 2..6 (five minutes), 9..11 (three)
    rows = [row for k in present for row in minute_rows(at(4, 10, k), 0)]

    assert silences(frame(rows)) == [(at(4, 10, 2), at(4, 10, 7))]


def test_silences_with_one_service_reporting_is_not_silence():
    rows = minute_rows(at(4, 10), 0) + minute_rows(at(4, 10, 10), 0)
    rows += [
        {**r, "tc": "ServiceTest1"} for k in range(1, 10) for r in minute_rows(at(4, 10, k), 0)[:1]
    ]

    assert silences(frame(rows)) == []


A = Incident(at(4, 12), "Tomcat01", "high CPU usage")  # window 11:59 to 12:15
B = Incident(at(4, 14), "MG01", "network latency")


def test_overlapping_incidents_takes_a_window_touching_the_episode_and_not_one_before():
    assert overlapping_incidents(at(4, 12, 15), at(4, 12, 30), [A, B]) == [A]
    assert overlapping_incidents(at(4, 12, 16), at(4, 12, 30), [A, B]) == []
    # The episode's end is excluded: one ending at the window's start does not touch it.
    assert overlapping_incidents(at(4, 11, 50), at(4, 11, 59), [A, B]) == []


def test_nearest_incidents_takes_the_latest_before_and_the_earliest_after():
    assert nearest_incidents(at(4, 13), at(4, 13, 10), [B, A]) == (A, B)
    assert nearest_incidents(at(4, 15), at(4, 15, 10), [A, B]) == (B, None)
    # An incident inside the span is neither before nor after it.
    assert nearest_incidents(at(4, 11, 55), at(4, 12, 5), [A, B]) == (None, B)
    # One at the span's start is inside it; one at its end (excluded) is after it.
    assert nearest_incidents(at(4, 12), at(4, 12, 10), [A, B]) == (None, B)
    assert nearest_incidents(at(4, 11, 50), at(4, 12), [A, B]) == (None, A)


def test_covered_counts_overlapping_intervals_once_and_clips_them_to_the_day():
    bounds = (at(4, 0), at(5, 0))
    intervals = [
        (at(3, 23, 50), at(4, 0, 10)),  # 10 minutes inside
        (at(4, 12), at(4, 12, 16)),
        (at(4, 12, 10), at(4, 12, 20)),  # with the one above: 20 minutes
        (at(4, 23, 55), at(5, 0, 5)),  # 5 minutes inside
    ]

    assert covered(bounds, intervals) == timedelta(minutes=35)
    assert covered(bounds, []) == timedelta(0)
