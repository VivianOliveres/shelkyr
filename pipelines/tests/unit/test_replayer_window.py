import argparse
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from replayer.window import ReplayWindow, parse_instant

SHANGHAI = ZoneInfo("Asia/Shanghai")


def at(day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(2021, 3, day, hour, minute, tzinfo=SHANGHAI)


def test_parse_instant_with_offset_returns_the_aware_instant_in_utc():
    assert parse_instant("2021-03-04T10:00:00+08:00") == datetime(2021, 3, 4, 2, tzinfo=UTC)
    assert parse_instant("2021-03-04T02:00:00Z") == datetime(2021, 3, 4, 2, tzinfo=UTC)
    assert parse_instant("2021-03-04T10:00:00+08:00").tzinfo is UTC


def test_parse_instant_with_milliseconds_keeps_them():
    moment = parse_instant("2021-03-04T10:00:00.500+08:00")

    assert moment == datetime(2021, 3, 4, 2, 0, 0, 500_000, tzinfo=UTC)


def test_parse_instant_without_offset_is_refused_with_the_fix():
    with pytest.raises(argparse.ArgumentTypeError, match=r"no UTC offset.*\+08:00"):
        parse_instant("2021-03-04T10:00:00")


def test_parse_instant_with_garbage_is_refused_with_the_form():
    with pytest.raises(argparse.ArgumentTypeError, match="ISO 8601"):
        parse_instant("yesterday")


def test_window_with_end_not_after_start_is_refused():
    with pytest.raises(ValueError, match="after its start"):
        ReplayWindow(at(4, 10), at(4, 10))


def test_window_with_naive_bound_is_refused():
    with pytest.raises(ValueError, match="aware"):
        ReplayWindow(datetime(2021, 3, 4, 10), at(4, 11))


def test_window_with_bounds_in_another_zone_keeps_them_in_utc():
    window = ReplayWindow(at(4, 10), at(4, 11))

    assert window.start == datetime(2021, 3, 4, 2, tzinfo=UTC)
    assert window.start.tzinfo is UTC
    assert window.end.tzinfo is UTC


def test_window_bounds_in_epoch_milliseconds():
    window = ReplayWindow(at(4, 0), at(4, 0, 1))

    assert (window.start_ms, window.end_ms) == (1_614_787_200_000, 1_614_787_260_000)


def test_days_with_window_ending_at_midnight_exclude_the_next_partition():
    assert ReplayWindow(at(4, 23), at(5, 0)).days() == [date(2021, 3, 4)]


def test_days_with_window_across_midnight_include_both_partitions():
    assert ReplayWindow(at(4, 23), at(5, 0, 1)).days() == [date(2021, 3, 4), date(2021, 3, 5)]


def test_slices_cover_the_window_without_gap_or_overlap():
    window = ReplayWindow(at(4, 10), at(4, 10, 25))

    slices = list(window.slices(timedelta(minutes=10)))

    assert [(s.start, s.end) for s in slices] == [
        (at(4, 10), at(4, 10, 10)),
        (at(4, 10, 10), at(4, 10, 20)),
        (at(4, 10, 20), at(4, 10, 25)),
    ]


def test_slices_with_width_dividing_the_window_end_on_its_end():
    slices = list(ReplayWindow(at(4, 10), at(4, 10, 20)).slices(timedelta(minutes=10)))

    assert [s.end for s in slices] == [at(4, 10, 10), at(4, 10, 20)]


def test_slices_with_zero_width_is_refused():
    with pytest.raises(ValueError, match="positive"):
        list(ReplayWindow(at(4, 10), at(4, 11)).slices(timedelta(0)))


@pytest.mark.parametrize("microsecond", [1, 500, 999_999])
def test_window_with_a_bound_finer_than_the_millisecond_is_refused(microsecond):
    with pytest.raises(ValueError, match="millisecond"):
        ReplayWindow(at(4, 23), datetime(2021, 3, 5, 0, 0, 0, microsecond, tzinfo=SHANGHAI))
    with pytest.raises(ValueError, match="millisecond"):
        ReplayWindow(datetime(2021, 3, 4, 0, 0, 0, microsecond, tzinfo=SHANGHAI), at(4, 23))


def test_window_with_whole_milliseconds_is_accepted():
    window = ReplayWindow(at(4, 23), datetime(2021, 3, 5, 0, 0, 0, 1000, tzinfo=SHANGHAI))

    assert window.days() == [date(2021, 3, 4), date(2021, 3, 5)]
