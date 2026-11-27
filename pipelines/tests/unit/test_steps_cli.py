from datetime import date, datetime, timedelta

import pytest

from steps.cli import build_step_parser, resolve_date_range
from storage.datasets import get_spec
from storage.paths import partition_timezone


def parse(*argv: str):
    return build_step_parser("test step").parse_args(list(argv))


def test_step_parser_with_all_flags_parses_dates_and_dry_run():
    args = parse("--start-date", "2026-03-01", "--end-date", "20260302", "--dry-run")

    assert (args.start_date, args.end_date) == (date(2026, 3, 1), date(2026, 3, 2))
    assert args.dry_run is True


def test_step_parser_without_dry_run_flag_defaults_to_real_run():
    assert parse().dry_run is False


def test_step_parser_with_malformed_date_exits(capsys):
    with pytest.raises(SystemExit):
        parse("--start-date", "March 1st")

    assert "Expected YYYY-MM-DD" in capsys.readouterr().err


def test_resolve_date_range_with_explicit_dates_returns_them():
    args = parse("--start-date", "2026-03-01", "--end-date", "2026-03-02")

    assert resolve_date_range(args, "bronze_items") == (date(2026, 3, 1), date(2026, 3, 2))


def test_resolve_date_range_without_dates_covers_reprocessing_window_until_yesterday():
    yesterday = datetime.now(partition_timezone()).date() - timedelta(days=1)

    start, end = resolve_date_range(parse(), "bronze_items")

    assert end == yesterday
    assert (end - start).days == get_spec("bronze_items").reprocess_days


def test_resolve_date_range_with_only_one_date_exits():
    with pytest.raises(SystemExit, match="both"):
        resolve_date_range(parse("--start-date", "2026-03-01"), "bronze_items")


def test_resolve_date_range_with_end_before_start_exits():
    args = parse("--start-date", "2026-03-02", "--end-date", "2026-03-01")

    with pytest.raises(SystemExit, match="before"):
        resolve_date_range(args, "bronze_items")
