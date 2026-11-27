"""The arguments every step shares: a date range and a dry run."""

import argparse
from datetime import date, datetime, timedelta

from storage.datasets import get_spec
from storage.paths import partition_timezone


def _parse_date(text: str) -> date:
    try:
        return date.fromisoformat(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"Invalid date '{text}'. Expected YYYY-MM-DD or YYYYMMDD"
        ) from error


def build_step_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--start-date", type=_parse_date, help="First day, included")
    parser.add_argument("--end-date", type=_parse_date, help="Last day, included")
    parser.add_argument(
        "--dry-run", action="store_true", help="Log what would change; write and delete nothing"
    )
    return parser


def resolve_date_range(args: argparse.Namespace, dataset: str) -> tuple[date, date]:
    """The requested range; with no dates, the dataset's reprocessing window ending yesterday.

    The default is what a scheduled run uses: it rewrites the days late rows can still reach.
    """
    if (args.start_date is None) != (args.end_date is None):
        raise SystemExit("Give both --start-date and --end-date, or neither")
    if args.start_date is not None:
        if args.end_date < args.start_date:
            raise SystemExit(f"--end-date {args.end_date} is before --start-date {args.start_date}")
        return args.start_date, args.end_date
    yesterday = datetime.now(partition_timezone()).date() - timedelta(days=1)
    return yesterday - timedelta(days=get_spec(dataset).reprocess_days), yesterday
