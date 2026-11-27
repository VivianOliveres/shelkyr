"""Reference backfill: fetch one day from a source and replace its bronze partition.

Idempotent: the partition is touched last, prior files are deleted before the write, the
filename is deterministic, and a failure restores what was there.

Run: `uv run python -m steps.backfill_example --start-date 2026-03-01 --end-date 2026-03-02`
"""

import math
from datetime import date
from enum import StrEnum

import polars as pl

from config import get_config
from steps.cli import build_step_parser, resolve_date_range
from storage.datasets import build_frame, get_spec
from storage.frames import check_control_total
from storage.locks import step_lock
from storage.paths import BACKFILL_GLOB, backfill_filename, iter_days, success_marker
from storage.s3_client import S3Client
from utils.logging import get_logger

logger = get_logger(__name__)

STEP = "backfill_items"
DATASET = "bronze_items"
SOURCE = "items"
MEASURE = "amount"  # the column of the control total
SPEC = get_spec(DATASET)


class EmptySourcePolicy(StrEnum):
    """What a day does when the source answers successfully with zero rows.

    A FAILED fetch is never an empty source: it raises and the prior output stays.
    """

    # Prior files stay. Safe against a source that answers "nothing" when it is degraded,
    # but the partition then no longer matches the source: a re-run is not a fresh run.
    KEEP_PRIOR = "keep-prior"
    # Prior files are deleted and the partition is marked complete and empty. Strictly
    # idempotent; only for a source whose empty answer can be trusted.
    CLEAR_PARTITION = "clear-partition"


def fetch_from_api(day: date) -> list[dict]:
    """Every source record whose event time falls on `day` in the partition timezone.

    Stub: the project replaces it. Retry transient errors here, raise on permanent ones, and
    drop personal identifiers before returning.
    """
    raise NotImplementedError(f"No source wired for {SOURCE} ({day})")


def backfill_day(
    day: date, s3: S3Client, *, on_empty: EmptySourcePolicy, dry_run: bool = False
) -> int:
    """Backfill one day. Returns the number of rows written (or that a dry run would write)."""
    records = fetch_from_api(day)  # first: a failed fetch leaves the partition untouched
    logger.info("%s: fetched %d records", day, len(records))
    if not records and on_empty is EmptySourcePolicy.KEEP_PRIOR:
        logger.warning("%s: empty source, prior output kept (%s)", day, on_empty.value)
        return 0
    df = prepare_frame(records)
    if dry_run:
        n_prior = len(s3.glob(SPEC.glob(day, BACKFILL_GLOB)))
        logger.info("%s: dry run, would delete %d file(s) and write %d rows", day, n_prior, len(df))
        return len(df)
    with step_lock(STEP, day.isoformat()):
        replace_partition(s3, day, df, source_total=_source_total(records))
    return len(df)


def prepare_frame(records: list[dict]) -> pl.DataFrame:
    df = build_frame(DATASET, records)
    # Sources overlap at pagination boundaries and on retries.
    deduped = df.unique(subset=SPEC.natural_key, keep="first", maintain_order=True)
    logger.info("After dedup: %d rows (%d removed)", len(deduped), len(df) - len(deduped))
    return deduped


def _source_total(records: list[dict]) -> float:
    """The measure summed over distinct keys, from the raw records, not from the frame."""
    first_by_key: dict[tuple, float] = {}
    for record in records:
        first_by_key.setdefault(tuple(record[k] for k in SPEC.natural_key), record[MEASURE])
    return math.fsum(first_by_key.values())


def replace_partition(s3: S3Client, day: date, df: pl.DataFrame, *, source_total: float) -> None:
    """Delete what a prior run left, write, verify. The prior files come back on any failure."""
    prefix = SPEC.prefix(day)
    output_key = f"{prefix}/{backfill_filename(SOURCE)}"
    existing = s3.glob(SPEC.glob(day, BACKFILL_GLOB))
    with s3.backup_and_rollback(existing):
        if existing:
            logger.info("%s: deleting %d file(s) of a prior run", day, len(existing))
            # A prior run may have written more shards than this one: overwriting is not enough.
            s3.rm(existing)
        if not df.is_empty():
            s3.write_parquet(df, output_key, dataset=DATASET)
            written = s3.read_parquet([output_key], dataset=DATASET)
            check_control_total(f"{MEASURE} {day}", source_total, float(written[MEASURE].sum()))
        s3.write_marker(success_marker(prefix))  # last: readers tell "empty" from "missing"
    logger.info("%s: partition replaced, %d rows", day, len(df))


def main(argv: list[str] | None = None) -> int:
    parser = build_step_parser(__doc__ or STEP)
    parser.add_argument(
        "--on-empty-source",
        type=EmptySourcePolicy,
        choices=list(EmptySourcePolicy),
        default=EmptySourcePolicy.KEEP_PRIOR,
        help="When the source returns zero rows: keep the prior files, or clear the partition",
    )
    args = parser.parse_args(argv)
    start, end = resolve_date_range(args, DATASET)
    s3 = S3Client.from_config(get_config())
    total = 0
    for day in iter_days(start, end):
        total += backfill_day(day, s3, on_empty=args.on_empty_source, dry_run=args.dry_run)
    logger.info("Backfill %s to %s: %d rows", start, end, total)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
