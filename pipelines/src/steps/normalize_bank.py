"""Normalise the raw OpenRCA Bank copy (`raw/Bank/`) to bronze, one day partition at a time.

Writes the four telemetry datasets under `bronze/Bank/` and the incidents of `record.csv`
under `bronze/labels/Bank/incident/` (`query.csv` is not ingested).

- Source columns are kept as read; `event_time` (UTC, ms) is added from `timestamp`, whose
  unit (seconds or milliseconds) is detected per file from the magnitude of its values.
  Telemetry also gets `available_time`, the instant the row could first be known (rules:
  `storage.datasets.bank_availability_delay`, plus the clock offset of a span whose emitter's
  clock ran behind, `SPAN_CLOCK_OFFSETS`); a row without one, or known before its event time
  (a null or negative `duration`), fails the step. An Apache access-log line
  whose duration cannot be read keeps its event time: the step logs their count per day and
  per log name.
- A partition holds the rows whose AVAILABLE TIME falls in its day (partition timezone; the
  event time for the labels), sorted by it then by the natural key, whatever source
  directory they come from: day D reads the directories D-1, D and D+1 that exist. A file
  with a row available outside the three days that read it fails the step: the row would
  be lost. A run covering every day the rows fall in writes each distinct row exactly once.
- Exact duplicate rows are removed and counted; two different rows on one natural key fail.
- Empty source: the dataset is frozen, so a day with no row is trusted. Its prior files are
  deleted and it gets its `_SUCCESS` marker and no file. A failed read raises before the
  partition is touched.

Run: `just step normalize_bank --start-date 2021-03-03 --end-date 2021-03-26`; one dataset
only: `... --dataset bronze_bank_log_service`.
"""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from enum import StrEnum
from typing import Any

import polars as pl

from config import get_config
from steps.cli import build_step_parser, resolve_date_range
from storage.datasets import (
    BANK_AVAILABLE_TIME,
    BANK_EVENT_TIME,
    BANK_EVENT_TIME_TYPE,
    MILLISECOND,
    DatasetContractError,
    bank_availability_delay,
    bank_available_time,
    bank_unread_delay,
    get_spec,
)
from storage.frames import check_control_total
from storage.locks import step_lock
from storage.paths import (
    BACKFILL_GLOB,
    RAW_BANK_RECORD,
    RAW_BANK_TELEMETRY,
    backfill_filename,
    iter_days,
    partition_bounds,
    raw_bank_directory_day,
    raw_bank_telemetry_key,
    success_marker,
)
from storage.s3_client import S3Client
from utils.logging import get_logger

logger = get_logger(__name__)

STEP = "normalize_bank"
SOURCE_TIMESTAMP = "timestamp"
# Dataset -> its file in a telemetry directory of the raw copy.
TELEMETRY_FILES: dict[str, str] = {
    "bronze_bank_metric_app": "metric/metric_app.csv",
    "bronze_bank_metric_container": "metric/metric_container.csv",
    "bronze_bank_log_service": "log/log_service.csv",
    "bronze_bank_trace_span": "trace/trace_span.csv",
}
LABELS = "bronze_labels_bank_incident"
# Every dataset the step writes, in the order a run writes them for each day.
STEP_DATASETS: tuple[str, ...] = (*TELEMETRY_FILES, LABELS)
# The column of `bronze_bank_log_service` naming the log file a line comes from.
LOG_NAME = "log_name"
OUTPUT_FILENAME = backfill_filename("bank")
# Every instant of the dataset falls in March 2021. Bounds a month wide still keep the
# seconds and the milliseconds ranges a thousand times apart, so a magnitude is one unit.
PLAUSIBLE_FROM = datetime(2021, 3, 1, tzinfo=UTC)
PLAUSIBLE_UNTIL = datetime(2021, 4, 1, tzinfo=UTC)
# The macOS metadata file the dataset ships in its telemetry directory.
IGNORED_ENTRIES = frozenset({".DS_Store"})
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


class SourceDataError(ValueError):
    """A raw file breaks the contract of the dataset: the step stops before writing."""


class TimestampUnit(StrEnum):
    SECONDS = "s"
    MILLISECONDS = "ms"

    @property
    def per_second(self) -> int:
        return 1 if self is TimestampUnit.SECONDS else 1000


@dataclass(frozen=True)
class SourceFile:
    """One raw CSV object, profiled once per run."""

    key: str
    rows: int
    unit: TimestampUnit
    # The column that places a row in its partition, and its first and last value in the file.
    time_column: str
    first: datetime
    last: datetime


@dataclass(frozen=True)
class DayCounts:
    rows_in_day: int  # rows the day's time column places in it, before deduplication
    duplicates: int  # exact duplicates removed
    rows_written: int  # rows of the written file (or that a dry run would write)


def source_schema(dataset: str) -> pl.Schema:
    """The columns of the raw file: the registered schema without the columns bronze adds."""
    added = (BANK_EVENT_TIME, BANK_AVAILABLE_TIME)
    schema = get_spec(dataset).schema
    return pl.Schema({name: dtype for name, dtype in schema.items() if name not in added})


def detect_unit(source: str, low: float, high: float) -> TimestampUnit:
    """The unit of a file's timestamps, from its smallest and largest value.

    The two plausible ranges are disjoint and every value lies between the two extremes, so
    the extremes in one range put every value in it.
    """
    units = {_unit_of(source, low), _unit_of(source, high)}
    if len(units) > 1:
        raise SourceDataError(
            f"{source}: timestamps mix seconds and milliseconds (min {low}, max {high}). "
            "Expected one unit per file"  # pragma: no mutate - error wording is not asserted
        )
    return units.pop()


def _unit_of(source: str, value: float) -> TimestampUnit:
    for unit in TimestampUnit:
        start = PLAUSIBLE_FROM.timestamp() * unit.per_second
        end = PLAUSIBLE_UNTIL.timestamp() * unit.per_second
        if start <= value < end:
            return unit
    raise SourceDataError(
        f"{source}: timestamp {value} is outside the dataset: expected epoch seconds or "
        f"milliseconds from {PLAUSIBLE_FROM:%Y-%m-%d} to {PLAUSIBLE_UNTIL:%Y-%m-%d} UTC"
    )


def event_time(unit: TimestampUnit) -> pl.Expr:
    """The source timestamp as a UTC instant at millisecond precision."""
    epoch = pl.col(SOURCE_TIMESTAMP).cast(pl.Int64)  # strict: a float must be integral first
    instant = pl.from_epoch(epoch, time_unit=unit.value)
    as_bronze = instant.dt.cast_time_unit(BANK_EVENT_TIME_TYPE.time_unit)
    return as_bronze.dt.replace_time_zone(BANK_EVENT_TIME_TYPE.time_zone).alias(BANK_EVENT_TIME)


def _epoch_to_instant(value: int, unit: TimestampUnit) -> datetime:
    return datetime.fromtimestamp(value / unit.per_second, tz=UTC)


def _epoch_ms_to_instant(value: int) -> datetime:
    return EPOCH + value * MILLISECOND  # exact, where a float division may round


class RawBank:
    """The raw Bank copy as one run sees it: its telemetry directories, each file profiled once."""

    def __init__(self, s3: S3Client) -> None:
        self.s3 = s3
        self.directories = _list_directories(s3)
        self._files: dict[str, SourceFile] = {}

    def source_file(self, key: str, dataset: str) -> SourceFile:
        if key not in self._files:
            self._files[key] = _profile(self.s3, key, dataset)
        return self._files[key]


def _list_directories(s3: S3Client) -> list[date]:
    prefix = f"{RAW_BANK_TELEMETRY}/"
    names = [key.removeprefix(prefix) for key in s3.glob(f"{prefix}*")]
    directories = sorted(raw_bank_directory_day(n) for n in names if n not in IGNORED_ENTRIES)
    logger.info(
        "%s: %d telemetry directories",
        RAW_BANK_TELEMETRY,
        len(directories),
    )
    return directories


def _profile(s3: S3Client, key: str, dataset: str) -> SourceFile:
    """Count, unit and time span of one file: one scan, before any of its rows is used."""
    ts = pl.col(SOURCE_TIMESTAMP)
    as_float = ts.cast(pl.Float64)  # exact: epoch milliseconds of 2021 fit in 53 bits
    is_integral = as_float.is_finite() & (as_float == as_float.floor())
    delay = bank_availability_delay(dataset)
    stats = (
        s3.scan_csv(key, schema=source_schema(dataset))
        .select(
            pl.len().alias("rows"),
            ts.null_count().alias("null_timestamps"),
            ts.min().alias("low"),
            ts.max().alias("high"),
            ts.filter(~is_integral).first().alias("non_integral"),
            *_availability_stats(dataset, delay),
        )
        .collect()
        .row(named=True)  # one row: an aggregate; any other count raises
    )
    if not stats["rows"]:
        raise SourceDataError(f"{key}: no row. Every file of the frozen dataset has rows")
    if stats["null_timestamps"]:
        raise SourceDataError(
            f"{key}: {stats['null_timestamps']} row(s) with a null timestamp, so no partition. "
            "Expected one in every row"  # pragma: no mutate - error wording is not asserted
        )
    if stats["non_integral"] is not None:
        raise SourceDataError(f"{key}: timestamp {stats['non_integral']} is not an integer")
    unit = detect_unit(key, stats["low"], stats["high"])
    first = _epoch_to_instant(int(stats["low"]), unit)
    last = _epoch_to_instant(int(stats["high"]), unit)
    logger.info(
        "%s: %d rows, unit %s, from %s to %s",
        key,
        stats["rows"],
        unit,
        first,
        last,
    )
    if delay is not None:  # a telemetry row is placed by its available time, not its event
        first, last = _available_range(key, delay, stats, unit)
    return SourceFile(key, stats["rows"], unit, get_spec(dataset).time_column, first, last)


def _availability_stats(dataset: str, delay: pl.Expr | None) -> list[pl.Expr]:
    """The aggregates of the availability delay and time, for a dataset that has them.

    The unit of the file is detected from this same scan, so the range of `available_time`
    is computed under each unit and the detected one is kept: one pass over a file of
    several GB. It is aggregated as epoch milliseconds: the wrong unit can give an instant
    a Python datetime cannot hold.
    """
    if delay is None:
        return []
    stats = [
        delay.null_count().alias("null_delays"),
        delay.min().alias("delay_first"),
        delay.max().alias("delay_last"),
    ]
    for unit in TimestampUnit:
        epoch_ms = bank_available_time(dataset, event_time(unit)).dt.epoch("ms")
        stats += [epoch_ms.min().alias(f"first_{unit}"), epoch_ms.max().alias(f"last_{unit}")]
    return stats


def _available_range(
    key: str, delay: pl.Expr, stats: dict[str, Any], unit: TimestampUnit
) -> tuple[datetime, datetime]:
    """The first and last `available_time` of a file; fails on a row without one or known early."""
    if stats["null_delays"]:
        raise SourceDataError(
            f"{key}: {stats['null_delays']} row(s) with a null {_delay_source(delay)}, so no "
            f"{BANK_AVAILABLE_TIME}. "
            "Expected a value in every row"  # pragma: no mutate - error wording is not asserted
        )
    if stats["delay_first"] < timedelta(0):
        raise SourceDataError(
            f"{key}: {_delay_source(delay)} gives a delay of "
            f"{stats['delay_first'] // MILLISECOND} ms, "
            "a row known before it happens. "  # pragma: no mutate - error wording is not asserted
            "Expected 0 ms or more"  # pragma: no mutate - error wording is not asserted
        )
    first = _epoch_ms_to_instant(stats[f"first_{unit}"])
    last = _epoch_ms_to_instant(stats[f"last_{unit}"])
    logger.info(
        "%s: availability delay from %s to %s, %s from %s to %s",
        key,
        stats["delay_first"],
        stats["delay_last"],
        BANK_AVAILABLE_TIME,
        first,
        last,
    )
    return first, last


def _delay_source(delay: pl.Expr) -> str:
    """The source column of a delay that can be null or negative: only the span rule can be,
    and it reads one column (the log rule reads two, and falls back to zero)."""
    (column,) = delay.meta.root_names()
    return column


def _require_near_directory(source: SourceFile, directory: date) -> None:
    """Day D reads only D-1, D and D+1: a row placed further from its directory would be lost."""
    earliest, _ = partition_bounds(directory - timedelta(days=1))
    _, latest = partition_bounds(directory + timedelta(days=1))
    if source.first < earliest or source.last >= latest:
        raise SourceDataError(
            f"{source.key}: {source.time_column} from {source.first} to "
            f"{source.last}, more than one day from its directory {directory}. "
            f"Expected every row from {earliest} to before {latest}"
        )


def scan_day(s3: S3Client, source: SourceFile, dataset: str, day: date) -> pl.LazyFrame:
    """The rows of one file that the dataset's time column places in `day`, columns added."""
    start, end = partition_bounds(day)
    rows = s3.scan_csv(source.key, schema=source_schema(dataset)).with_columns(
        event_time(source.unit)
    )
    if source.time_column == BANK_AVAILABLE_TIME:
        rows = rows.with_columns(bank_available_time(dataset, pl.col(BANK_EVENT_TIME)))
    time = pl.col(source.time_column)
    return rows.filter((time >= start) & (time < end))


def read_telemetry_day(raw: RawBank, dataset: str, day: date) -> pl.DataFrame:
    """Every row of `dataset` in `day`, from the neighbouring directories that exist."""
    parts = []
    for directory in (day - timedelta(days=1), day, day + timedelta(days=1)):
        if directory not in raw.directories:
            continue
        key = raw_bank_telemetry_key(directory, TELEMETRY_FILES[dataset])
        if not raw.s3.exists(key):
            raise SourceDataError(f"{key}: missing, while its directory {directory} exists")
        source = raw.source_file(key, dataset)
        _require_near_directory(source, directory)
        part = scan_day(raw.s3, source, dataset, day).collect()
        logger.info(
            "%s %s: %d of %d rows of %s",
            dataset,
            day,
            len(part),
            source.rows,
            key,
        )
        parts.append(part)
    if not parts:
        return pl.DataFrame(schema=get_spec(dataset).schema)
    return pl.concat(parts)


def read_labels_day(raw: RawBank, day: date) -> pl.DataFrame:
    source = raw.source_file(RAW_BANK_RECORD, LABELS)
    part = scan_day(raw.s3, source, LABELS, day).collect()
    logger.info(
        "%s %s: %d of %d rows of %s",
        LABELS,
        day,
        len(part),
        source.rows,
        source.key,
    )
    return part


def drop_exact_duplicates(df: pl.DataFrame, dataset: str, label: str) -> tuple[pl.DataFrame, int]:
    """Remove rows equal in every column; raise when different rows share a natural key."""
    key = list(get_spec(dataset).natural_key)
    unique = df.unique()
    n_removed = len(df) - len(unique)
    conflicting = unique.filter(unique.select(key).is_duplicated())
    if not conflicting.is_empty():
        examples = conflicting.select(key).unique().sort(key).head(3).rows()
        raise SourceDataError(
            f"{label}: {len(conflicting)} different rows share a natural key {tuple(key)}, "
            f"e.g. {examples}. Expected a repeated key to repeat the whole row"
        )
    logger.info(
        "%s: %d exact duplicate row(s) removed, %d rows left", label, n_removed, len(unique)
    )
    return unique, n_removed


def replace_partition(s3: S3Client, dataset: str, day: date, df: pl.DataFrame) -> None:
    """Delete what a prior run left, write, verify. The prior files come back on any failure."""
    spec = get_spec(dataset)
    prefix = spec.prefix(day)
    existing = s3.glob(spec.glob(day, BACKFILL_GLOB))
    with s3.backup_and_rollback(existing):
        if existing:
            logger.info(
                "%s %s: deleting %d file(s) of a prior run",
                dataset,
                day,
                len(existing),
            )
            s3.rm(existing)
        if not df.is_empty():
            s3.write_parquet(df, output_key(dataset, day), dataset=dataset)
            _verify_written(s3, dataset, day, expected_rows=len(df))
        s3.write_marker(success_marker(prefix))  # last: readers tell "empty" from "missing"


def output_key(dataset: str, day: date) -> str:
    return f"{get_spec(dataset).prefix(day)}/{OUTPUT_FILENAME}"


def _verify_written(s3: S3Client, dataset: str, day: date, *, expected_rows: int) -> None:
    """The file just written holds the rows built, inside its day, in order, none known early."""
    key = output_key(dataset, day)
    column = get_spec(dataset).time_column
    time, event = pl.col(column), pl.col(BANK_EVENT_TIME)
    start, end = partition_bounds(day)
    found = (
        s3.scan_parquet([key], dataset=dataset)
        .select(
            pl.len().alias("rows"),
            time.min().alias("first"),
            time.max().alias("last"),
            (time.diff() < 0).sum().alias("out_of_order"),
            (time < event).sum().alias("before_event"),
            (event < start).sum().alias("earlier_day"),
        )
        .collect()
        .row(named=True)  # one row: an aggregate; any other count raises
    )
    check_control_total(f"{dataset} rows {day}", expected_rows, found["rows"])
    if found["first"] < start or found["last"] >= end:
        raise DatasetContractError(
            f"{key}: {column} from {found['first']} to {found['last']}, "
            f"expected from {start} to before {end}"
        )
    if found["out_of_order"]:
        raise DatasetContractError(
            f"{key}: {found['out_of_order']} row(s) out of order on {column}. "
            "Expected the rows sorted by it"  # pragma: no mutate - error wording is not asserted
        )
    if found["before_event"]:
        raise DatasetContractError(
            f"{key}: {found['before_event']} row(s) available before their event time. "
            f"Expected {column} at or after {BANK_EVENT_TIME}"
        )
    logger.info(
        "%s: %d rows from %s to %s, %d of them with an event time in an earlier day",
        key,
        found["rows"],
        found["first"],
        found["last"],
        found["earlier_day"],
    )


def _log_unread_delays(df: pl.DataFrame, dataset: str, label: str) -> None:
    """Per log name, the rows of the partition and those whose delay could not be read."""
    unread = bank_unread_delay(dataset)
    if unread is None:
        return
    counts = (pl.len().alias("rows"), unread.sum().alias("unread"))
    per_name = df.group_by(LOG_NAME).agg(*counts).sort(LOG_NAME)
    for log_name, rows, n_unread in per_name.iter_rows():
        logger.info(
            "%s %s: %d rows, %d with an unreadable duration, kept at their event time",
            label,
            log_name,
            rows,
            n_unread,
        )


def normalize_day(raw: RawBank, dataset: str, day: date, *, dry_run: bool) -> DayCounts:
    """Build one partition from the raw copy, then replace it. Returns its counts."""
    label = f"{dataset} {day}"
    in_day = (
        read_labels_day(raw, day) if dataset == LABELS else read_telemetry_day(raw, dataset, day)
    )
    df, n_duplicates = drop_exact_duplicates(in_day, dataset, label)
    _log_unread_delays(df, dataset, label)
    counts = DayCounts(rows_in_day=len(in_day), duplicates=n_duplicates, rows_written=len(df))
    if dry_run:
        n_prior = len(raw.s3.glob(get_spec(dataset).glob(day, BACKFILL_GLOB)))
        logger.info(
            "%s: dry run, would delete %d file(s) and write %d rows",
            label,
            n_prior,
            len(df),
        )
        return counts
    with step_lock(STEP, f"{dataset}__{day.isoformat()}"):
        replace_partition(raw.s3, dataset, day, df)
    logger.info(
        "%s: partition replaced, %d rows written",
        label,
        len(df),
    )
    return counts


def run(  # noqa: PLR0913 - the options are keyword-only
    s3: S3Client,
    start: date,
    end: date,
    *,
    dry_run: bool,
    datasets: Sequence[str] = STEP_DATASETS,
) -> dict[str, DayCounts]:
    """Normalise every day of the range for each of `datasets`. Returns the totals per dataset."""
    raw = RawBank(s3)
    totals = {dataset: DayCounts(0, 0, 0) for dataset in datasets}
    for day in iter_days(start, end):
        for dataset, total in totals.items():
            counts = normalize_day(raw, dataset, day, dry_run=dry_run)
            totals[dataset] = DayCounts(
                total.rows_in_day + counts.rows_in_day,
                total.duplicates + counts.duplicates,
                total.rows_written + counts.rows_written,
            )
    for dataset, total in totals.items():
        logger.info(
            "%s %s to %s: %d rows in range, %d duplicates removed, %d rows written",
            dataset,
            start,
            end,
            total.rows_in_day,
            total.duplicates,
            total.rows_written,
        )
    return totals


def _date_range(args: argparse.Namespace) -> tuple[date, date]:
    # The default window ends yesterday: the frozen 2021 dataset has nothing there.
    if args.start_date is None:
        raise SystemExit(f"{STEP} needs --start-date and --end-date (the Bank days are in 2021-03)")
    # The dataset only sets the default window, and the dates are given: it is never read.
    return resolve_date_range(args, LABELS)  # pragma: no mutate - dataset unused here


def main(argv: list[str] | None = None) -> int:
    parser = build_step_parser(__doc__ or STEP)
    parser.add_argument(
        "--dataset",
        action="append",
        choices=STEP_DATASETS,
        help="Normalise only this dataset (repeatable); default: every one",
    )
    args = parser.parse_args(argv)
    start, end = _date_range(args)
    datasets = tuple(args.dataset or STEP_DATASETS)
    run(S3Client.from_config(get_config()), start, end, dry_run=args.dry_run, datasets=datasets)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
