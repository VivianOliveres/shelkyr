"""The path builder: every object-store key comes from here.

Keys are relative to the bucket; the IO door (`storage.s3_client.S3Client`) adds the bucket.
"""

from collections.abc import Iterator
from datetime import UTC, date, datetime, time, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

from config import get_config

Layer = Literal["bronze", "silver", "gold", "ml"]
LAYERS: tuple[Layer, ...] = ("bronze", "silver", "gold", "ml")

PARQUET_GLOB = "*.parquet"
BACKFILL_GLOB = "backfill_*.parquet"
SUCCESS_MARKER = "_SUCCESS"
# Outside every layer root, so no reader glob can ever pick a backup up as data.
BACKUP_ROOT = "_backup"

# The byte copy of the Bank dataset: not a layer, written once, read by the bronze step.
RAW_BANK_RECORD = "raw/Bank/record.csv"
RAW_BANK_TELEMETRY = "raw/Bank/telemetry"
_RAW_BANK_DIRECTORY = "%Y_%m_%d"


def partition_timezone() -> ZoneInfo:
    """The single timezone of every partition key. Timestamps inside the data stay UTC."""
    return ZoneInfo(get_config().partition_timezone)


def partition_date(moment: datetime) -> date:
    """The day partition an instant belongs to."""
    if moment.tzinfo is None:
        raise ValueError(f"Naive datetime {moment!r}: a partition date needs an aware instant")
    return moment.astimezone(partition_timezone()).date()


def partition_bounds(day: date) -> tuple[datetime, datetime]:
    """The instants, in UTC, where the partition `day` starts (included) and ends (excluded)."""
    zone = partition_timezone()
    start = datetime.combine(day, time(), tzinfo=zone)
    end = datetime.combine(day + timedelta(days=1), time(), tzinfo=zone)
    return start.astimezone(UTC), end.astimezone(UTC)


def raw_bank_directory_day(name: str) -> date:
    """The day a telemetry directory of the raw Bank copy is named after (`2021_03_04`)."""
    try:
        return datetime.strptime(name, _RAW_BANK_DIRECTORY).date()
    except ValueError as error:
        raise ValueError(f"Bank telemetry directory '{name}': expected YYYY_MM_DD") from error


def raw_bank_telemetry_key(directory: date, file: str) -> str:
    """`raw/Bank/telemetry/YYYY_MM_DD/<file>`, `file` being e.g. `metric/metric_app.csv`."""
    return f"{RAW_BANK_TELEMETRY}/{directory.strftime(_RAW_BANK_DIRECTORY)}/{file}"


def day_prefix(layer: Layer, root: str, day: date, hour: int | None = None) -> str:
    """`<layer>/<root>/year=YYYY/month=MM/day=DD[/hour=HH]`, without a trailing slash."""
    if layer not in LAYERS:
        raise ValueError(f"Unknown layer '{layer}'. Expected one of {LAYERS}")
    prefix = f"{layer}/{root}/year={day.year:04d}/month={day.month:02d}/day={day.day:02d}"
    if hour is None:
        return prefix
    if not 0 <= hour <= 23:
        raise ValueError(f"Invalid hour {hour}. Expected 0-23")
    return f"{prefix}/hour={hour:02d}"


def backfill_filename(source: str) -> str:
    """Deterministic, so a re-run overwrites; the prefix tells backfills from sink files."""
    return f"backfill_{source}.snappy.parquet"


def success_marker(prefix: str) -> str:
    return f"{prefix}/{SUCCESS_MARKER}"


def backup_key(key: str) -> str:
    return f"{BACKUP_ROOT}/{key}"


def iter_days(start: date, end: date) -> Iterator[date]:
    """Every day from `start` to `end`, both included."""
    if end < start:
        raise ValueError(f"End date {end} is before start date {start}")
    for offset in range((end - start).days + 1):
        yield start + timedelta(days=offset)
