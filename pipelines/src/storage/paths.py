"""The path builder: every object-store key comes from here.

Keys are relative to the bucket; the IO door (`storage.s3_client.S3Client`) adds the bucket.
"""

from collections.abc import Iterator
from datetime import date, datetime, timedelta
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


def partition_timezone() -> ZoneInfo:
    """The single timezone of every partition key. Timestamps inside the data stay UTC."""
    return ZoneInfo(get_config().partition_timezone)


def partition_date(moment: datetime) -> date:
    """The day partition an instant belongs to."""
    if moment.tzinfo is None:
        raise ValueError(f"Naive datetime {moment!r}: a partition date needs an aware instant")
    return moment.astimezone(partition_timezone()).date()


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
