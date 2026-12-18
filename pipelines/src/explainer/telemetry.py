"""The evidence reader of an explainer: the bronze telemetry of an interval of available time,
nothing after its end (`rca-evaluation`, rule 1: every number comes from a replay that could
not see the future).

`read_telemetry(s3, start, end)` reads the rows of three bronze datasets whose
`available_time` lies in `[start, end]`, both included: the container metrics of the
components of the closed list, the spans a rule or a family reads (`ml.rule_features.
span_filter`), the log lines of those components in the logs the families read
(`LOG_NAMES`). An explainer asked at a trigger reads with `end` its
`read_until`; nothing it computes can then hold a row available after it.

The partitions read are the days of the dataset (`scoring.day_roles.DAY_ROLES`) that the
interval reaches (`telemetry_days`): a day outside the dataset has no partition and gives no
row. Every partition is listed before any is read, so a missing one raises
`MissingPartitionError` first. Each partition is scanned lazily, with the interval, the
filter and the projection pushed down: one day of spans is several GB as CSV.

It reads neither the labels nor the exclusions: an explainer is a component under test
(`tests/unit/test_replayer_labels_guard.py`).
"""

from dataclasses import dataclass
from datetime import UTC, date, datetime

import polars as pl

from ml.rule_features import span_filter
from scoring.day_roles import DAY_ROLES
from scoring.root_cause import COMPONENTS
from storage.datasets import BANK_AVAILABLE_TIME, build_frame
from storage.paths import iter_days, partition_bounds, partition_date
from storage.s3_client import S3Client

TIME = pl.Datetime("ms", "UTC")
APACHE_ACCESS = "apache_access_log"
TOMCAT_ACCESS = "localhost_access_log"
GC = "gc"
CATALINA = ("catalina", "localhost")
MYSQL_SLOW = "slow"
MYSQL_ERROR = "error"
# The logs the evidence families read (`explainer.families`).
LOG_NAMES = (APACHE_ACCESS, TOMCAT_ACCESS, GC, *CATALINA, MYSQL_SLOW, MYSQL_ERROR)
CONTAINER = "bronze_bank_metric_container"
SPANS = "bronze_bank_trace_span"
LOGS = "bronze_bank_log_service"
# What each dataset gives: its filter, pushed down with the interval, and its columns.
READ: dict[str, tuple[pl.Expr, tuple[str, ...]]] = {
    CONTAINER: (
        pl.col("cmdb_id").is_in(COMPONENTS),
        ("cmdb_id", "kpi_name", "value", BANK_AVAILABLE_TIME),
    ),
    SPANS: (span_filter(), ("cmdb_id", "span_id", "parent_id", "duration", BANK_AVAILABLE_TIME)),
    LOGS: (
        pl.col("cmdb_id").is_in(COMPONENTS) & pl.col("log_name").is_in(LOG_NAMES),
        ("cmdb_id", "log_name", "value", BANK_AVAILABLE_TIME),
    ),
}


@dataclass(frozen=True)
class Telemetry:
    """The rows read in `[start, end]` of available time, per dataset, each in its order of
    partitions then of rows (bronze is sorted by available time). `start` is where what was
    read starts: never before the first partition read, for no reader to count the minutes of
    a day outside the dataset as quiet ones."""

    start: datetime
    end: datetime
    container: pl.DataFrame
    spans: pl.DataFrame
    logs: pl.DataFrame

    @property
    def window(self) -> tuple[datetime, datetime]:
        return self.start, self.end


def instant(moment: datetime) -> pl.Expr:
    """`moment` as a literal of the type of the times read (UTC, ms): an aware instant of
    another zone or unit is not compared with them otherwise."""
    return pl.lit(moment.astimezone(UTC)).cast(TIME)


def telemetry_days(start: datetime, end: datetime) -> list[date]:
    """The days of the dataset whose partition `[start, end]` reaches, in order."""
    days = iter_days(partition_date(start), partition_date(end))
    return [day for day in days if day in DAY_ROLES]


def in_interval(start: datetime, end: datetime) -> pl.Expr:
    """True on a row available in `[start, end]`, both included; the bounds in bronze's type,
    as Parquet statistics are compared without a cast."""
    return pl.col(BANK_AVAILABLE_TIME).is_between(instant(start), instant(end), closed="both")


def read_telemetry(s3: S3Client, start: datetime, end: datetime) -> Telemetry:
    """The telemetry available in `[start, end]` (the module docstring). Raises `ValueError`
    for an end before the start, `MissingPartitionError` for a day of the dataset without a
    partition, before anything is read."""
    if end < start:
        raise ValueError(f"Interval [{start}, {end}]: expected an end at or after the start")
    days = telemetry_days(start, end)
    covered = max(start, partition_bounds(days[0])[0]) if days else end
    keys = {dataset: s3.partition_keys(dataset, days) for dataset in READ}
    frames = {}
    for dataset, (keep, columns) in READ.items():
        parts = [
            s3.scan_parquet(keys[dataset][day], dataset=dataset)
            .filter(in_interval(start, end) & keep)
            .select(columns)
            .collect()
            for day in days
            if keys[dataset][day]
        ]
        empty = build_frame(dataset, []).select(columns)
        frames[dataset] = pl.concat([empty, *parts]) if parts else empty
    return Telemetry(covered, end, frames[CONTAINER], frames[SPANS], frames[LOGS])
