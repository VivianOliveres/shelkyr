"""Shared fixtures of the episode evidence tests: business KPI rows of production shape (one
row per service per minute with traffic, every bronze column), invented values."""

from datetime import date, timedelta

import polars as pl
from replayer_bronze import at, write_bronze

from storage.datasets import build_frame
from storage.s3_client import S3Client

ONE = timedelta(minutes=1)
SERVICES = [f"ServiceTest{k}" for k in range(1, 12)]
HEALTHY = {"sr": 100.0, "mrt": 100.0, "cnt": 40}
DOWN = {"sr": 0.0, "mrt": 60_000.0, "cnt": 3}
APP = "bronze_bank_metric_app"
D09, D10 = date(2021, 3, 9), date(2021, 3, 10)


def app_rows(moment, values: dict = HEALTHY, failing: int = 0, down: dict = DOWN) -> list[dict]:
    """Every service's row of the minute `moment`, the first `failing` with `down`."""
    return [
        {
            "timestamp": int(moment.timestamp()),
            "rr": 100.0,
            **(down if k < failing else values),
            "tc": service,
            "event_time": moment,
            "available_time": moment + ONE,
        }
        for k, service in enumerate(SERVICES)
    ]


def app_frame(rows: list[dict]) -> pl.DataFrame:
    return build_frame(APP, rows)


def minutes(start, count: int, failing_by_minute: dict[int, int] | None = None) -> list[dict]:
    """`count` minutes from `start`, every service present; minute k has the given count of
    services down."""
    failing_by_minute = failing_by_minute or {}
    rows = []
    for k in range(count):
        rows += app_rows(start + k * ONE, failing=failing_by_minute.get(k, 0))
    return rows


def write_night(s3: S3Client) -> None:
    """03-09 as the dataset has it: rows from 23:59 on 03-08, every service down until 00:04,
    then healthy until 01:00; the telemetry partitions present and empty; 03-10 empty."""
    rows = minutes(at(8, 23, 59), 62, dict.fromkeys(range(6), 11))
    write_bronze(s3, "metric_app", D09, rows)
    for signal in ("metric_container", "log_service", "trace_span"):
        write_bronze(s3, signal, D09, [])
    write_bronze(s3, "metric_app", D10, [])
