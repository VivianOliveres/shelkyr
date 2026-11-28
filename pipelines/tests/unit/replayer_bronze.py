"""Shared fixtures of the replayer tests: bronze rows of production shape, invented values."""

import logging
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from replayer.contract import SIGNALS
from replayer.window import ReplayWindow
from storage.datasets import build_frame, get_spec
from storage.paths import success_marker
from storage.s3_client import S3Client

# The repository root, found upward: mutmut runs the tests from a copy under pipelines/mutants/.
REPO = next(path for path in Path(__file__).resolve().parents if (path / "justfile").is_file())
SHANGHAI = ZoneInfo("Asia/Shanghai")
D04, D05 = date(2021, 3, 4), date(2021, 3, 5)


def at(day: int, hour: int, minute: int = 0, second: float = 0) -> datetime:
    """A UTC+8 wall time of March 2021, to the millisecond (`second` may be 59.999)."""
    return datetime(2021, 3, day, hour, minute, tzinfo=SHANGHAI) + timedelta(seconds=second)


def epoch_ms(moment: datetime) -> int:
    return int(moment.timestamp()) * 1000 + moment.microsecond // 1000


# Production shape, invented values: every column of the bronze dataset, its types.
def app(available: datetime, tc: str = "ServiceTest1") -> dict:
    event = available - timedelta(minutes=1)
    return {
        "timestamp": int(event.timestamp()),
        "rr": 100.0,
        "sr": 99.5,
        "cnt": 12,
        "mrt": 23.4,
        "tc": tc,
        "event_time": event,
        "available_time": available,
    }


def container(available: datetime, kpi: str = "OSLinux-CPU_CPU_CPUCpuUtil") -> dict:
    return {
        "timestamp": int(available.timestamp()),
        "cmdb_id": "Tomcat01",
        "kpi_name": kpi,
        "value": 12.5,
        "event_time": available,
        "available_time": available,
    }


def log(available: datetime, log_id: str) -> dict:
    return {
        "log_id": log_id,
        "timestamp": int(available.timestamp()),
        "cmdb_id": "Tomcat01",
        "log_name": "gc",
        "value": '10.0.0.1 - - "GET /index, with comma" 200',
        "event_time": available,
        "available_time": available,
    }


def span(available: datetime, span_id: str, duration: int = 87) -> dict:
    event = available - timedelta(milliseconds=duration)
    return {
        "timestamp": epoch_ms(event),
        "cmdb_id": "Tomcat01",
        "parent_id": "parent-1",
        "span_id": span_id,
        "trace_id": "trace-1",
        "duration": duration,
        "event_time": event,
        "available_time": available,
    }


def write_bronze(s3: S3Client, signal: str, day: date, rows: list[dict]) -> None:
    dataset = SIGNALS[signal]
    prefix = get_spec(dataset).prefix(day)
    if rows:
        s3.write_parquet(build_frame(dataset, rows), f"{prefix}/part.parquet", dataset=dataset)
    s3.write_marker(success_marker(prefix))


def write_window(s3: S3Client) -> S3Client:
    """Two days around midnight UTC+8; ties on available time inside and across signals."""
    tie = at(4, 23, 59, 30)
    write_bronze(s3, "metric_app", D04, [app(tie, "ServiceTest2"), app(tie, "ServiceTest1")])
    write_bronze(s3, "metric_container", D04, [container(tie), container(at(4, 23, 58))])
    write_bronze(s3, "log_service", D04, [log(tie, "log-b"), log(at(4, 23, 59, 59.999), "log-a")])
    write_bronze(s3, "trace_span", D04, [span(tie, "span-b"), span(tie, "span-a")])
    write_bronze(s3, "metric_app", D05, [app(at(5, 0))])
    write_bronze(s3, "metric_container", D05, [])
    write_bronze(s3, "log_service", D05, [log(at(5, 0, 0, 30), "log-c")])
    write_bronze(s3, "trace_span", D05, [span(at(5, 0, 1), "span-c")])
    return s3


def fixture_window() -> ReplayWindow:
    """The window of `write_window` (built on call: a window built at import would turn a
    broken ReplayWindow into a test collection error)."""
    return ReplayWindow(at(4, 23, 58), at(5, 0, 1))


# The fixture's rows in `fixture_window()`, per signal: the end excludes the span at 00:01.
WINDOW_COUNTS = {"metric_app": 3, "metric_container": 2, "log_service": 3, "trace_span": 2}


class RealClockForbidden:
    """Stands for the `time` module where no test may wait: a mutant that falls back to the
    real clock fails at once instead of sleeping until mutmut's timeout."""

    def monotonic(self) -> float:
        raise AssertionError("the real clock was used")

    def sleep(self, seconds: float) -> None:
        raise AssertionError(f"a real sleep of {seconds}s was attempted")


class InstantClock:
    """Stands for the `time` module: a sleep moves the clock at once."""

    def __init__(self, now: float = 50.0) -> None:
        self.now = now
        self.slept = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept += seconds
        self.now += seconds


def capture(monkeypatch: pytest.MonkeyPatch, logger: logging.Logger) -> list[str]:
    """The messages `logger` emits from now on, whatever the root logger's configuration
    (under pytest the root logger is not at INFO, and a logger caches what it filters)."""
    records: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: records.append(record.getMessage())  # type: ignore[method-assign]
    monkeypatch.setattr(logger, "handlers", [*logger.handlers, handler])
    monkeypatch.setattr(logger, "isEnabledFor", lambda level: True)
    return records
