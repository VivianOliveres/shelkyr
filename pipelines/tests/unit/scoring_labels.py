"""Shared fixtures of the scoring tests: rows of the labels dataset of production shape (the
columns of `record.csv` plus `event_time`), invented incidents."""

from datetime import UTC, date, datetime

from replayer_bronze import SHANGHAI

from scoring.labels import LABELS
from storage.datasets import build_frame, get_spec
from storage.paths import success_marker
from storage.s3_client import S3Client

D11, D12, D13 = date(2021, 3, 11), date(2021, 3, 12), date(2021, 3, 13)


def label(moment: datetime, component: str, reason: str) -> dict:
    """One row of the labels dataset, as normalize_bank writes it: `timestamp` the float of
    the file, `datetime` the UTC+8 wall time as written, `event_time` the same instant."""
    return {
        "level": "pod",
        "component": component,
        "timestamp": float(moment.timestamp()),
        "datetime": moment.astimezone(SHANGHAI).strftime("%Y-%m-%d %H:%M:%S"),
        "reason": reason,
        "event_time": moment.astimezone(UTC),
    }


def write_labels(s3: S3Client, day: date, rows: list[dict]) -> None:
    """One day partition with its success marker: no row is a day without incident."""
    prefix = get_spec(LABELS).prefix(day)
    if rows:
        s3.write_parquet(build_frame(LABELS, rows), f"{prefix}/part.parquet", dataset=LABELS)
    s3.write_marker(success_marker(prefix))
