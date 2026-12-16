"""Bronze `log_service` as `normalize_bank` wrote it: every raw line exactly once, and on a
train day each Apache access-log line available at its timestamp plus the duration it states.
Bronze `trace_span` of the days the docker clock ran behind: every span available at its end
plus the offset of its emitter's clock, and the registered span emitters are bronze's.

Needs `just up`, the raw copy and bronze `log_service` (`normalize_bank`), and the environment
of `infra-local/.env` (`just test-integration` loads it). Reads only, one file at a time; the
eval days are only counted. No log line is printed: a failure names log ids and counts.
"""

import math
from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest
from replayer_stack import checked_config

from scoring.day_roles import require_train_days
from steps.normalize_bank import TELEMETRY_FILES, RawBank
from storage.datasets import (
    APACHE_ACCESS_LOG,
    APACHE_DURATION_LIMIT,
    BANK_SPAN_EMITTERS,
    get_spec,
)
from storage.paths import iter_days, raw_bank_telemetry_key
from storage.s3_client import S3Client

pytestmark = pytest.mark.integration

LOG = "bronze_bank_log_service"
# Every instant of the dataset, its spans and lines included, falls in March 2021.
MARCH = (date(2021, 3, 1), date(2021, 3, 31))
TRAIN_DAY = date(2021, 3, 6)
SAMPLE = 2000


def _counts(frame: pl.LazyFrame) -> pl.LazyFrame:
    """Per log name: the rows, the distinct log ids, and a checksum of the log ids."""
    checksum = (pl.col("log_id").hash(seed=0) % 2**32).cast(pl.Int64).sum()
    return frame.group_by("log_name").agg(
        pl.len().alias("rows"), pl.col("log_id").n_unique().alias("ids"), checksum.alias("sum")
    )


def _total(parts: list[pl.DataFrame]) -> dict[str, tuple[int, int, int]]:
    summed = pl.concat(parts).group_by("log_name").agg(pl.all().sum()).sort("log_name")
    return {name: (rows, ids, total) for name, rows, ids, total in summed.iter_rows()}


def test_bronze_log_service_holds_every_raw_line_once_per_log_name():
    s3 = S3Client.from_config(checked_config())
    raw = RawBank(s3)
    schema = {"log_id": pl.String, "timestamp": pl.Int64, "cmdb_id": pl.String}
    schema |= {"log_name": pl.String, "value": pl.String}
    raw_parts = [
        _counts(
            s3.scan_csv(
                raw_bank_telemetry_key(d, TELEMETRY_FILES[LOG]), schema=pl.Schema(schema)
            ).select("log_id", "log_name")
        ).collect()
        for d in raw.directories
    ]
    spec = get_spec(LOG)
    keys = [key for day in iter_days(*MARCH) for key in s3.glob(spec.glob(day))]
    bronze_parts = [
        _counts(s3.scan_parquet([key], dataset=LOG).select("log_id", "log_name")).collect()
        for key in keys
    ]

    source, bronze = _total(raw_parts), _total(bronze_parts)

    assert all(rows == ids for rows, ids, _ in source.values()), source  # no key repeats
    assert bronze == source


def _stated_delay(line: str) -> timedelta | None:
    """The delay an Apache line states, parsed apart from the rule: its last two integers,
    microseconds then whole seconds. None where the rule must keep the event time."""
    *_, micros, seconds = line.rsplit(" ", 2)
    if not (micros.isdigit() and seconds.isdigit()):
        return None
    if int(micros) > APACHE_DURATION_LIMIT // timedelta(microseconds=1):
        return None
    assert int(seconds) == int(micros) // 10**6  # microseconds, then seconds
    return timedelta(milliseconds=math.ceil(int(micros) / 1000))


def test_apache_lines_of_a_train_day_are_available_after_their_stated_duration_in_order():
    s3 = S3Client.from_config(checked_config())
    require_train_days([TRAIN_DAY])
    (key,) = s3.glob(get_spec(LOG).glob(TRAIN_DAY))
    apache = (
        s3.scan_parquet([key], dataset=LOG)
        .filter(pl.col("log_name") == APACHE_ACCESS_LOG)
        .select("log_id", "timestamp", "value", "event_time", "available_time")
        .collect()
    )
    event = pl.from_epoch("timestamp", time_unit="s").dt.replace_time_zone("UTC")

    found = apache.select(
        pl.len().alias("rows"),
        (pl.col("available_time").diff() < timedelta(0)).sum().alias("out_of_order"),
        (pl.col("event_time") != event.dt.cast_time_unit("ms")).sum().alias("event_moved"),
        (pl.col("available_time") > pl.col("event_time")).sum().alias("delayed"),
    ).row(0, named=True)

    assert found["rows"] > SAMPLE
    assert (found["out_of_order"], found["event_moved"]) == (0, 0)
    assert found["delayed"] > found["rows"] // 2
    sample = apache.sample(SAMPLE, seed=0).select("log_id", "value", "event_time", "available_time")
    wrong = []
    for log_id, line, event_time, available_time in sample.iter_rows():
        expected = _stated_delay(line) or timedelta(0)
        if available_time - event_time != expected:
            wrong.append((log_id, available_time - event_time, expected))
    assert wrong == []


SPAN = "bronze_bank_trace_span"
# The spec (decision of 2026-12-16), written apart from the table it checks: the docker hosts
# stamped 318 to 325 s behind the others until 2021-03-05 10:52:20 UTC+8.
DOCKER_CLOCK_CHANGE = datetime(2021, 3, 5, 2, 52, 20, tzinfo=UTC)
DOCKER_OFFSET_MS = 325_000
# The partitions holding docker spans stamped before the change: the evening before the first
# directory (no role), then two train days.
SKEWED_PARTITIONS = [date(2021, 3, 3), *require_train_days([date(2021, 3, 4), date(2021, 3, 5)])]


def _span_check(s3: S3Client, day: date) -> dict[str, int]:
    """Counts over one partition: rows, docker rows delayed, rows whose available time is not
    their start plus duration plus the spec offset, rows out of order, event times moved."""
    docker_skewed = pl.col("cmdb_id").str.starts_with("docker") & (
        pl.col("event_time") < DOCKER_CLOCK_CHANGE
    )
    offset_ms = pl.when(docker_skewed).then(DOCKER_OFFSET_MS).otherwise(0)
    expected = pl.col("event_time") + pl.duration(milliseconds=pl.col("duration") + offset_ms)
    event = pl.from_epoch("timestamp", time_unit="ms").dt.replace_time_zone("UTC")
    keys = s3.partition_keys(SPAN, [day])[day]
    if not keys:  # a day the step left empty: its success marker and no file
        return {"rows": 0, "delayed": 0, "wrong": 0, "out_of_order": 0, "event_moved": 0}
    return (
        s3.scan_parquet(keys, dataset=SPAN)
        .select(
            pl.len().alias("rows"),
            docker_skewed.sum().alias("delayed"),
            (pl.col("available_time") != expected).sum().alias("wrong"),
            (pl.col("available_time").diff() < timedelta(0)).sum().alias("out_of_order"),
            (pl.col("event_time") != event).sum().alias("event_moved"),
        )
        .collect()
        .row(0, named=True)
    )


def test_spans_of_the_skewed_days_are_available_at_their_end_plus_the_docker_clock_offset():
    s3 = S3Client.from_config(checked_config())

    found = {day: _span_check(s3, day) for day in SKEWED_PARTITIONS}

    problems = {day: (c["wrong"], c["out_of_order"], c["event_moved"]) for day, c in found.items()}
    assert problems == dict.fromkeys(SKEWED_PARTITIONS, (0, 0, 0)), found
    # 03-03 held 16 docker spans, all now on 03-04; the two days hold millions of delayed ones
    assert found[date(2021, 3, 3)]["rows"] == 0, found
    assert all(found[day]["delayed"] > 100_000 for day in SKEWED_PARTITIONS[1:]), found


def test_bronze_span_emitters_of_a_train_day_are_the_registered_ones():
    s3 = S3Client.from_config(checked_config())
    (day,) = require_train_days([date(2021, 3, 6)])
    keys = s3.partition_keys(SPAN, [day])[day]

    emitters = s3.scan_parquet(keys, dataset=SPAN).select(pl.col("cmdb_id").unique()).collect()

    assert set(emitters["cmdb_id"]) == BANK_SPAN_EMITTERS
