"""The dataset registry: one `DatasetSpec` per dataset, the single source of its contract.

A projection change updates the spec in the same commit as the code that writes it.
"""

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from enum import StrEnum

import polars as pl
from polars._typing import PolarsDataType

from storage.paths import LAYERS, PARQUET_GLOB, Layer, day_prefix, partition_date


class DatasetContractError(ValueError):
    """A frame, or a spec, does not honour the registered contract."""


class TimeSemantics(StrEnum):
    """Which clock assigns a row to its partition."""

    EVENT_TIME = "event_time"  # when it happened at the source: late rows land in past days
    INGESTION_TIME = "ingestion_time"  # when we received it: a partition never changes later


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    layer: Layer
    root: str  # directory under the layer; one dataset per partition prefix
    schema: pl.Schema
    natural_key: tuple[str, ...]
    required: tuple[str, ...]  # columns that never hold a null
    time_semantics: TimeSemantics
    time_column: str
    reprocess_days: int  # days before the newest one that a scheduled run rewrites (late rows)
    # Row order of a written file. Empty means the natural key; any other value must hold
    # every natural-key column, so the order is total and a re-run writes the same file.
    sort_key: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.sort_key:
            object.__setattr__(self, "sort_key", self.natural_key)

    def prefix(self, day: date, hour: int | None = None) -> str:
        return day_prefix(self.layer, self.root, day, hour)

    def glob(self, day: date, pattern: str = PARQUET_GLOB) -> str:
        return f"{self.prefix(day)}/{pattern}"


# The columns bronze adds to a Bank file: the source `timestamp` as a UTC instant, and for
# telemetry the instant a consumer could first have known the row. Both at one type.
BANK_EVENT_TIME = "event_time"
BANK_AVAILABLE_TIME = "available_time"
BANK_EVENT_TIME_TYPE = pl.Datetime("ms", "UTC")


BANK_LOG_SERVICE = "bronze_bank_log_service"
# The `log_name` of the Apache access-log lines of `bronze_bank_log_service`.
APACHE_ACCESS_LOG = "apache_access_log"
# A line ends with its request's duration in microseconds, then in whole seconds: the second
# number is the first divided by 10^6 on every line of the train days.
_APACHE_DURATION = r" (\d+) \d+$"
# Longer is a clock artefact, not a request: the train days stop at 60.3 s, a 60 s timeout.
APACHE_DURATION_LIMIT = timedelta(minutes=10)
_MICROSECONDS_PER_MS = 1000
MILLISECOND = timedelta(milliseconds=1)


def _apache_duration_ms() -> pl.Expr:
    """The duration an Apache access-log line states, in milliseconds rounded up.

    Null on any other log line, and on an Apache line whose duration cannot be read, is
    negative or is above `APACHE_DURATION_LIMIT`.
    """
    limit_us = APACHE_DURATION_LIMIT // timedelta(microseconds=1)
    # Not strict: a number beyond 64 bits is unreadable, not a failure of the step.
    micros = pl.col("value").str.extract(_APACHE_DURATION).cast(pl.Int64, strict=False)
    readable = (pl.col("log_name") == APACHE_ACCESS_LOG) & (micros <= limit_us)
    # Rounded up: the part below the millisecond never makes a line known early.
    return pl.when(readable).then((micros + _MICROSECONDS_PER_MS - 1) // _MICROSECONDS_PER_MS)


BANK_TRACE_SPAN = "bronze_bank_trace_span"
# The components whose spans the dataset holds (`docs/bank-dataset.md`; an integration test
# holds it equal to the emitters of bronze).
BANK_SPAN_EMITTERS = frozenset(
    {
        *(f"IG0{n}" for n in (1, 2)),
        *(f"MG0{n}" for n in (1, 2)),
        *(f"Tomcat0{n}" for n in (1, 2, 3, 4)),
        *(f"docker{host}" for host in ("A1", "A2", "B1", "B2")),
    }
)


@dataclass(frozen=True)
class SpanClockOffset:
    """The spans of `component` stamped before `until` (its own clock) are available
    `offset` later than their end: that clock ran behind the rest of the stream."""

    component: str
    until: datetime
    offset: timedelta


# Decision of 2026-12-16 (`.claude/decisions/storage-layout.md`, "keyed by component and
# stamped interval"): the docker hosts stamped their spans 318 to 325 s behind every other
# component, drifting 0.19 s an hour, from the first span of the dataset until the clock
# change of 2021-03-05 10:52:20 UTC+8. 325 s is the largest hourly median against MG01,
# rounded up: a corrected span is late by up to 6.7 s, never early.
_DOCKER_CLOCK_CHANGE = datetime(2021, 3, 5, 2, 52, 20, tzinfo=UTC)
SPAN_CLOCK_OFFSETS: tuple[SpanClockOffset, ...] = tuple(
    SpanClockOffset(host, _DOCKER_CLOCK_CHANGE, timedelta(seconds=325))
    for host in ("dockerA1", "dockerA2", "dockerB1", "dockerB2")
)


def span_clock_offset_problems(
    offsets: Sequence[SpanClockOffset], days: Collection[date]
) -> list[str]:
    """Every entry of `offsets` that names no span emitter, ends outside `days` (partition
    days) or is not positive: a typo would otherwise correct nothing, silently."""
    problems = []
    for entry in offsets:
        end_day = partition_date(entry.until)
        checks = {
            "not a component that emits spans": entry.component not in BANK_SPAN_EMITTERS,
            f"interval ends on {end_day}, not a dataset day": end_day not in days,
            f"offset {entry.offset}, expected a positive duration": entry.offset <= timedelta(0),
        }
        problems += [f"{entry.component}: {problem}" for problem, bad in checks.items() if bad]
    return problems


def _span_clock_offset(event: pl.Expr) -> pl.Expr:
    """The clock offset of each span, from its emitter and its stamped event time `event`."""
    offset_ms = pl.lit(0)
    for entry in SPAN_CLOCK_OFFSETS:
        listed = (pl.col("cmdb_id") == entry.component) & (event < entry.until)
        offset_ms = pl.when(listed).then(entry.offset // MILLISECOND).otherwise(offset_ms)
    return pl.duration(milliseconds=offset_ms)


def bank_availability_delay(dataset: str) -> pl.Expr | None:
    """How long after its event time a row of `dataset` becomes available; None: no such time.

    The one definition of the rules (`.claude/decisions/storage-layout.md`, 2026-11-27 and
    2026-12-16). A span is known when it ends; a business KPI row describes a minute,
    assumed to start at its timestamp: at worst it is seen a minute late, never early. An
    Apache access-log line is stamped with its request's start and written at its end; a
    line whose duration cannot be read keeps its event time (`bank_unread_delay`). Every
    other log line and container metric is known at its event time. The labels have none.
    A span of a clock that ran behind also waits its clock offset (`SPAN_CLOCK_OFFSETS`),
    which `bank_available_time` adds: it depends on the event time, this delay does not.
    """
    # Added to an instant, a duration takes the instant's unit: no `time_unit` is needed.
    zero = pl.duration()
    delays = {
        "bronze_bank_metric_app": pl.duration(minutes=1),
        "bronze_bank_metric_container": zero,
        BANK_LOG_SERVICE: pl.duration(milliseconds=_apache_duration_ms().fill_null(0)),
        BANK_TRACE_SPAN: pl.duration(milliseconds=pl.col("duration")),
    }
    return delays.get(dataset)


def bank_unread_delay(dataset: str) -> pl.Expr | None:
    """True on a row whose delay is read from its line and cannot be: it keeps its event time.

    None for a dataset whose delay is never read from a line.
    """
    if dataset != BANK_LOG_SERVICE:
        return None
    return (pl.col("log_name") == APACHE_ACCESS_LOG) & _apache_duration_ms().is_null()


def bank_available_time(dataset: str, event: pl.Expr) -> pl.Expr:
    """The `available_time` of each row of `dataset`, from its event time `event`.

    A span also waits the clock offset of its emitter (`SPAN_CLOCK_OFFSETS`), zero unless
    listed. It is kept out of `bank_availability_delay`, which is checked non-negative row
    by row: a negative duration still fails, offset or not.
    """
    delay = bank_availability_delay(dataset)
    if delay is None:
        raise DatasetContractError(
            f"{dataset}: no availability time. Expected a telemetry dataset of bronze/Bank/"
        )
    if dataset == BANK_TRACE_SPAN:
        delay = delay + _span_clock_offset(event)
    return (event + delay).alias(BANK_AVAILABLE_TIME)


def _bank_spec(
    name: str, root: str, source: dict[str, PolarsDataType], key: tuple[str, ...]
) -> DatasetSpec:
    """A Bank file in bronze: its source columns as read, plus `event_time`, nothing null.

    A dataset with an availability rule also gets `available_time`, which places its rows
    in partitions and orders them: the order of the replayed stream.
    """
    added = {BANK_EVENT_TIME: BANK_EVENT_TIME_TYPE}
    time_column = BANK_EVENT_TIME
    if bank_availability_delay(name) is not None:
        added[BANK_AVAILABLE_TIME] = BANK_EVENT_TIME_TYPE
        time_column = BANK_AVAILABLE_TIME
    schema = pl.Schema({**source, **added})
    return DatasetSpec(
        name=name,
        layer="bronze",
        root=root,
        schema=schema,
        natural_key=key,
        required=tuple(schema),
        time_semantics=TimeSemantics.EVENT_TIME,
        time_column=time_column,
        # A source directory holds rows of the day before its own.
        reprocess_days=1,
        # The key breaks ties deterministically.
        sort_key=(time_column, *key),
    )


_BANK_SPECS = (
    _bank_spec(
        "bronze_bank_metric_app",
        "Bank/metric_app",
        {
            "timestamp": pl.Int64,
            "rr": pl.Float64,
            "sr": pl.Float64,
            "cnt": pl.Int64,
            "mrt": pl.Float64,
            "tc": pl.String,
        },
        ("timestamp", "tc"),
    ),
    _bank_spec(
        "bronze_bank_metric_container",
        "Bank/metric_container",
        {"timestamp": pl.Int64, "cmdb_id": pl.String, "kpi_name": pl.String, "value": pl.Float64},
        ("timestamp", "cmdb_id", "kpi_name"),
    ),
    _bank_spec(
        BANK_LOG_SERVICE,
        "Bank/log_service",
        {
            "log_id": pl.String,
            "timestamp": pl.Int64,
            "cmdb_id": pl.String,
            "log_name": pl.String,
            "value": pl.String,
        },
        ("log_id",),
    ),
    _bank_spec(
        BANK_TRACE_SPAN,
        "Bank/trace_span",
        {
            "timestamp": pl.Int64,
            "cmdb_id": pl.String,
            "parent_id": pl.String,
            "span_id": pl.String,
            "trace_id": pl.String,
            "duration": pl.Int64,
        },
        ("span_id",),
    ),
    # The labels: outside `Bank/`, the prefix the replayer reads. `timestamp` stays the float
    # the file holds (`1614841020.0`); `datetime` is UTC+8 wall time, kept as written.
    _bank_spec(
        "bronze_labels_bank_incident",
        "labels/Bank/incident",
        {
            "level": pl.String,
            "component": pl.String,
            "timestamp": pl.Float64,
            "datetime": pl.String,
            "reason": pl.String,
        },
        ("timestamp", "component"),
    ),
)

DATASETS: dict[str, DatasetSpec] = {
    "bronze_items": DatasetSpec(
        name="bronze_items",
        layer="bronze",
        root="items",
        schema=pl.Schema(
            {
                "id": pl.String,
                "title": pl.String,
                "amount": pl.Float64,
                "created_utc": pl.Int64,
                "source": pl.String,
                "ingested_at": pl.Datetime("us", "UTC"),
            }
        ),
        natural_key=("id",),
        required=("id", "amount", "created_utc", "source"),
        time_semantics=TimeSemantics.EVENT_TIME,
        time_column="created_utc",
        reprocess_days=3,
    ),
    **{spec.name: spec for spec in _BANK_SPECS},
}

SCHEMAS: dict[str, pl.Schema] = {name: spec.schema for name, spec in DATASETS.items()}


def get_spec(dataset: str) -> DatasetSpec:
    if dataset not in DATASETS:
        raise DatasetContractError(
            f"Unknown dataset '{dataset}'. Registered: {sorted(DATASETS)}. "
            "Register it in storage/datasets.py before reading or writing it"
        )
    return DATASETS[dataset]


def build_frame(dataset: str, rows: list[dict]) -> pl.DataFrame:
    """Rows -> frame with the registered schema. Never infers a type from the rows."""
    schema = get_spec(dataset).schema
    # `schema=` silently drops keys it does not know: refuse them instead of losing a field.
    unknown = sorted({key for row in rows for key in row} - set(schema))
    if unknown:
        raise DatasetContractError(
            f"{dataset}: rows carry unregistered column(s) {unknown}. "
            "A new column is a registry change in the same commit"
        )
    return pl.DataFrame(rows, schema=schema)


def validate_frame(dataset: str, df: pl.DataFrame) -> None:
    """Raise unless `df` matches the contract: schema, required non-null, key unique."""
    spec = get_spec(dataset)
    if df.schema != spec.schema:
        raise DatasetContractError(
            f"{dataset}: schema mismatch. Got {dict(df.schema)}, registered {dict(spec.schema)}"
        )
    null_counts = {col: df[col].null_count() for col in spec.required}
    with_nulls = {col: count for col, count in null_counts.items() if count}
    if with_nulls:
        raise DatasetContractError(f"{dataset}: nulls in required column(s) {with_nulls}")
    n_duplicated = len(df) - df.select(spec.natural_key).n_unique()
    if n_duplicated:
        raise DatasetContractError(
            f"{dataset}: {n_duplicated} duplicate row(s) on natural key {spec.natural_key}"
        )


def _spec_problems(key: str, spec: DatasetSpec) -> list[str]:
    checks = {
        f"registered under '{key}' but named '{spec.name}'": spec.name != key,
        f"unknown layer '{spec.layer}'": spec.layer not in LAYERS,
        "empty root": not spec.root,
        "empty schema": not spec.schema,
        "empty natural key": not spec.natural_key,
        "natural key not in schema": not set(spec.natural_key) <= set(spec.schema),
        "required column not in schema": not set(spec.required) <= set(spec.schema),
        "natural key not required": not set(spec.natural_key) <= set(spec.required),
        "time column not in schema": spec.time_column not in spec.schema,
        "sort key not in schema": not set(spec.sort_key) <= set(spec.schema),
        "sort key does not hold the natural key": not set(spec.natural_key) <= set(spec.sort_key),
        "negative reprocess_days": spec.reprocess_days < 0,
        # A fixed past would make the lateness window meaningless.
        "ingestion-time dataset with a reprocessing window": (
            spec.time_semantics is TimeSemantics.INGESTION_TIME and spec.reprocess_days > 0
        ),
    }
    return [f"{key}: {problem}" for problem, is_broken in checks.items() if is_broken]


def registry_problems(datasets: dict[str, DatasetSpec]) -> list[str]:
    """Every incomplete or inconsistent spec, plus prefixes shared by two datasets."""
    problems = [p for key, spec in datasets.items() for p in _spec_problems(key, spec)]
    locations = [(spec.layer, spec.root) for spec in datasets.values()]
    shared = sorted({loc for loc in locations if locations.count(loc) > 1})
    return problems + [f"{layer}/{root}: prefix shared by two datasets" for layer, root in shared]
