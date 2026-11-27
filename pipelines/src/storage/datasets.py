"""The dataset registry: one `DatasetSpec` per dataset, the single source of its contract.

A projection change updates the spec in the same commit as the code that writes it.
"""

from dataclasses import dataclass
from datetime import date
from enum import StrEnum

import polars as pl

from storage.paths import LAYERS, PARQUET_GLOB, Layer, day_prefix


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

    def prefix(self, day: date, hour: int | None = None) -> str:
        return day_prefix(self.layer, self.root, day, hour)

    def glob(self, day: date, pattern: str = PARQUET_GLOB) -> str:
        return f"{self.prefix(day)}/{pattern}"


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
