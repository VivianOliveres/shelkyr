import dataclasses
from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from storage.datasets import (
    DATASETS,
    SCHEMAS,
    DatasetContractError,
    DatasetSpec,
    TimeSemantics,
    _bank_spec,
    bank_availability_delay,
    bank_available_time,
    build_frame,
    get_spec,
    registry_problems,
    validate_frame,
)

SPEC = DATASETS["bronze_items"]


def row(item_id: str, **overrides) -> dict:
    """Invented values, production shape."""
    base = {
        "id": item_id,
        "title": f"Item {item_id}",
        "amount": 10.0,
        "created_utc": 1_772_366_400,
        "source": "items",
        "ingested_at": datetime(2026, 3, 1, 12, 0, tzinfo=UTC),
    }
    return {**base, **overrides}


def test_registry_problems_on_shipped_registry_is_empty():
    assert registry_problems(DATASETS) == []


INGESTION = TimeSemantics.INGESTION_TIME


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"name": "other"}, ["registered under 'bronze_items' but named 'other'"]),
        ({"layer": "lake"}, ["unknown layer 'lake'"]),
        ({"root": ""}, ["empty root"]),
        ({"natural_key": ()}, ["empty natural key"]),
        (
            {"natural_key": ("nope",)},
            [
                "natural key not in schema",
                "natural key not required",
                "sort key does not hold the natural key",
            ],
        ),
        ({"required": ("amount",)}, ["natural key not required"]),
        ({"required": ("id", "nope")}, ["required column not in schema"]),
        ({"time_column": "nope"}, ["time column not in schema"]),
        ({"reprocess_days": -1}, ["negative reprocess_days"]),
        (
            {"time_semantics": INGESTION, "reprocess_days": 1},
            ["ingestion-time dataset with a reprocessing window"],
        ),
        (
            {"schema": pl.Schema()},
            [
                "empty schema",
                "natural key not in schema",
                "required column not in schema",
                "time column not in schema",
                "sort key not in schema",
            ],
        ),
        ({"sort_key": ("id", "nope")}, ["sort key not in schema"]),
        ({"sort_key": ("created_utc",)}, ["sort key does not hold the natural key"]),
    ],
)
def test_registry_problems_with_incomplete_spec_names_exactly_its_problems(change, expected):
    broken = dataclasses.replace(SPEC, **change)

    problems = registry_problems({"bronze_items": broken})

    assert problems == [f"bronze_items: {problem}" for problem in expected]


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"reprocess_days": 0}, id="event time, no reprocessing window"),
        pytest.param(
            {"time_semantics": INGESTION, "reprocess_days": 0}, id="ingestion time, no window"
        ),
        pytest.param(
            {"natural_key": tuple(SPEC.schema), "required": tuple(SPEC.schema), "sort_key": ()},
            id="natural key on every column, every column required",
        ),
    ],
)
def test_registry_problems_with_spec_on_a_limit_of_its_contract_is_empty(change):
    spec = dataclasses.replace(SPEC, **change)

    assert registry_problems({"bronze_items": spec}) == []


def test_registry_problems_with_two_datasets_on_one_prefix_reports_it():
    twin = dataclasses.replace(SPEC, name="bronze_twin")

    problems = registry_problems({"bronze_items": SPEC, "bronze_twin": twin})

    assert problems == ["bronze/items: prefix shared by two datasets"]


def test_spec_glob_for_day_names_parquet_files_of_its_prefix():
    assert SPEC.glob(date(2026, 3, 1)) == "bronze/items/year=2026/month=03/day=01/*.parquet"


def test_get_spec_with_unknown_dataset_raises():
    with pytest.raises(DatasetContractError, match="Unknown dataset 'nope'"):
        get_spec("nope")


def test_build_frame_with_optional_field_absent_in_every_row_keeps_registered_schema():
    rows = [{k: v for k, v in row("1").items() if k != "title"}, row("2", title=None)]

    df = build_frame("bronze_items", rows)

    assert df.schema == SCHEMAS["bronze_items"]
    assert pl.DataFrame(rows).schema != SCHEMAS["bronze_items"]  # what inference would give


def test_build_frame_with_no_rows_gives_empty_frame_of_registered_schema():
    df = build_frame("bronze_items", [])

    assert df.is_empty()
    assert df.schema == SCHEMAS["bronze_items"]


def test_build_frame_with_unregistered_column_raises_instead_of_dropping_it():
    with pytest.raises(DatasetContractError, match="unregistered column.*'surprise'"):
        build_frame("bronze_items", [row("1", surprise=1)])


def test_validate_frame_with_clean_frame_passes():
    validate_frame("bronze_items", build_frame("bronze_items", [row("1"), row("2")]))


def test_validate_frame_with_null_in_required_column_raises():
    df = build_frame("bronze_items", [row("1", amount=None)])

    with pytest.raises(DatasetContractError, match="nulls in required column.*amount"):
        validate_frame("bronze_items", df)


def test_validate_frame_with_duplicate_natural_key_raises():
    df = build_frame("bronze_items", [row("1"), row("1")])

    with pytest.raises(DatasetContractError, match="1 duplicate row"):
        validate_frame("bronze_items", df)


def test_validate_frame_with_mistyped_column_raises():
    df = build_frame("bronze_items", [row("1")]).with_columns(pl.col("created_utc").cast(pl.Int32))

    with pytest.raises(DatasetContractError, match="schema mismatch"):
        validate_frame("bronze_items", df)


def test_dataset_spec_without_sort_key_sorts_by_natural_key():
    spec = dataclasses.replace(SPEC, natural_key=("id", "source"), sort_key=())

    assert spec.sort_key == ("id", "source")


def test_registry_problems_with_bad_sort_keys_names_each_exactly():
    bad = {
        "missing": dataclasses.replace(SPEC, name="missing", root="a", sort_key=("id", "nope")),
        "partial": dataclasses.replace(SPEC, name="partial", root="b", sort_key=("amount",)),
    }

    assert registry_problems(bad) == [
        "missing: sort key not in schema",
        "partial: sort key does not hold the natural key",
    ]


def test_registry_problems_with_sort_key_on_every_column_is_empty():
    spec = dataclasses.replace(SPEC, sort_key=tuple(SPEC.schema))

    assert registry_problems({"bronze_items": spec}) == []


def test_bank_spec_registers_a_bronze_event_time_dataset_sorted_by_event_time_then_key():
    # Called here, not only at import: the registry is built before any mutant is active.
    source = {"timestamp": pl.Int64, "cmdb_id": pl.String, "value": pl.Float64}

    spec = _bank_spec("bronze_bank_sample", "Bank/sample", source, ("timestamp", "cmdb_id"))

    schema = pl.Schema({**source, "event_time": pl.Datetime("ms", "UTC")})
    assert spec == DatasetSpec(
        name="bronze_bank_sample",
        layer="bronze",
        root="Bank/sample",
        schema=schema,
        natural_key=("timestamp", "cmdb_id"),
        required=("timestamp", "cmdb_id", "value", "event_time"),
        time_semantics=TimeSemantics.EVENT_TIME,
        time_column="event_time",
        reprocess_days=1,
        sort_key=("event_time", "timestamp", "cmdb_id"),
    )


def test_bank_spec_of_a_telemetry_dataset_adds_available_time_and_places_rows_by_it():
    source = {"timestamp": pl.Int64, "span_id": pl.String, "duration": pl.Int64}

    spec = _bank_spec("bronze_bank_trace_span", "Bank/sample", source, ("span_id",))

    instant = pl.Datetime("ms", "UTC")
    assert spec.schema == pl.Schema({**source, "event_time": instant, "available_time": instant})
    assert spec.required == tuple(spec.schema)
    assert spec.time_column == "available_time"
    assert spec.sort_key == ("available_time", "span_id")


@pytest.mark.parametrize(
    "dataset",
    [
        "bronze_bank_metric_app",
        "bronze_bank_metric_container",
        "bronze_bank_log_service",
        "bronze_bank_trace_span",
    ],
)
def test_bank_telemetry_specs_end_with_event_and_available_time_sorted_by_available_time(
    dataset,
):
    spec = get_spec(dataset)

    assert list(spec.schema)[-2:] == ["event_time", "available_time"]
    assert spec.schema["available_time"] == pl.Datetime("ms", "UTC")
    assert spec.sort_key == ("available_time", *spec.natural_key)
    assert spec.time_column == "available_time"


def test_bank_labels_spec_has_no_available_time_and_stays_sorted_by_event_time():
    spec = get_spec("bronze_labels_bank_incident")

    assert list(spec.schema)[-1] == "event_time"
    assert "available_time" not in spec.schema
    assert spec.sort_key == ("event_time", "timestamp", "component")
    assert spec.time_column == "event_time"


EVENT = datetime(2021, 3, 4, 2, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    ("dataset", "delay"),
    [
        pytest.param("bronze_bank_metric_app", timedelta(minutes=1), id="metric_app"),
        pytest.param("bronze_bank_metric_container", timedelta(0), id="metric_container"),
        pytest.param("bronze_bank_log_service", timedelta(0), id="log_service"),
        pytest.param("bronze_bank_trace_span", timedelta(milliseconds=4321), id="trace_span"),
    ],
)
def test_bank_available_time_adds_each_dataset_delay_to_the_event_time(dataset, delay):
    events = pl.DataFrame(
        {"event_time": [EVENT], "duration": [4321]},
        schema={"event_time": pl.Datetime("ms", "UTC"), "duration": pl.Int64},
    )

    found = events.select(bank_available_time(dataset, pl.col("event_time")))

    assert found.schema == pl.Schema({"available_time": pl.Datetime("ms", "UTC")})
    assert found["available_time"].to_list() == [EVENT + delay]


def test_bank_availability_delay_of_the_labels_is_none():
    assert bank_availability_delay("bronze_labels_bank_incident") is None


def test_bank_available_time_of_the_labels_fails_naming_the_dataset():
    with pytest.raises(DatasetContractError, match="bronze_labels_bank_incident: no availability"):
        bank_available_time("bronze_labels_bank_incident", pl.col("event_time"))
