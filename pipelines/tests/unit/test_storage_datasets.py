import dataclasses
from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from scoring.day_roles import DAY_ROLES
from storage.datasets import (
    APACHE_DURATION_LIMIT,
    DATASETS,
    SCHEMAS,
    SPAN_CLOCK_OFFSETS,
    DatasetContractError,
    DatasetSpec,
    SpanClockOffset,
    TimeSemantics,
    _bank_spec,
    bank_availability_delay,
    bank_available_time,
    bank_unread_delay,
    build_frame,
    get_spec,
    registry_problems,
    span_clock_offset_problems,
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
    # The columns every rule reads; the log row is a gc line, which keeps its event time, and
    # the span is a Tomcat's, whose clock no offset corrects.
    events = pl.DataFrame(
        {
            "event_time": [EVENT],
            "duration": [4321],
            "cmdb_id": ["Tomcat01"],
            "log_name": ["gc"],
            "value": ["12.5: [GC]"],
        },
        schema={
            "event_time": pl.Datetime("ms", "UTC"),
            "duration": pl.Int64,
            "cmdb_id": pl.String,
            "log_name": pl.String,
            "value": pl.String,
        },
    )

    found = events.select(bank_available_time(dataset, pl.col("event_time")))

    assert found.schema == pl.Schema({"available_time": pl.Datetime("ms", "UTC")})
    assert found["available_time"].to_list() == [EVENT + delay]


# Invented lines in the shapes of the dataset (masked client, then the request): an Apache
# access-log line ends with the request's duration in microseconds, then in whole seconds.
def apache_line(tail: str) -> str:
    return f'IPAddress "POST /svc/api/op1.do HTTP/1.1" 200 64 "-" "Client2/1.2.3 (api_url {tail}'


TOMCAT_LINE = "host7 POST /svc/api/op1.do HTTP/1.1 200 64 - Client2/1.2.3 (api_url 42 0.042"
GC_LINE = "12.5: [GC (Allocation Failure) 2021-03-04T10:00:00.000+0800: 12.5: [ParNew: 9K->1K(9K)]"


def available_after(log_name: str, line: str) -> timedelta:
    """`available_time - event_time` of one `log_service` row."""
    rows = pl.DataFrame(
        {"log_name": [log_name], "value": [line], "event_time": [EVENT]},
        schema={"log_name": pl.String, "value": pl.String, "event_time": pl.Datetime("ms", "UTC")},
    )
    found = rows.select(bank_available_time("bronze_bank_log_service", pl.col("event_time")))
    assert found.schema == pl.Schema({"available_time": pl.Datetime("ms", "UTC")})
    return found["available_time"][0] - EVENT


@pytest.mark.parametrize(
    ("tail", "delay"),
    [
        pytest.param("42317 0", timedelta(milliseconds=43), id="rounded up to the millisecond"),
        pytest.param("5138000 5", timedelta(milliseconds=5138), id="a whole number of ms"),
        pytest.param("5138001 5", timedelta(milliseconds=5139), id="one microsecond past a ms"),
        pytest.param("0 0", timedelta(0), id="zero"),
        pytest.param("60325463 60", timedelta(milliseconds=60326), id="the longest of the train"),
    ],
)
def test_bank_available_time_of_an_apache_access_log_line_adds_its_duration(tail, delay):
    assert available_after("apache_access_log", apache_line(tail)) == delay


def test_bank_available_time_of_an_apache_line_without_the_client_form_reads_its_last_integers():
    line = (
        'IPAddress "GET /svc/a.do HTTP/1.1" 200 64 "-" "Browser/5.0 (X11; Linux) Gecko/1.0" 2500 0'
    )

    assert available_after("apache_access_log", line) == timedelta(milliseconds=3)


@pytest.mark.parametrize(
    ("log_name", "line"),
    [
        pytest.param("localhost_access_log", TOMCAT_LINE, id="Tomcat access log"),
        pytest.param("localhost_access_log", f"{TOMCAT_LINE[:-6]} 42317 0", id="Tomcat, 2 ints"),
        pytest.param("gc", GC_LINE, id="gc"),
        pytest.param("slow", apache_line("42317 0"), id="a MySQL log ending as an Apache line"),
    ],
)
def test_bank_available_time_of_any_other_log_line_is_its_event_time(log_name, line):
    assert available_after(log_name, line) == timedelta(0)


UNREADABLE = [
    pytest.param("42317", id="one integer"),
    pytest.param("-351082860 -351", id="negative"),
    pytest.param("42317 0 ", id="trailing space"),
    pytest.param("4.2 0", id="not an integer"),
    pytest.param("600000001 600", id="above the limit"),
    pytest.param("99999999999999999999 0", id="beyond a 64-bit integer"),
]


@pytest.mark.parametrize("tail", UNREADABLE)
def test_bank_available_time_of_an_apache_line_without_a_readable_duration_is_its_event_time(
    tail,
):
    assert available_after("apache_access_log", apache_line(tail)) == timedelta(0)


def test_bank_available_time_of_an_apache_line_at_the_duration_limit_adds_the_limit():
    limit_us = APACHE_DURATION_LIMIT // timedelta(microseconds=1)

    delay = available_after("apache_access_log", apache_line(f"{limit_us} 600"))

    assert delay == APACHE_DURATION_LIMIT == timedelta(minutes=10)


def unread(log_names: list[str], lines: list[str]) -> list[bool]:
    flag = bank_unread_delay("bronze_bank_log_service")
    assert flag is not None
    rows = pl.DataFrame({"log_name": log_names, "value": lines})
    return rows.select(flag.alias("unread"))["unread"].to_list()


@pytest.mark.parametrize("tail", UNREADABLE)
def test_bank_unread_delay_flags_an_apache_line_without_a_readable_duration(tail):
    assert unread(["apache_access_log"], [apache_line(tail)]) == [True]


def test_bank_unread_delay_leaves_readable_apache_lines_and_other_logs_unflagged():
    names = ["apache_access_log", "localhost_access_log", "gc", "slow"]
    lines = [apache_line("42317 0"), TOMCAT_LINE, GC_LINE, apache_line("-1 -1")]

    assert unread(names, lines) == [False] * 4


@pytest.mark.parametrize(
    "dataset",
    [
        "bronze_bank_metric_app",
        "bronze_bank_metric_container",
        "bronze_bank_trace_span",
        "bronze_labels_bank_incident",
    ],
)
def test_bank_unread_delay_of_a_dataset_whose_delay_is_never_read_from_a_line_is_none(dataset):
    assert bank_unread_delay(dataset) is None


# The docker hosts stamped their spans 318 to 325 s behind every other component until the
# clock change of 2021-03-05 10:52:20 UTC+8 (decision of 2026-12-16): the values of the spec.
CLOCK_CHANGE = datetime(2021, 3, 5, 2, 52, 20, tzinfo=UTC)
DOCKER_OFFSET = timedelta(seconds=325)
DOCKER_HOSTS = ["dockerA1", "dockerA2", "dockerB1", "dockerB2"]
MS = timedelta(milliseconds=1)


def span_available_after(component: str, event: datetime) -> timedelta:
    """`available_time - event_time` of one span of 7 ms emitted by `component`."""
    rows = pl.DataFrame(
        {"cmdb_id": [component], "duration": [7], "event_time": [event]},
        schema={"cmdb_id": pl.String, "duration": pl.Int64, "event_time": pl.Datetime("ms", "UTC")},
    )
    found = rows.select(bank_available_time("bronze_bank_trace_span", pl.col("event_time")))
    assert found.schema == pl.Schema({"available_time": pl.Datetime("ms", "UTC")})
    return found["available_time"][0] - event


@pytest.mark.parametrize("component", DOCKER_HOSTS)
@pytest.mark.parametrize(
    "event",
    [
        pytest.param(datetime(2021, 3, 3, 15, 0, tzinfo=UTC), id="03-03 23:00, before day one"),
        pytest.param(datetime(2021, 3, 4, 2, 0, tzinfo=UTC), id="03-04 10:00"),
        pytest.param(datetime(2021, 3, 4, 16, 0, tzinfo=UTC), id="03-05 00:00, past midnight"),
        pytest.param(CLOCK_CHANGE - MS, id="a millisecond before the change"),
    ],
)
def test_bank_available_time_of_a_docker_span_stamped_before_the_clock_change_adds_the_offset(
    component, event
):
    assert span_available_after(component, event) == 7 * MS + DOCKER_OFFSET


@pytest.mark.parametrize("component", DOCKER_HOSTS)
@pytest.mark.parametrize(
    "event",
    [
        pytest.param(CLOCK_CHANGE, id="at the change"),
        pytest.param(CLOCK_CHANGE + MS, id="a millisecond after"),
        pytest.param(datetime(2021, 3, 24, 2, 0, tzinfo=UTC), id="a later day"),
    ],
)
def test_bank_available_time_of_a_docker_span_stamped_from_the_clock_change_adds_its_duration(
    component, event
):
    assert span_available_after(component, event) == 7 * MS


@pytest.mark.parametrize("component", ["MG01", "MG02", "IG01", "Tomcat04"])
def test_bank_available_time_of_another_span_before_the_clock_change_adds_its_duration(component):
    assert span_available_after(component, CLOCK_CHANGE - timedelta(hours=1)) == 7 * MS


DATASET_DAYS = sorted(DAY_ROLES)


def test_span_clock_offset_problems_of_the_shipped_table_is_empty():
    assert SPAN_CLOCK_OFFSETS  # the guard below checks something
    assert span_clock_offset_problems(SPAN_CLOCK_OFFSETS, DATASET_DAYS) == []


@pytest.mark.parametrize(
    ("entry", "problem"),
    [
        pytest.param(
            SpanClockOffset("dockerA3", CLOCK_CHANGE, DOCKER_OFFSET),
            "dockerA3: not a component that emits spans",
            id="unknown component",
        ),
        pytest.param(
            SpanClockOffset("dockerA1", datetime(2021, 3, 8, 2, tzinfo=UTC), DOCKER_OFFSET),
            "dockerA1: interval ends on 2021-03-08, not a dataset day",
            id="end on a day without data",
        ),
        pytest.param(
            SpanClockOffset("dockerA1", datetime(2021, 3, 5, 18, tzinfo=UTC), DOCKER_OFFSET),
            "dockerA1: interval ends on 2021-03-06",  # UTC 03-05 is 03-06 in the partition zone
            id="end read in the partition timezone",
        ),
        pytest.param(
            SpanClockOffset("dockerA1", CLOCK_CHANGE, timedelta(0)),
            "dockerA1: offset 0:00:00, expected a positive duration",
            id="no offset",
        ),
    ],
)
def test_span_clock_offset_problems_names_the_entry_and_what_is_wrong(entry, problem):
    problems = span_clock_offset_problems((entry,), [date(2021, 3, 4), date(2021, 3, 5)])

    assert len(problems) == 1
    assert problems[0].startswith(problem)


def test_span_clock_offset_problems_reports_every_wrong_entry_of_the_table():
    entries = (
        SpanClockOffset("dockerA3", CLOCK_CHANGE, DOCKER_OFFSET),
        SpanClockOffset("dockerA1", CLOCK_CHANGE, DOCKER_OFFSET),
        SpanClockOffset("dockerB9", CLOCK_CHANGE, timedelta(0)),
    )

    problems = span_clock_offset_problems(entries, [date(2021, 3, 5)])

    assert [problem.split(":")[0] for problem in problems] == ["dockerA3", "dockerB9", "dockerB9"]


def test_bank_availability_delay_of_the_labels_is_none():
    assert bank_availability_delay("bronze_labels_bank_incident") is None


def test_bank_available_time_of_the_labels_fails_naming_the_dataset():
    with pytest.raises(DatasetContractError, match="bronze_labels_bank_incident: no availability"):
        bank_available_time("bronze_labels_bank_incident", pl.col("event_time"))
