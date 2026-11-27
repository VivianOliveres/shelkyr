import logging
import re
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl
import pytest

from config import get_config
from steps import normalize_bank
from steps.normalize_bank import (
    LABELS,
    PLAUSIBLE_FROM,
    PLAUSIBLE_UNTIL,
    STEP,
    TELEMETRY_FILES,
    SourceDataError,
    TimestampUnit,
    detect_unit,
    output_key,
    replace_partition,
    run,
    source_schema,
)
from storage.datasets import DatasetContractError, get_spec
from storage.frames import ControlTotalError
from storage.locks import LockHeldError, step_lock
from storage.paths import (
    PARQUET_GLOB,
    RAW_BANK_RECORD,
    RAW_BANK_TELEMETRY,
    raw_bank_telemetry_key,
    success_marker,
)
from storage.s3_client import S3Client

SHANGHAI = ZoneInfo("Asia/Shanghai")
APP = "bronze_bank_metric_app"
CONTAINER = "bronze_bank_metric_container"
LOG = "bronze_bank_log_service"
TRACE = "bronze_bank_trace_span"
D03, D04, D05, D06 = date(2021, 3, 3), date(2021, 3, 4), date(2021, 3, 5), date(2021, 3, 6)


def at(day: date, hour: int, minute: int = 0, second: int = 0) -> datetime:
    """A UTC+8 wall time of the dataset, as an aware instant."""
    return datetime(day.year, day.month, day.day, hour, minute, second, tzinfo=SHANGHAI)


def epoch_s(moment: datetime) -> int:
    return int(moment.timestamp())


def epoch_ms(moment: datetime) -> int:
    return int(moment.timestamp()) * 1000


# Invented values in production shape: every column of the source file, production types.
def app_row(ts: int, tc: str = "ServiceTest1", **overrides) -> dict:
    return {"timestamp": ts, "rr": 100.0, "sr": 99.5, "cnt": 12, "mrt": 23.4, "tc": tc} | overrides


def container_row(ts: int, kpi: str = "OSLinux-CPU_CPU_CPUCpuUtil") -> dict:
    return {"timestamp": ts, "cmdb_id": "Tomcat01", "kpi_name": kpi, "value": 12.5}


def log_row(ts: int, log_id: str = "log-1") -> dict:
    line = '10.0.0.1 - - "GET /index, with comma" 200'  # quotes and commas, as raw lines have
    return {
        "log_id": log_id,
        "timestamp": ts,
        "cmdb_id": "Tomcat01",
        "log_name": "gc",
        "value": line,
    }


def span_row(ts: int, span_id: str = "span-1", **overrides) -> dict:
    base = {
        "timestamp": ts,
        "cmdb_id": "Tomcat01",
        "parent_id": "parent-1",
        "span_id": span_id,
        "trace_id": "trace-1",
        "duration": 7,
    }
    return base | overrides


def incident_row(ts: float, component: str = "Tomcat01") -> dict:
    wall = datetime.fromtimestamp(ts, tz=SHANGHAI).strftime("%Y-%m-%d %H:%M:%S")
    return {
        "level": "pod",
        "component": component,
        "timestamp": ts,
        "datetime": wall,
        "reason": "high CPU usage",
    }


def default_rows(dataset: str, directory: date) -> list[dict]:
    """One row at noon of the directory's day: every file of the dataset has rows."""
    noon = at(directory, 12)
    return {
        APP: [app_row(epoch_s(noon))],
        CONTAINER: [container_row(epoch_s(noon))],
        LOG: [log_row(epoch_s(noon), log_id=f"log-{directory}")],
        TRACE: [span_row(epoch_ms(noon), span_id=f"span-{directory}")],
    }[dataset]


def write_csv(root: Path, key: str, dataset: str, rows: list[dict]) -> None:
    path = root / key
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows, schema=source_schema(dataset), orient="row").write_csv(path)


def write_directory(root: Path, directory: date, **rows_by_dataset: list[dict]) -> None:
    """A telemetry directory with its four files; a dataset not given gets one noon row."""
    for dataset, file in TELEMETRY_FILES.items():
        rows = rows_by_dataset.get(dataset) or default_rows(dataset, directory)
        write_csv(root, raw_bank_telemetry_key(directory, file), dataset, rows)


def write_record(root: Path, rows: list[dict]) -> None:
    write_csv(root, RAW_BANK_RECORD, LABELS, rows)


@pytest.fixture(autouse=True)
def environment(tmp_path, monkeypatch):
    monkeypatch.setenv("SHELKYR_PIPELINE_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.setenv("SHELKYR_PARTITION_TIMEZONE", "Asia/Shanghai")
    get_config.cache_clear()
    yield
    get_config.cache_clear()


@pytest.fixture
def root(tmp_path) -> Path:
    store = tmp_path / "store"
    write_record(store, [incident_row(epoch_s(at(D04, 14, 57)))])
    return store


@pytest.fixture
def s3(root) -> S3Client:
    return S3Client.for_directory(root)


@pytest.fixture
def step_log():
    """The step's own logger, captured directly: no dependence on propagation to the root."""
    records: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = records.append  # type: ignore[method-assign]
    logger = normalize_bank.logger
    level = logger.level
    logger.setLevel(logging.INFO)  # the root may sit at WARNING under pytest
    logger.addHandler(handler)
    yield records
    logger.removeHandler(handler)
    logger.setLevel(level)


def assert_logged(records: list[logging.LogRecord], *values: object) -> None:
    """One record carries exactly these values, and its message renders each of them.

    Matching on the arguments, not on the wording: the paths, days and counts are what a
    step's log owes its reader.
    """
    matching = [record for record in records if record.args == values]
    assert len(matching) == 1, [record.args for record in records]
    message = matching[0].getMessage()
    assert all(str(value) in message for value in values), message


def written(s3: S3Client, dataset: str, day: date) -> pl.DataFrame:
    return s3.read_parquet([output_key(dataset, day)], dataset=dataset)


def partition_files(s3: S3Client, dataset: str, day: date) -> list[str]:
    return s3.glob(get_spec(dataset).glob(day, PARQUET_GLOB))


# --- unit detection ---------------------------------------------------------------------


def test_detect_unit_with_seconds_and_milliseconds_values_names_each_unit():
    noon = at(D04, 12)

    assert detect_unit("f.csv", epoch_s(noon), epoch_s(noon) + 60) is TimestampUnit.SECONDS
    assert detect_unit("f.csv", epoch_ms(noon), epoch_ms(noon) + 60) is TimestampUnit.MILLISECONDS


def test_run_with_seconds_file_converts_timestamp_to_utc_instant(root, s3):
    moment = at(D04, 8, 30, 15)
    write_directory(root, D04, **{APP: [app_row(epoch_s(moment))]})

    run(s3, D04, D04, dry_run=False)

    df = written(s3, APP, D04)
    assert df["event_time"].to_list() == [moment.astimezone(UTC)]
    assert df["timestamp"].to_list() == [epoch_s(moment)]  # the source value is kept


def test_run_with_milliseconds_file_converts_timestamp_to_utc_instant(root, s3):
    moment = at(D04, 8, 30, 15) + timedelta(milliseconds=917)
    ts = epoch_ms(at(D04, 8, 30, 15)) + 917
    write_directory(root, D04, **{TRACE: [span_row(ts)]})

    run(s3, D04, D04, dry_run=False)

    df = written(s3, TRACE, D04)
    assert df["event_time"].to_list() == [moment.astimezone(UTC)]
    assert df["timestamp"].to_list() == [ts]


def test_run_with_file_mixing_seconds_and_milliseconds_fails_naming_file(root, s3):
    noon = at(D04, 12)
    write_directory(root, D04, **{TRACE: [span_row(epoch_s(noon)), span_row(epoch_ms(noon), "b")]})

    with pytest.raises(SourceDataError, match=r"2021_03_04/trace/trace_span\.csv.*mix seconds"):
        run(s3, D04, D04, dry_run=False)

    assert partition_files(s3, TRACE, D04) == []


def test_run_with_timestamp_outside_the_dataset_fails_naming_file_and_value(root, s3):
    write_directory(root, D04, **{LOG: [log_row(1_700_000_000)]})  # November 2023

    with pytest.raises(SourceDataError, match=r"log_service\.csv: timestamp 1700000000 is outside"):
        run(s3, D04, D04, dry_run=False)


def test_detect_unit_with_only_the_largest_value_outside_the_dataset_names_the_file():
    with pytest.raises(SourceDataError, match=r"f\.csv: timestamp 1700000000 is outside"):
        detect_unit("f.csv", epoch_s(at(D04, 12)), 1_700_000_000)


def test_detect_unit_at_the_bounds_of_the_dataset_includes_the_first_instant_only():
    first, end = int(PLAUSIBLE_FROM.timestamp()), int(PLAUSIBLE_UNTIL.timestamp())

    assert detect_unit("f.csv", first, first) is TimestampUnit.SECONDS
    with pytest.raises(SourceDataError, match=f"timestamp {end} is outside"):
        detect_unit("f.csv", end, end)


# --- partitioning by event time -----------------------------------------------------------


def test_run_with_row_before_midnight_in_next_directory_writes_it_to_its_own_day(root, s3):
    late = at(D04, 23, 59)  # in directory 2021_03_05, as metric_app has in production
    write_directory(root, D04)
    write_directory(root, D05, **{APP: [app_row(epoch_s(late)), app_row(epoch_s(at(D05, 9)))]})

    run(s3, D04, D05, dry_run=False)

    assert written(s3, APP, D04)["timestamp"].to_list() == [epoch_s(at(D04, 12)), epoch_s(late)]
    assert written(s3, APP, D05)["timestamp"].to_list() == [epoch_s(at(D05, 9))]


def test_run_on_one_day_reads_the_rows_of_the_neighbouring_directory(root, s3):
    after_midnight = at(D05, 0, 3)  # in directory 2021_03_04
    write_directory(root, D04, **{APP: [app_row(epoch_s(after_midnight))]})
    write_directory(root, D05)

    run(s3, D05, D05, dry_run=False)

    assert epoch_s(after_midnight) in written(s3, APP, D05)["timestamp"].to_list()


def test_run_with_row_two_days_from_its_directory_fails_instead_of_losing_it(root, s3):
    write_directory(root, D06, **{APP: [app_row(epoch_s(at(D04, 12)))]})

    with pytest.raises(SourceDataError, match=r"2021_03_06/metric/metric_app\.csv.*more than one"):
        run(s3, D05, D05, dry_run=False)


def test_run_with_row_at_the_midnight_two_days_after_its_directory_fails(root, s3):
    # No run reads directory 03_04 for day 03_06: the row would be lost.
    write_directory(root, D04, **{APP: [app_row(epoch_s(at(D06, 0)))]})

    with pytest.raises(SourceDataError, match=r"2021_03_04/metric/metric_app\.csv.*more than one"):
        run(s3, D05, D05, dry_run=False)


def test_run_with_row_at_the_midnight_starting_the_previous_day_reads_it(root, s3):
    write_directory(root, D04)
    write_directory(
        root, D05, **{APP: [app_row(epoch_s(at(D04, 0))), app_row(epoch_s(at(D05, 9)))]}
    )

    run(s3, D04, D04, dry_run=False)

    assert written(s3, APP, D04)["timestamp"].to_list() == [
        epoch_s(at(D04, 0)),
        epoch_s(at(D04, 12)),
    ]


def test_run_with_rows_at_midnight_writes_each_to_the_day_it_starts(root, s3):
    write_directory(
        root, D04, **{APP: [app_row(epoch_s(at(D04, 0))), app_row(epoch_s(at(D05, 0)))]}
    )
    write_directory(root, D05)

    run(s3, D04, D05, dry_run=False)

    assert written(s3, APP, D04)["timestamp"].to_list() == [epoch_s(at(D04, 0))]
    assert written(s3, APP, D05)["timestamp"].to_list() == [
        epoch_s(at(D05, 0)),
        epoch_s(at(D05, 12)),
    ]


# --- duplicates ---------------------------------------------------------------------------


def test_run_with_exact_duplicates_in_one_file_writes_one_row_and_counts_them(root, s3, step_log):
    span = span_row(epoch_ms(at(D04, 10)))
    write_directory(root, D04, **{TRACE: [span, span, span_row(epoch_ms(at(D04, 11)), "b")]})

    totals = run(s3, D04, D04, dry_run=False)

    assert written(s3, TRACE, D04)["span_id"].to_list() == ["span-1", "b"]
    assert (totals[TRACE].rows_in_day, totals[TRACE].duplicates) == (3, 1)
    assert totals[TRACE].rows_written == 2
    messages = [record.getMessage() for record in step_log]
    assert f"{TRACE} 2021-03-04: 1 exact duplicate row(s) removed, 2 rows left" in messages


def test_run_with_same_row_in_two_directories_writes_it_once(root, s3):
    span = span_row(epoch_ms(at(D05, 0, 0, 10)))  # 03_04 runs past midnight, 03_05 starts at it
    write_directory(root, D04, **{TRACE: [span_row(epoch_ms(at(D04, 12)), "a"), span]})
    write_directory(root, D05, **{TRACE: [span, span_row(epoch_ms(at(D05, 12)), "c")]})

    totals = run(s3, D05, D05, dry_run=False)

    assert written(s3, TRACE, D05)["span_id"].to_list() == ["span-1", "c"]
    assert totals[TRACE].duplicates == 1


def test_run_with_two_different_rows_on_one_key_fails_and_keeps_prior_output(root, s3):
    write_directory(root, D04)
    run(s3, D04, D04, dry_run=False)
    prior = written(s3, TRACE, D04)
    ts = epoch_ms(at(D04, 10))
    write_directory(root, D04, **{TRACE: [span_row(ts, duration=7), span_row(ts, duration=9)]})

    with pytest.raises(SourceDataError, match=r"2 different rows share a natural key.*span-1"):
        run(s3, D04, D04, dry_run=False)

    assert written(s3, TRACE, D04).equals(prior)


def test_run_with_many_conflicting_keys_names_the_three_smallest_in_order(root, s3):
    ts = epoch_ms(at(D04, 10))
    spans = [span_row(ts, f"span-{n}", duration=d) for n in "dbac" for d in (7, 9)]
    write_directory(root, D04, **{TRACE: spans})

    with pytest.raises(SourceDataError, match="8 different rows share a natural key") as raised:
        run(s3, D04, D04, dry_run=False)

    message = str(raised.value)
    positions = [message.find(f"'span-{n}'") for n in "abc"]
    assert -1 not in positions and positions == sorted(positions), message
    assert "'span-d'" not in message


# --- order and idempotency -----------------------------------------------------------------


def test_run_writes_rows_sorted_by_event_time_then_natural_key(root, s3):
    t1, t2 = epoch_s(at(D04, 9)), epoch_s(at(D04, 10))
    rows = [log_row(t2, "a"), log_row(t1, "z"), log_row(t2, "b"), log_row(t1, "y")]
    write_directory(root, D04, **{LOG: rows})

    run(s3, D04, D04, dry_run=False)

    assert written(s3, LOG, D04)["log_id"].to_list() == ["y", "z", "a", "b"]


def test_run_twice_on_the_same_day_writes_identical_files(root, s3):
    write_directory(
        root, D04, **{APP: [app_row(epoch_s(at(D04, h)), f"S{h % 3}") for h in range(9)]}
    )
    write_directory(root, D05)
    keys = [output_key(dataset, D04) for dataset in (*TELEMETRY_FILES, LABELS)]

    run(s3, D04, D04, dry_run=False)
    first = {key: (root / key).read_bytes() for key in keys}
    # A prior run may have left more files than this one writes: overwriting is not enough.
    stale = f"{get_spec(APP).prefix(D04)}/backfill_bank_shard2.snappy.parquet"
    s3.write_parquet(written(s3, APP, D04), stale, dataset=APP)
    run(s3, D04, D04, dry_run=False)

    assert {key: (root / key).read_bytes() for key in keys} == first
    files = [partition_files(s3, dataset, D04) for dataset in (*TELEMETRY_FILES, LABELS)]
    assert files == [[key] for key in keys]


def test_run_with_dry_run_writes_nothing(root, s3):
    write_directory(root, D04)

    totals = run(s3, D04, D04, dry_run=True)

    assert totals[APP].rows_written == 1
    assert not (root / "bronze").exists()


def test_run_with_dry_run_after_a_run_logs_the_files_it_would_delete_and_the_rows(
    root, s3, step_log
):
    write_directory(root, D04)
    run(s3, D04, D04, dry_run=False)
    before = {key: (root / key).read_bytes() for key in partition_files(s3, APP, D04)}
    step_log.clear()

    run(s3, D04, D04, dry_run=True)

    assert_logged(step_log, f"{APP} {D04}", 1, 1)
    assert {key: (root / key).read_bytes() for key in partition_files(s3, APP, D04)} == before


def test_run_twice_logs_the_prior_files_it_deletes(root, s3, step_log):
    write_directory(root, D04)
    run(s3, D04, D04, dry_run=False)
    step_log.clear()

    run(s3, D04, D04, dry_run=False)

    assert_logged(step_log, APP, D04, 1)


def test_run_logs_each_stage_with_its_keys_days_and_counts(root, s3, step_log):
    write_directory(root, D04)
    key = raw_bank_telemetry_key(D04, TELEMETRY_FILES[APP])
    noon = at(D04, 12).astimezone(UTC)

    run(s3, D04, D04, dry_run=False)

    assert_logged(step_log, RAW_BANK_TELEMETRY, 1)
    assert_logged(step_log, key, 1, TimestampUnit.SECONDS, noon, noon)
    assert_logged(step_log, APP, D04, 1, 1, key)
    assert_logged(step_log, LABELS, D04, 1, 1, RAW_BANK_RECORD)
    assert_logged(step_log, f"{APP} {D04}", 1)
    assert_logged(step_log, APP, D04, D04, 1, 0, 1)


def test_run_keeps_the_files_another_writer_left_in_the_partition(root, s3):
    # Only the files of a prior backfill are this step's to delete.
    write_directory(root, D04)
    other = f"{get_spec(APP).prefix(D04)}/part-00000.parquet"
    run(s3, D04, D04, dry_run=False)
    s3.write_parquet(written(s3, APP, D04), other, dataset=APP)

    run(s3, D04, D04, dry_run=False)

    assert partition_files(s3, APP, D04) == sorted([other, output_key(APP, D04)])


def test_run_while_another_run_holds_the_partition_lock_refuses_and_writes_nothing(root, s3):
    write_directory(root, D04)

    with step_lock(STEP, f"{APP}__{D04.isoformat()}"), pytest.raises(LockHeldError):
        run(s3, D04, D04, dry_run=False)

    assert partition_files(s3, APP, D04) == []


# --- empty days and failed reads ------------------------------------------------------------


def test_run_on_day_without_row_writes_only_the_marker_and_clears_prior_files(root, s3):
    write_directory(root, D04)
    stale = output_key(APP, D06)
    s3.write_parquet(written_frame_for_day(s3, root), stale, dataset=APP)

    run(s3, D06, D06, dry_run=False)

    for dataset in (*TELEMETRY_FILES, LABELS):
        assert partition_files(s3, dataset, D06) == []
        assert s3.exists(success_marker(get_spec(dataset).prefix(D06)))
    df, missing = s3.read_days(APP, [D06])
    assert (len(df), missing) == (0, [])


def written_frame_for_day(s3: S3Client, root: Path) -> pl.DataFrame:
    """A file a prior run could have left in 2021-03-06 (a row of that day)."""
    noon = at(D06, 12)
    return pl.DataFrame(
        [app_row(epoch_s(noon)) | {"event_time": noon.astimezone(UTC)}],
        schema=get_spec(APP).schema,
        orient="row",
    )


def test_run_with_file_missing_in_existing_directory_fails_and_keeps_prior_output(root, s3):
    write_directory(root, D04)
    run(s3, D04, D04, dry_run=False)
    prior = written(s3, LOG, D04)
    (root / raw_bank_telemetry_key(D04, TELEMETRY_FILES[LOG])).unlink()

    with pytest.raises(SourceDataError, match=r"log_service\.csv: missing"):
        run(s3, D04, D04, dry_run=False)

    assert written(s3, LOG, D04).equals(prior)


def test_run_with_file_holding_only_its_header_fails_naming_it(root, s3):
    write_directory(root, D04)
    write_csv(root, raw_bank_telemetry_key(D04, TELEMETRY_FILES[LOG]), LOG, [])

    with pytest.raises(SourceDataError, match=r"2021_03_04/log/log_service\.csv: no row"):
        run(s3, D04, D04, dry_run=False)

    assert partition_files(s3, LOG, D04) == []


# --- check of the written file ---------------------------------------------------------------


def bronze_app_frame(*moments: datetime) -> pl.DataFrame:
    """Rows as the step builds them, at the given instants."""
    rows = [
        app_row(epoch_s(m), f"S{i}") | {"event_time": m.astimezone(UTC)}
        for i, m in enumerate(moments)
    ]
    return pl.DataFrame(rows, schema=get_spec(APP).schema, orient="row")


@pytest.mark.parametrize(
    "moments",
    [
        pytest.param((at(D04, 12), at(D05, 0)), id="last row at the midnight ending the day"),
        pytest.param((at(D03, 23, 59), at(D04, 12)), id="first row before the day"),
    ],
)
def test_replace_partition_with_row_outside_its_day_fails_and_restores_prior_file(
    root, s3, moments
):
    write_directory(root, D04)
    run(s3, D04, D04, dry_run=False)
    prior = written(s3, APP, D04)

    with pytest.raises(DatasetContractError, match=re.escape(output_key(APP, D04))):
        replace_partition(s3, APP, D04, bronze_app_frame(*moments))

    assert written(s3, APP, D04).equals(prior)


def test_replace_partition_with_rows_from_the_first_instant_of_the_day_writes_them(s3):
    replace_partition(s3, APP, D04, bronze_app_frame(at(D04, 0), at(D04, 23, 59, 59)))

    assert written(s3, APP, D04)["event_time"].to_list() == [
        at(D04, 0).astimezone(UTC),
        at(D04, 23, 59, 59).astimezone(UTC),
    ]


def test_verify_written_with_fewer_rows_than_built_names_the_dataset_and_day(s3):
    s3.write_parquet(bronze_app_frame(at(D04, 12)), output_key(APP, D04), dataset=APP)

    with pytest.raises(ControlTotalError, match=rf"{APP}.*{D04}"):
        normalize_bank._verify_written(s3, APP, D04, expected_rows=2)


# --- labels --------------------------------------------------------------------------------


def test_run_writes_each_incident_to_the_day_of_its_timestamp(root, s3):
    early = at(D05, 0, 53)  # 2021-03-04 16:53 UTC: the day is the UTC+8 one
    write_record(root, [incident_row(float(epoch_s(early)), "Mysql02"), incident_row(1614841020.0)])
    write_directory(root, D04)
    write_directory(root, D05)

    run(s3, D04, D05, dry_run=False)

    day4, day5 = written(s3, LABELS, D04), written(s3, LABELS, D05)
    assert day4["timestamp"].to_list() == [1614841020.0]
    assert day5["component"].to_list() == ["Mysql02"]
    assert day5["event_time"].to_list() == [early.astimezone(UTC)]
    assert day5["datetime"].to_list() == ["2021-03-05 00:53:00"]


def test_run_with_non_integral_incident_timestamp_fails_naming_file_and_value(root, s3):
    write_record(root, [incident_row(1614841020.0), incident_row(1614852540.5, "Redis02")])
    write_directory(root, D04)

    with pytest.raises(SourceDataError, match=r"record\.csv: timestamp 1614852540\.5 is not an"):
        run(s3, D04, D04, dry_run=False)

    assert partition_files(s3, LABELS, D04) == []


# --- command line --------------------------------------------------------------------------


@pytest.mark.parametrize("dry_run", [False, True])
def test_main_with_dates_normalises_only_those_days(root, s3, monkeypatch, dry_run):
    configs = []
    monkeypatch.setattr(
        normalize_bank.S3Client, "from_config", lambda config: configs.append(config) or s3
    )
    write_directory(root, D04)
    write_directory(root, D05)
    argv = ["--start-date", "2021-03-04", "--end-date", "2021-03-04"]

    status = normalize_bank.main(argv + ["--dry-run"] * dry_run)

    assert status == 0
    assert configs == [get_config()]
    assert (root / output_key(APP, D04)).exists() is not dry_run
    assert not (root / output_key(APP, D05)).exists()


def test_main_help_describes_the_step_with_its_docstring(capsys):
    with pytest.raises(SystemExit):
        normalize_bank.main(["--help"])

    first_line = (normalize_bank.__doc__ or "").splitlines()[0]
    assert " ".join(first_line.split()) in " ".join(capsys.readouterr().out.split())


def test_main_without_dates_refuses_instead_of_using_the_default_window():
    with pytest.raises(SystemExit, match="needs --start-date and --end-date"):
        normalize_bank.main([])
