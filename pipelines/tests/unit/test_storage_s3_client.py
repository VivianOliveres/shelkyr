from datetime import UTC, date, datetime

import polars as pl
import pytest

from config import load_config
from storage.datasets import DATASETS, SCHEMAS, DatasetContractError, build_frame
from storage.paths import backup_key, success_marker
from storage.s3_client import MissingPartitionError, S3Client

DATASET = "bronze_items"
SPEC = DATASETS[DATASET]
DAY = date(2026, 3, 1)
KEY = f"{SPEC.prefix(DAY)}/part-00000.parquet"


def frame(*ids: str, amount: float = 10.0) -> pl.DataFrame:
    """Invented values, production shape."""
    ingested_at = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)
    rows = [
        {
            "id": item_id,
            "title": None,
            "amount": amount,
            "created_utc": 1_772_366_400,
            "source": "items",
            "ingested_at": ingested_at,
        }
        for item_id in ids
    ]
    return build_frame(DATASET, rows)


@pytest.fixture
def s3(tmp_path) -> S3Client:
    return S3Client.for_directory(tmp_path / "store")


def test_write_then_read_parquet_round_trips_rows_and_registered_schema(s3):
    s3.write_parquet(frame("1", "2"), KEY, dataset=DATASET)

    df = s3.read_parquet([KEY], dataset=DATASET)

    assert df.schema == SCHEMAS[DATASET]
    assert df["id"].to_list() == ["1", "2"]


def test_write_parquet_with_unordered_rows_writes_them_sorted_by_natural_key(s3):
    s3.write_parquet(frame("3", "1", "2"), KEY, dataset=DATASET)

    assert s3.read_parquet([KEY], dataset=DATASET)["id"].to_list() == ["1", "2", "3"]


def test_write_parquet_with_sort_key_writes_rows_by_event_time_then_natural_key(s3):
    dataset = "bronze_bank_log_service"
    spec = DATASETS[dataset]
    noon, later = datetime(2021, 3, 4, 4, tzinfo=UTC), datetime(2021, 3, 4, 5, tzinfo=UTC)
    rows = [
        {
            "log_id": "a",
            "timestamp": 1,
            "cmdb_id": "c",
            "log_name": "gc",
            "value": "v",
            "event_time": later,
        },
        {
            "log_id": "c",
            "timestamp": 1,
            "cmdb_id": "c",
            "log_name": "gc",
            "value": "v",
            "event_time": noon,
        },
        {
            "log_id": "b",
            "timestamp": 1,
            "cmdb_id": "c",
            "log_name": "gc",
            "value": "v",
            "event_time": noon,
        },
    ]
    key = f"{spec.prefix(date(2021, 3, 4))}/part-00000.parquet"

    s3.write_parquet(build_frame(dataset, rows), key, dataset=dataset)

    assert s3.read_parquet([key], dataset=dataset)["log_id"].to_list() == ["b", "c", "a"]


def test_scan_csv_with_header_matching_schema_reads_declared_types(s3, tmp_path):
    path = tmp_path / "store" / "raw" / "f.csv"
    path.parent.mkdir(parents=True)
    path.write_text("timestamp,tc\n1614787200,ServiceTest1\n")

    df = s3.scan_csv(
        "raw/f.csv", schema=pl.Schema({"timestamp": pl.Int64, "tc": pl.String})
    ).collect()

    assert df.schema == pl.Schema({"timestamp": pl.Int64, "tc": pl.String})
    assert df.rows() == [(1614787200, "ServiceTest1")]


def test_scan_csv_with_reordered_header_refuses_instead_of_mistyping(s3, tmp_path):
    path = tmp_path / "store" / "raw" / "f.csv"
    path.parent.mkdir(parents=True)
    path.write_text("tc,timestamp\nServiceTest1,1614787200\n")
    schema = pl.Schema({"timestamp": pl.Int64, "tc": pl.String})

    with pytest.raises(DatasetContractError, match=r"raw/f\.csv: header \['tc', 'timestamp'\]"):
        s3.scan_csv("raw/f.csv", schema=schema)


def test_scan_csv_with_non_csv_key_refuses(s3):
    with pytest.raises(ValueError, match="Not a CSV object key"):
        s3.scan_csv("raw/*.csv", schema=pl.Schema({"a": pl.Int64}))


def test_write_parquet_with_duplicate_natural_key_refuses_and_writes_nothing(s3):
    with pytest.raises(DatasetContractError, match="duplicate"):
        s3.write_parquet(frame("1", "1"), KEY, dataset=DATASET)

    assert s3.glob(SPEC.glob(DAY)) == []


def test_write_parquet_with_null_in_required_column_refuses(s3):
    df = frame("1").with_columns(pl.lit(None, dtype=pl.String).alias("source"))

    with pytest.raises(DatasetContractError, match="nulls in required"):
        s3.write_parquet(df, KEY, dataset=DATASET)


def test_write_parquet_with_unregistered_projection_refuses(s3):
    with pytest.raises(DatasetContractError, match="schema mismatch"):
        s3.write_parquet(frame("1").drop("title"), KEY, dataset=DATASET)


def test_write_parquet_with_empty_frame_refuses(s3):
    with pytest.raises(DatasetContractError, match="empty frame"):
        s3.write_parquet(frame(), KEY, dataset=DATASET)


def test_read_parquet_with_bare_partition_directory_refuses(s3):
    s3.write_parquet(frame("1"), KEY, dataset=DATASET)

    with pytest.raises(ValueError, match="Not parquet file keys"):
        s3.read_parquet([SPEC.prefix(DAY)], dataset=DATASET)


def test_polars_bare_directory_read_with_non_parquet_object_fails(s3, tmp_path):
    # Pins the library behaviour the refusal above protects from: a change here is news.
    s3.write_parquet(frame("1"), KEY, dataset=DATASET)
    directory = tmp_path / "store" / SPEC.prefix(DAY)
    (directory / "manifest.json").write_text("{}")

    with pytest.raises(pl.exceptions.InvalidOperationError, match="different file extensions"):
        pl.read_parquet(directory)


def test_read_parquet_with_file_not_matching_registry_refuses(s3, tmp_path):
    path = tmp_path / "store" / KEY
    path.parent.mkdir(parents=True)
    pl.DataFrame({"id": ["1"]}).write_parquet(path)  # another projection in the prefix

    with pytest.raises(DatasetContractError, match="do not match the registry"):
        s3.read_parquet([KEY], dataset=DATASET)


def test_read_parquet_with_no_keys_gives_empty_frame_of_registered_schema(s3):
    df = s3.read_parquet([], dataset=DATASET)

    assert df.is_empty()
    assert df.schema == SCHEMAS[DATASET]


def test_scan_parquet_with_filter_and_projection_pushes_both_into_the_scan(s3):
    s3.write_parquet(frame("1", "2"), KEY, dataset=DATASET)

    lazy = s3.scan_parquet([KEY], dataset=DATASET).filter(pl.col("id") == "2").select("id")

    assert "SELECTION" in lazy.explain()
    assert "PROJECT 1/6" in lazy.explain()
    assert lazy.collect()["id"].to_list() == ["2"]


def test_glob_with_several_files_returns_sorted_keys_relative_to_root(s3):
    for name in ("b.parquet", "a.parquet"):
        s3.write_parquet(frame("1"), f"{SPEC.prefix(DAY)}/{name}", dataset=DATASET)
    s3.write_marker(success_marker(SPEC.prefix(DAY)))

    assert s3.glob(SPEC.glob(DAY)) == [
        f"{SPEC.prefix(DAY)}/a.parquet",
        f"{SPEC.prefix(DAY)}/b.parquet",
    ]


def test_rm_with_keys_deletes_only_those(s3):
    other = f"{SPEC.prefix(DAY)}/other.parquet"
    s3.write_parquet(frame("1"), KEY, dataset=DATASET)
    s3.write_parquet(frame("2"), other, dataset=DATASET)

    s3.rm([KEY])

    assert s3.glob(SPEC.glob(DAY)) == [other]


def write_day(s3: S3Client, day: date, *ids: str) -> None:
    if ids:
        s3.write_parquet(frame(*ids), f"{SPEC.prefix(day)}/part.parquet", dataset=DATASET)
    s3.write_marker(success_marker(SPEC.prefix(day)))


def test_read_days_with_every_partition_present_reads_the_window(s3):
    write_day(s3, date(2026, 3, 1), "1")
    write_day(s3, date(2026, 3, 2), "2", "3")

    df, missing = s3.read_days(DATASET, [date(2026, 3, 1), date(2026, 3, 2)])

    assert sorted(df["id"].to_list()) == ["1", "2", "3"]
    assert missing == []


def test_read_days_with_missing_partition_refuses(s3):
    write_day(s3, date(2026, 3, 1), "1")

    with pytest.raises(MissingPartitionError, match="2026-03-02"):
        s3.read_days(DATASET, [date(2026, 3, 1), date(2026, 3, 2)])


def test_read_days_with_missing_partition_allowed_reports_it(s3):
    write_day(s3, date(2026, 3, 1), "1")

    df, missing = s3.read_days(DATASET, [date(2026, 3, 1), date(2026, 3, 2)], allow_missing=True)

    assert df["id"].to_list() == ["1"]
    assert missing == [date(2026, 3, 2)]


def test_read_days_with_complete_but_empty_partition_is_not_missing(s3):
    write_day(s3, date(2026, 3, 1), "1")
    write_day(s3, date(2026, 3, 2))  # marker only

    df, missing = s3.read_days(DATASET, [date(2026, 3, 1), date(2026, 3, 2)])

    assert df["id"].to_list() == ["1"]
    assert missing == []


def test_backup_and_rollback_when_body_succeeds_keeps_new_state_and_no_backup(s3):
    s3.write_parquet(frame("1"), KEY, dataset=DATASET)

    with s3.backup_and_rollback([KEY]):
        s3.rm([KEY])
        s3.write_parquet(frame("2"), KEY, dataset=DATASET)

    assert s3.read_parquet([KEY], dataset=DATASET)["id"].to_list() == ["2"]
    assert not s3.exists(backup_key(KEY))


def test_backup_and_rollback_when_body_raises_restores_prior_and_removes_new_files(s3):
    new_key = f"{SPEC.prefix(DAY)}/new.parquet"
    s3.write_parquet(frame("1"), KEY, dataset=DATASET)

    with pytest.raises(RuntimeError, match="crash"), s3.backup_and_rollback([KEY]):
        s3.rm([KEY])
        s3.write_parquet(frame("2"), new_key, dataset=DATASET)
        raise RuntimeError("crash")

    assert s3.glob(SPEC.glob(DAY)) == [KEY]
    assert s3.read_parquet([KEY], dataset=DATASET)["id"].to_list() == ["1"]
    assert not s3.exists(backup_key(KEY))


def test_backup_and_rollback_when_nested_refuses(s3):
    with pytest.raises(RuntimeError, match="does not nest"), s3.backup_and_rollback([]):
        with s3.backup_and_rollback([]):
            pass


def test_from_config_without_credentials_names_the_missing_variables():
    expected = "SHELKYR_S3_ACCESS_KEY_ID and SHELKYR_S3_SECRET_ACCESS_KEY"
    with pytest.raises(RuntimeError, match=expected):
        S3Client.from_config(load_config({}))


def test_from_config_with_credentials_addresses_the_bucket_without_connecting():
    env = {
        "SHELKYR_S3_ACCESS_KEY_ID": "invented-id",
        "SHELKYR_S3_SECRET_ACCESS_KEY": "invented",
        "SHELKYR_S3_BUCKET": "lake",
    }

    s3 = S3Client.from_config(load_config(env))

    assert s3._uris(["bronze/a.parquet"]) == ["s3://lake/bronze/a.parquet"]
