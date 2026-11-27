from datetime import UTC, date, datetime
from unittest.mock import patch

import polars as pl
import pytest

from config import get_config
from steps import backfill_example
from steps.backfill_example import EmptySourcePolicy, backfill_day
from storage.datasets import DATASETS, SCHEMAS
from storage.frames import ControlTotalError
from storage.locks import LockHeldError, step_lock
from storage.paths import BACKFILL_GLOB, success_marker
from storage.s3_client import S3Client

DATASET = "bronze_items"
SPEC = DATASETS[DATASET]
DAY = date(2026, 3, 1)
OUTPUT_KEY = f"{SPEC.prefix(DAY)}/backfill_items.snappy.parquet"
STALE_SHARD = f"{SPEC.prefix(DAY)}/backfill_items_shard2.snappy.parquet"
KEEP = EmptySourcePolicy.KEEP_PRIOR
CLEAR = EmptySourcePolicy.CLEAR_PARTITION


def record(item_id: str, amount: float = 10.0, **overrides) -> dict:
    """Invented values, production shape: every column of the registered schema."""
    base = {
        "id": item_id,
        "title": f"Item {item_id}",
        "amount": amount,
        "created_utc": 1_772_366_400,
        "source": "items",
        "ingested_at": datetime(2026, 3, 1, 12, 0, tzinfo=UTC),
    }
    return {**base, **overrides}


def sample_records() -> list[dict]:
    return [record("2", 20.0), record("1", 10.0), record("3", 30.0)]


@pytest.fixture(autouse=True)
def lock_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("SHELKYR_PIPELINE_LOCK_DIR", str(tmp_path / "locks"))
    get_config.cache_clear()
    yield
    get_config.cache_clear()


@pytest.fixture
def s3(tmp_path) -> S3Client:
    return S3Client.for_directory(tmp_path / "store")


def fetching(result):
    side_effect = result if isinstance(result, Exception) else None
    return patch(
        "steps.backfill_example.fetch_from_api",
        return_value=None if side_effect else result,
        side_effect=side_effect,
    )


def backfill_files(s3: S3Client) -> list[str]:
    return s3.glob(SPEC.glob(DAY, BACKFILL_GLOB))


def written(s3: S3Client) -> pl.DataFrame:
    return s3.read_parquet([OUTPUT_KEY], dataset=DATASET)


@pytest.fixture
def prior_run(s3) -> pl.DataFrame:
    """A prior run that left two shards: its output plus one this run will not rewrite."""
    with fetching(sample_records()):
        backfill_day(DAY, s3, on_empty=KEEP)
    s3.write_parquet(written(s3).head(1), STALE_SHARD, dataset=DATASET)
    return written(s3)


def test_backfill_day_run_twice_gives_same_frame_and_deletes_prior_files(s3, prior_run):
    with fetching(sample_records()):
        count = backfill_day(DAY, s3, on_empty=KEEP)

    assert count == 3
    assert backfill_files(s3) == [OUTPUT_KEY]  # the stale shard of the prior run is gone
    assert written(s3).equals(prior_run)


def test_backfill_day_with_duplicate_records_writes_one_row_per_key(s3):
    overlap = [record("1"), record("2"), record("1")]  # a pagination boundary

    with fetching(overlap):
        count = backfill_day(DAY, s3, on_empty=KEEP)

    assert count == 2
    assert written(s3)["id"].to_list() == ["1", "2"]


def test_backfill_day_with_unordered_records_writes_rows_sorted_by_natural_key(s3):
    with fetching(sample_records()):
        backfill_day(DAY, s3, on_empty=KEEP)

    assert written(s3)["id"].to_list() == ["1", "2", "3"]


def test_backfill_day_with_empty_source_and_keep_policy_leaves_prior_files(s3, prior_run):
    with fetching([]):
        count = backfill_day(DAY, s3, on_empty=KEEP)

    assert count == 0
    assert backfill_files(s3) == [OUTPUT_KEY, STALE_SHARD]
    assert written(s3).equals(prior_run)


def test_backfill_day_with_empty_source_and_clear_policy_empties_and_marks_partition(s3, prior_run):
    with fetching([]):
        count = backfill_day(DAY, s3, on_empty=CLEAR)

    df, missing = s3.read_days(DATASET, [DAY])
    assert count == 0
    assert backfill_files(s3) == []
    assert (len(df), missing) == (0, [])  # complete and empty, not missing


def test_backfill_day_with_empty_source_and_no_prior_output_under_keep_writes_nothing(s3):
    with fetching([]):
        backfill_day(DAY, s3, on_empty=KEEP)

    assert backfill_files(s3) == []
    assert not s3.exists(success_marker(SPEC.prefix(DAY)))


def test_backfill_day_with_optional_field_absent_in_every_row_writes_registered_schema(s3):
    without_title = [{k: v for k, v in r.items() if k != "title"} for r in sample_records()]

    with fetching(without_title):
        backfill_day(DAY, s3, on_empty=KEEP)

    assert written(s3).schema == SCHEMAS[DATASET]
    assert written(s3)["title"].null_count() == 3


@pytest.mark.parametrize("policy", [KEEP, CLEAR])
def test_backfill_day_when_fetch_fails_keeps_prior_files(s3, prior_run, policy):
    with fetching(TimeoutError("source down")), pytest.raises(TimeoutError):
        backfill_day(DAY, s3, on_empty=policy)

    assert backfill_files(s3) == [OUTPUT_KEY, STALE_SHARD]
    assert written(s3).equals(prior_run)


def test_backfill_day_when_write_fails_restores_prior_files(s3, prior_run, monkeypatch):
    def failing_write(*args, **kwargs):
        raise OSError("store unreachable")

    monkeypatch.setattr(s3, "write_parquet", failing_write)

    with fetching([record("9", 90.0)]), pytest.raises(OSError, match="store unreachable"):
        backfill_day(DAY, s3, on_empty=KEEP)

    monkeypatch.undo()
    assert backfill_files(s3) == [OUTPUT_KEY, STALE_SHARD]
    assert written(s3).equals(prior_run)


def test_backfill_day_when_control_total_differs_fails_and_restores_prior_files(s3, prior_run):
    with (
        fetching([record("9", 90.0)]),
        patch("steps.backfill_example._source_total", return_value=91.0),
        pytest.raises(ControlTotalError, match="source 91.0, output 90.0"),
    ):
        backfill_day(DAY, s3, on_empty=KEEP)

    assert backfill_files(s3) == [OUTPUT_KEY, STALE_SHARD]
    assert written(s3).equals(prior_run)


def test_backfill_day_with_duplicates_compares_control_total_on_distinct_keys(s3):
    with fetching([record("1", 10.0), record("1", 10.0), record("2", 5.5)]):
        backfill_day(DAY, s3, on_empty=KEEP)

    assert written(s3)["amount"].sum() == 15.5


def test_backfill_day_with_dry_run_touches_nothing(s3, prior_run):
    with fetching([record("9", 90.0)]):
        count = backfill_day(DAY, s3, on_empty=CLEAR, dry_run=True)

    assert count == 1
    assert backfill_files(s3) == [OUTPUT_KEY, STALE_SHARD]
    assert written(s3).equals(prior_run)


def test_backfill_day_when_partition_lock_is_held_fails_and_touches_nothing(s3, prior_run):
    with step_lock(backfill_example.STEP, DAY.isoformat()):
        with fetching([record("9", 90.0)]), pytest.raises(LockHeldError):
            backfill_day(DAY, s3, on_empty=KEEP)

    assert written(s3).equals(prior_run)


def test_backfill_day_with_null_in_required_column_fails_and_keeps_prior_files(s3, prior_run):
    with fetching([record("9", 90.0, source=None)]), pytest.raises(ValueError, match="nulls"):
        backfill_day(DAY, s3, on_empty=KEEP)

    assert written(s3).equals(prior_run)


def test_main_over_two_days_writes_one_partition_per_day(s3):
    argv = ["--start-date", "2026-03-01", "--end-date", "2026-03-02"]

    with fetching(sample_records()), patch.object(S3Client, "from_config", return_value=s3):
        exit_code = backfill_example.main(argv)

    _, missing = s3.read_days(DATASET, [DAY, date(2026, 3, 2)])
    assert exit_code == 0
    assert missing == []


def test_main_with_dry_run_flag_writes_nothing(s3):
    argv = ["--start-date", "2026-03-01", "--end-date", "2026-03-01", "--dry-run"]

    with fetching(sample_records()), patch.object(S3Client, "from_config", return_value=s3):
        backfill_example.main(argv)

    assert backfill_files(s3) == []
