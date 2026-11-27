from datetime import UTC, date, datetime

import pytest

from config import get_config
from storage import paths

DAY = date(2026, 3, 1)


@pytest.fixture
def paris_partitions(monkeypatch):
    monkeypatch.setenv("SHELKYR_PARTITION_TIMEZONE", "Europe/Paris")
    get_config.cache_clear()
    yield
    get_config.cache_clear()


def test_day_prefix_with_day_only_is_zero_padded():
    assert paths.day_prefix("bronze", "items", DAY) == "bronze/items/year=2026/month=03/day=01"


def test_day_prefix_with_hour_appends_hour_partition():
    assert paths.day_prefix("silver", "items", DAY, hour=7).endswith("/day=01/hour=07")


def test_day_prefix_with_unknown_layer_raises():
    with pytest.raises(ValueError, match="Unknown layer"):
        paths.day_prefix("platinum", "items", DAY)  # type: ignore[arg-type]


def test_day_prefix_with_hour_out_of_range_raises():
    with pytest.raises(ValueError, match="Invalid hour"):
        paths.day_prefix("bronze", "items", DAY, hour=24)


def test_backfill_filename_for_source_matches_backfill_glob():
    name = paths.backfill_filename("items")

    assert name == "backfill_items.snappy.parquet"
    assert name.startswith(paths.BACKFILL_GLOB.split("*")[0])


def test_backup_key_for_data_key_is_outside_every_layer():
    backup = paths.backup_key("bronze/items/year=2026/month=03/day=01/a.parquet")

    assert not backup.startswith(paths.LAYERS)


def test_partition_date_late_utc_evening_lands_on_next_day_in_project_timezone(paris_partitions):
    late_evening_utc = datetime(2026, 3, 1, 23, 30, tzinfo=UTC)

    assert paths.partition_date(late_evening_utc) == date(2026, 3, 2)


def test_partition_date_with_naive_datetime_raises():
    with pytest.raises(ValueError, match="Naive datetime"):
        paths.partition_date(datetime(2026, 3, 1, 12, 0))


def test_iter_days_over_range_includes_both_ends():
    assert list(paths.iter_days(DAY, date(2026, 3, 3))) == [DAY, date(2026, 3, 2), date(2026, 3, 3)]


def test_iter_days_with_end_before_start_raises():
    with pytest.raises(ValueError, match="before start"):
        list(paths.iter_days(DAY, date(2026, 2, 28)))
