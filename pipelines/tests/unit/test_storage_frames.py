import logging

import polars as pl
import pytest

from storage.frames import (
    ControlTotalError,
    cast_counting_nulls,
    check_control_total,
    checked_join,
)

ITEMS = pl.DataFrame({"id": ["1", "2", "3"], "owner": ["a", "a", "b"]})
OWNERS = pl.DataFrame({"owner": ["a", "b"], "team": ["x", "y"]})


def test_checked_join_with_honoured_cardinality_joins_and_logs_row_counts(caplog):
    with caplog.at_level(logging.INFO, logger="storage.frames"):
        joined = checked_join(ITEMS, OWNERS, on="owner", how="left", validate="m:1")

    assert len(joined) == 3
    assert "left 3 rows, right 2 rows, output 3 rows" in caplog.text


def test_checked_join_with_duplicated_right_key_raises_instead_of_multiplying_rows():
    duplicated = pl.concat([OWNERS, OWNERS.head(1)])

    with pytest.raises(pl.exceptions.ComputeError, match="m:1"):
        checked_join(ITEMS, duplicated, on="owner", how="left", validate="m:1")


def test_cast_counting_nulls_with_castable_values_creates_none():
    df = pl.DataFrame({"n": ["1", "2", None]})

    casted, n_created = cast_counting_nulls(df, "n", pl.Int64)

    assert casted["n"].to_list() == [1, 2, None]
    assert n_created == 0


def test_cast_counting_nulls_with_uncastable_values_counts_only_the_new_nulls(caplog):
    df = pl.DataFrame({"n": ["1", "oops", None, "x"]})

    with caplog.at_level(logging.WARNING, logger="storage.frames"):
        casted, n_created = cast_counting_nulls(df, "n", pl.Int64)

    assert casted["n"].to_list() == [1, None, None, None]
    assert n_created == 2
    assert "turned 2 of 4 values into null" in caplog.text


def test_check_control_total_with_equal_totals_passes():
    check_control_total("amount", 0.1 + 0.2, 0.3)


def test_check_control_total_with_different_totals_raises():
    with pytest.raises(ControlTotalError, match="source 30.0, output 20.0"):
        check_control_total("amount", 30.0, 20.0)


def test_check_control_total_with_nan_output_raises():
    with pytest.raises(ControlTotalError):
        check_control_total("amount", 30.0, float("nan"))
