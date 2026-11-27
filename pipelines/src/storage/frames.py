"""Frame operations that lose or multiply rows silently unless they are counted."""

import math
from collections.abc import Sequence
from typing import Literal

import polars as pl
from polars._typing import JoinStrategy, PolarsDataType

from utils.logging import get_logger

logger = get_logger(__name__)

JoinCardinality = Literal["1:1", "1:m", "m:1", "m:m"]


class ControlTotalError(RuntimeError):
    """The output does not add up to the source."""


def checked_join(  # noqa: PLR0913 - mirrors DataFrame.join, every argument is required
    left: pl.DataFrame,
    right: pl.DataFrame,
    *,
    on: str | Sequence[str],
    how: JoinStrategy,
    validate: JoinCardinality,
) -> pl.DataFrame:
    """Join with a declared cardinality: Polars raises when the keys do not honour it."""
    joined = left.join(right, on=on, how=how, validate=validate)
    logger.info(
        "Join %s on %s (%s): left %d rows, right %d rows, output %d rows",
        how,
        on,
        validate,
        len(left),
        len(right),
        len(joined),
    )
    return joined


def cast_counting_nulls(
    df: pl.DataFrame, column: str, dtype: PolarsDataType
) -> tuple[pl.DataFrame, int]:
    """Non-strict cast of one column. Returns the frame and the number of nulls it created."""
    nulls_before = df[column].null_count()
    casted = df.with_columns(pl.col(column).cast(dtype, strict=False))
    n_created = casted[column].null_count() - nulls_before
    if n_created:
        logger.warning(
            "Cast of %s to %s turned %d of %d values into null", column, dtype, n_created, len(df)
        )
    return casted, n_created


def check_control_total(
    label: str, source_total: float, output_total: float, *, rel_tol: float = 1e-9
) -> None:
    """Raise when a measure summed at the source differs from the same sum in the output."""
    # isclose is False for NaN on either side, which is the wanted answer.
    if not math.isclose(source_total, output_total, rel_tol=rel_tol, abs_tol=rel_tol):
        raise ControlTotalError(
            f"Control total '{label}' does not match: source {source_total}, output {output_total}"
        )
    logger.info("Control total '%s' matches: %s", label, output_total)
