"""Reference gate: keep the rows whose score reaches a threshold. FAIL-OPEN."""

import polars as pl

from utils.logging import get_logger

logger = get_logger(__name__)


def score_rows(df: pl.DataFrame) -> pl.Series:
    """One float score per row. Stub: the project loads its model and scores here."""
    raise NotImplementedError("No scorer wired")


def apply_gate(df: pl.DataFrame, threshold: float) -> tuple[pl.DataFrame, int]:
    """Keep-gate. FAIL-OPEN: on any failure, keep the rows and log loudly.

    Returns the kept rows and the number of rows kept WITHOUT being gated: the caller adds
    that number to the step's stats, so an anomaly check can fire on it.
    """
    try:
        scores = score_rows(df)  # inside the try: scoring fails as often as loading
        if len(scores) != len(df):
            # filter() broadcasts a one-value mask: one score would gate every row.
            raise ValueError(f"{len(scores)} scores for {len(df)} rows")
        # NaN, infinities and null carry no decision. Polars orders NaN above every number,
        # so a NaN would pass `>=` by accident of the library, not by policy.
        is_usable = scores.is_finite().fill_null(False)
        n_ungated = int((~is_usable).sum())
        if n_ungated:
            logger.error("ANOMALY: %d unusable scores, failing open for those rows", n_ungated)
        keep = ((scores >= threshold) & is_usable) | ~is_usable
        return df.filter(keep), n_ungated
    except Exception:
        logger.error(
            "ANOMALY: gate failed, failing open on %d ungated rows", len(df), exc_info=True
        )
        return df, len(df)
