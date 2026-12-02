"""Does a series deviate in a detection window: the test of the train-day profile
(`scoring.train_profile`, `just train-profile`).

Offline and label-aware: it describes the train days, tunes nothing, and no component under
test reads it. It lives on the scoring side because only scoring code reads the labels
(`rca-evaluation` rule 2), and apart from `scoring.detection`, which defines the metrics.

The test, fixed before any result was read (2026-12-02):

- The window of a t0 is its detection window, `[t0 - WINDOW_BEFORE_T0, t0 + WINDOW_AFTER_T0]`,
  both bounds included (the scoring module's constants). A control window is the window of a
  pseudo t0 drawn in the normal period (`control_t0s`).
- The reference of a series is its points in the `REFERENCE_SPAN` before the window's start,
  minus the excluded intervals (the caller passes every labelled detection window). Only the
  past is read, and nothing is filled in: irregular sampling is taken as it comes.
- Its centre is the reference median; its scale `MAD_TO_SIGMA` x the median absolute
  deviation. With a MAD of 0 (a series flat most of the time), the scale is
  `MEAN_AD_TO_SIGMA` x the mean absolute deviation from the median; when that is 0 too, the
  reference is constant: the series is not scored (`CONSTANT`) and whether a window point
  differs from the constant is reported apart (`level_change`).
- A series with fewer than `MIN_REFERENCE_POINTS` reference points is `SPARSE`, one with no
  point in the window `NO_POINT`: neither is scored.
- A scored series deviates at a threshold when one window point has a robust z
  `|value - median| / scale` at or above it. Its delay is the time of the first such point
  minus t0. The thresholds `Z_THRESHOLDS` are reported side by side, none chosen.
"""

import re
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from enum import StrEnum

import numpy as np
import polars as pl

from scoring.detection import WINDOW_AFTER_T0, WINDOW_BEFORE_T0

REFERENCE_SPAN = timedelta(hours=3)
MIN_REFERENCE_POINTS = 10
Z_THRESHOLDS = (5.0, 10.0, 20.0)
# The factors that make the MAD and the mean absolute deviation estimate the standard
# deviation of normal data: a robust z then reads like a z-score.
MAD_TO_SIGMA = 1.4826
MEAN_AD_TO_SIGMA = 1.2533
# Control windows: how many per incident, how far from every labelled window, the seed.
CONTROLS_PER_INCIDENT = 20
CONTROL_MARGIN = timedelta(minutes=30)
CONTROL_SEED = 42
_GRID = timedelta(minutes=1)  # t0 is on the minute in the labels

# The columns of a frame of points: one row per (series, time).
SERIES, TIME, VALUE = "series", "time", "value"

Interval = tuple[datetime, datetime]  # both bounds included


class SeriesStatus(StrEnum):
    SCORED = "scored"
    SPARSE = "sparse"
    CONSTANT = "constant"
    NO_POINT = "no_point"


# The series a reason names, by substrings of the KPI names of the train days (`kpi_name` of
# `metric_container`). Built from the names read on 2021-03-04..07; the report prints how many
# KPI names each pattern matches on each component kind.
_CPU = ("OSLinux-CPU_", "(used_cpu")
_MEMORY = (
    "OSLinux-OSLinux_MEMORY_",
    "OSLinux-OSLinux_SWAP_",
    "_PROCPPMem",
    "(used_memory",
    "(mem_fragmentation",
)
_NETWORK = ("OSLinux-OSLinux_NETWORK_",)
_JVM_HEAP = ("JVM-Memory_", "Tomcat-MEMORY_")
REASON_KPI_PATTERNS: dict[str, tuple[str, ...]] = {
    "high CPU usage": _CPU,
    "high memory usage": _MEMORY,
    "high disk I/O read usage": ("OSLinux-OSLinux_LOCALDISK_",),
    "high disk space usage": ("OSLinux-OSLinux_FILESYSTEM_", "OSLinux-OSLinux_FILE_"),
    "network latency": _NETWORK,
    "network packet loss": _NETWORK,
    "JVM Out of Memory (OOM) Heap": _JVM_HEAP,
    # Tomcat has no JVM CPU series: the host's CPU stands in beside the JVM's own.
    "high JVM CPU load": ("_JVM_CPULoad", *_CPU),
}


def window_of(t0: datetime) -> Interval:
    """The detection window of `t0`, both bounds included."""
    return t0 - WINDOW_BEFORE_T0, t0 + WINDOW_AFTER_T0


def component_kind(component: str) -> str:
    """`Tomcat01` -> `Tomcat`: the component's name without its trailing number."""
    return re.sub(r"\d+$", "", component)


def reason_patterns(reason: str) -> tuple[str, ...]:
    """The KPI name substrings of `reason`. Raises `ValueError` for a reason off the list."""
    if reason not in REASON_KPI_PATTERNS:
        raise ValueError(
            f"Reason {reason!r} has no series. Expected one of {list(REASON_KPI_PATTERNS)}"
        )
    return REASON_KPI_PATTERNS[reason]


def is_reason_series(reason: str) -> pl.Expr:
    """True for the rows whose `series` is a KPI the reason names."""
    return pl.col(SERIES).str.contains_any(list(reason_patterns(reason)))


def first_over_column(threshold: float) -> str:
    return f"first_over_{threshold:g}"


def _reference(points: pl.DataFrame, start: datetime, excluded: Sequence[Interval]) -> pl.DataFrame:
    """The points of the `REFERENCE_SPAN` before `start`, the excluded intervals taken out."""
    reference_start = start - REFERENCE_SPAN
    reference = points.filter(pl.col(TIME) >= reference_start, pl.col(TIME) < start)
    near = [(lo, hi) for lo, hi in excluded if hi >= reference_start and lo < start]
    if near:
        inside = pl.any_horizontal([pl.col(TIME).is_between(lo, hi) for lo, hi in near])
        reference = reference.filter(~inside)
    return reference


def _reference_stats(reference: pl.DataFrame) -> pl.DataFrame:
    spread = (pl.col(VALUE) - pl.col(VALUE).median()).abs()
    stats = reference.group_by(SERIES).agg(
        pl.len().alias("n_reference"),
        pl.col(VALUE).median().alias("median"),
        spread.median().alias("mad"),
        spread.mean().alias("mean_ad"),
    )
    scale = (
        pl.when(pl.col("mad") > 0)
        .then(pl.col("mad") * MAD_TO_SIGMA)
        .when(pl.col("mean_ad") > 0)
        .then(pl.col("mean_ad") * MEAN_AD_TO_SIGMA)
        .otherwise(None)
    )
    return stats.with_columns(scale.alias("scale")).drop("mad", "mean_ad")


def _window_stats(window: pl.DataFrame, stats: pl.DataFrame) -> pl.DataFrame:
    scored = window.join(stats, on=SERIES, how="inner", validate="m:1")
    z = ((pl.col(VALUE) - pl.col("median")).abs() / pl.col("scale")).alias("z")
    firsts = [
        pl.col(TIME).filter(pl.col("z") >= threshold).min().alias(first_over_column(threshold))
        for threshold in Z_THRESHOLDS
    ]
    return (
        scored.with_columns(z)
        .group_by(SERIES)
        .agg(
            pl.len().alias("n_window"),
            pl.col("z").max().alias("max_z"),
            (pl.col(VALUE) != pl.col("median")).any().alias("level_change"),
            *firsts,
        )
    )


def series_deviations(
    points: pl.DataFrame, t0: datetime, excluded: Sequence[Interval]
) -> pl.DataFrame:
    """One row per series of `points` (columns `SERIES`, `TIME`, `VALUE`) for the window of
    `t0`: its status, reference and window counts, the largest robust z, whether a constant
    reference was left, and per threshold the time of the first point at or above it."""
    # Polars compares instants of one time zone only: the frames are in UTC.
    start, end = (moment.astimezone(UTC) for moment in window_of(t0))
    excluded = [(lo.astimezone(UTC), hi.astimezone(UTC)) for lo, hi in excluded]
    stats = _reference_stats(_reference(points, start, excluded))
    window = points.filter(pl.col(TIME).is_between(start, end))
    every = points.select(SERIES).unique()
    joined = every.join(stats, on=SERIES, how="left", validate="1:1").join(
        _window_stats(window, stats), on=SERIES, how="left", validate="1:1"
    )
    n_reference = pl.col("n_reference").fill_null(0)
    status = (
        pl.when(n_reference < MIN_REFERENCE_POINTS)
        .then(pl.lit(SeriesStatus.SPARSE.value))
        .when(pl.col("n_window").fill_null(0) == 0)
        .then(pl.lit(SeriesStatus.NO_POINT.value))
        .when(pl.col("scale").is_null())
        .then(pl.lit(SeriesStatus.CONSTANT.value))
        .otherwise(pl.lit(SeriesStatus.SCORED.value))
    )
    is_constant = pl.col("status") == SeriesStatus.CONSTANT.value
    return (
        joined.with_columns(status.alias("status"), n_reference.alias("n_reference"))
        .with_columns(
            pl.col("n_window").fill_null(0),
            (pl.col("level_change").fill_null(False) & is_constant).alias("level_change"),
        )
        .sort(SERIES)
    )


def control_t0s(
    day: Interval, avoid: Sequence[Interval], count: int, rng: np.random.Generator
) -> list[datetime]:
    """Up to `count` pseudo t0s on the minute grid of `day` (`[start, end)`), sorted: each
    one's window lies inside the day and at least `CONTROL_MARGIN` from every interval of
    `avoid`. Drawn without replacement; every candidate when there are fewer."""
    day_start, day_end = day
    first = day_start + WINDOW_BEFORE_T0
    steps = int((day_end - WINDOW_AFTER_T0 - first) / _GRID)
    candidates = np.array([first + k * _GRID for k in range(steps)], dtype=object)
    if len(candidates) == 0:
        return []
    keep = np.ones(len(candidates), dtype=bool)
    for lo, hi in avoid:
        clear_before = candidates + WINDOW_AFTER_T0 + CONTROL_MARGIN <= lo
        clear_after = candidates - WINDOW_BEFORE_T0 - CONTROL_MARGIN >= hi
        keep &= clear_before | clear_after
    allowed = candidates[keep]
    if len(allowed) <= count:
        return list(allowed)
    return sorted(rng.choice(allowed, size=count, replace=False))
