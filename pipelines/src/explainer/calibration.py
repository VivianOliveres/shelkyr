"""How unusual the window after a trigger is, per component and family: the control-window
method of the explainer (`.claude/decisions/architecture.md`, 2026-12-18, "The first
explainer ranks components by the detector's rule decisions, then by calibrated cause
families...").

The hand values of the method are here and only here (`hand_values`), logged with every fit
and every result:

- The score of a series at a trigger T read up to R: the largest robust z, on the side of its
  `direction` (`explainer.families`), of its points with time in `(T - TRIGGER_LEAD, R]`,
  against its points in `[T - REFERENCE_SPAN, T - TRIGGER_LEAD]`: their median, and a scale
  that is the largest of `MAD_TO_SIGMA` x their median absolute deviation, `MEAN_AD_TO_SIGMA`
  x their mean absolute deviation, `SCALE_FLOOR` x the absolute median, and 1e-9; a series
  with under `MIN_REFERENCE_POINTS` reference points has no score. A z is capped at `Z_CAP`.
  The score of a family on a component is the largest of its series'.
- Its calibration (`Calibration.judge`), against the scores of the same component, family and
  wait at control times of the normal period of the train days (fitted by
  `steps.fit_family_calibration`, every `CONTROL_SPACING`, at least `CONTROL_MARGIN` from any
  incident's detection window and listed abnormal window): `p`, (1 + the controls scoring at
  or above) / (1 + the controls); `excess`, the score over the `EXCESS_QUANTILE` quantile of
  the controls (linear interpolation; a quantile under 1e-9 counts as 1e-9). A family with no
  control score has neither: it is not evidence.
- A family is abnormal at `p <= P_ABNORMAL`.
- A container series is a counter (read as a rate, `explainer.families`) when the train days
  give it at least `MIN_COUNTER_STEPS` steps, at most `MAX_NEGATIVE_SHARE` of them negative
  and at least `MIN_POSITIVE_SHARE` positive.

The normal state (kind `family_calibration`) holds, per (component, family, wait), the sorted
control scores (payload `family_controls.v1`, series `<family>@<wait>s`, with the scoring hand
values they were computed with), and one row per counter series (payload `counter_series.v1`,
series its `kpi_name`). Loading a version whose scoring hand values differ from this module's
raises `CalibrationMismatchError`: its controls would be read against other scores.

Frames in, frames out: the fit reads and writes, the explainer loads. Never a label.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl

from explainer.families import COUNTERS_SCHEMA, Direction
from explainer.telemetry import instant
from scoring.visibility import MAD_TO_SIGMA, MEAN_AD_TO_SIGMA

KIND = "family_calibration"
CONTROLS_PAYLOAD = "family_controls.v1"
COUNTER_PAYLOAD = "counter_series.v1"

# The hand values (the module docstring). From the train-day study of 2026-12-18; never tuned.
REFERENCE_SPAN = timedelta(minutes=60)
# A trigger time is a second; its minute's readings stand after it.
TRIGGER_LEAD = timedelta(seconds=60)
MIN_REFERENCE_POINTS = 5
SCALE_FLOOR = 0.01
Z_CAP = 1000.0
SCALE_EPSILON = 1e-9
CONTROL_SPACING = timedelta(minutes=5)
CONTROL_MARGIN = timedelta(minutes=30)
P_ABNORMAL = 0.01
EXCESS_QUANTILE = 0.99
MIN_COUNTER_STEPS = 20
MAX_NEGATIVE_SHARE = 0.01
MIN_POSITIVE_SHARE = 0.30

SCORES_SCHEMA = pl.Schema({"component": pl.String, "family": pl.String, "score": pl.Float64})
SERIES_SCORES_SCHEMA = pl.Schema(
    {"component": pl.String, "family": pl.String, "series": pl.String, "score": pl.Float64}
)
_SERIES = ["component", "family", "series", "direction"]
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


class CalibrationMismatchError(ValueError):
    """A normal state of controls scored with other hand values, or of another shape."""


def scoring_values() -> dict[str, float | int]:
    """The hand values a score depends on: a calibration is valid with these only."""
    return {
        "reference_span_s": REFERENCE_SPAN.total_seconds(),
        "trigger_lead_s": TRIGGER_LEAD.total_seconds(),
        "min_reference_points": MIN_REFERENCE_POINTS,
        "scale_floor": SCALE_FLOOR,
        "z_cap": Z_CAP,
        "mad_to_sigma": MAD_TO_SIGMA,
        "mean_ad_to_sigma": MEAN_AD_TO_SIGMA,
    }


def hand_values() -> dict[str, float | int]:
    """Every hand value of the method, as logged."""
    return {
        **scoring_values(),
        "control_spacing_s": CONTROL_SPACING.total_seconds(),
        "control_margin_s": CONTROL_MARGIN.total_seconds(),
        "p_abnormal": P_ABNORMAL,
        "excess_quantile": EXCESS_QUANTILE,
        "min_counter_steps": MIN_COUNTER_STEPS,
        "max_negative_share": MAX_NEGATIVE_SHARE,
        "min_positive_share": MIN_POSITIVE_SHARE,
    }


def counter_series(steps: pl.DataFrame) -> pl.DataFrame:
    """The rows of `steps` (`explainer.families.counter_steps`, summed over the days fitted)
    that are counters, sorted by component and series."""
    counter = (
        (pl.col("steps") >= MIN_COUNTER_STEPS)
        & (pl.col("negative") <= MAX_NEGATIVE_SHARE * pl.col("steps"))
        & (pl.col("positive") >= MIN_POSITIVE_SHARE * pl.col("steps"))
    )
    return steps.filter(counter).sort("component", "series")


def window_scores(
    points: pl.DataFrame, trigger_time: datetime, read_until: datetime
) -> pl.DataFrame:
    """`SCORES_SCHEMA`: the score of each family of each component at the trigger, the largest
    of its series' (`series_scores`)."""
    return (
        series_scores(points, trigger_time, read_until)
        .group_by("component", "family")
        .agg(pl.col("score").max())
        .cast(SCORES_SCHEMA)
        .sort("component", "family")
    )


def series_scores(
    points: pl.DataFrame, trigger_time: datetime, read_until: datetime
) -> pl.DataFrame:
    """`SERIES_SCORES_SCHEMA`: the score of each series at the trigger, from `points`
    (`POINTS_SCHEMA`, sorted by time) up to `read_until` (the module docstring)."""
    at = pl.col("at")
    lead = instant(trigger_time - TRIGGER_LEAD)
    times = points["at"].dt.epoch("ms")
    first = times.search_sorted(_epoch_ms(trigger_time - REFERENCE_SPAN), side="left")
    last = times.search_sorted(_epoch_ms(read_until), side="right")
    near = points.slice(first, max(last - first, 0))
    deviation = (pl.col("value") - pl.col("value").median()).abs()
    reference = (
        near.filter(at <= lead)
        .group_by(_SERIES)
        .agg(
            pl.len().alias("points"),
            pl.col("value").median().alias("median"),
            deviation.median().alias("mad"),
            deviation.mean().alias("mean_ad"),
        )
        .filter(pl.col("points") >= MIN_REFERENCE_POINTS)
        .with_columns(
            pl.max_horizontal(
                MAD_TO_SIGMA * pl.col("mad"),
                MEAN_AD_TO_SIGMA * pl.col("mean_ad"),
                SCALE_FLOOR * pl.col("median").abs(),
                pl.lit(SCALE_EPSILON),
            ).alias("scale")
        )
    )
    z = (pl.col("value") - pl.col("median")) / pl.col("scale")
    sided = (
        pl.when(pl.col("direction") == Direction.UP.value)
        .then(z)
        .when(pl.col("direction") == Direction.DOWN.value)
        .then(-z)
        .otherwise(z.abs())
    )
    return (
        near.filter(at > lead)
        .join(reference, on=_SERIES, how="inner", validate="m:1")
        .group_by("component", "family", "series")
        .agg(sided.clip(upper_bound=Z_CAP).max().alias("score"))
        .cast(SERIES_SCORES_SCHEMA)
        .sort("component", "family", "series")
    )


def _epoch_ms(moment: datetime) -> int:
    """An aware instant in ms since the epoch, exactly."""
    return (moment - _EPOCH) // timedelta(milliseconds=1)


def wait_seconds(trigger_time: datetime, read_until: datetime) -> int:
    """The wait of a read, in whole seconds; `ValueError` for another duration."""
    wait = read_until - trigger_time
    if wait < timedelta(0) or wait % timedelta(seconds=1):
        raise ValueError(f"Wait {wait}: expected a whole number of seconds, at or above 0")
    return int(wait.total_seconds())


@dataclass(frozen=True)
class Calibration:
    """A fitted normal state of kind `KIND`: per (component, family, wait in seconds), the
    sorted control scores; the counter series (`COUNTERS_SCHEMA`)."""

    version_id: str
    fitted_on: tuple[date, ...]
    controls: Mapping[tuple[str, str, int], np.ndarray]
    counters: pl.DataFrame

    @property
    def waits(self) -> tuple[int, ...]:
        return tuple(sorted({wait for _c, _f, wait in self.controls}))

    def judge(self, scores: pl.DataFrame, wait_s: int) -> pl.DataFrame:
        """`scores` (`SCORES_SCHEMA`) with `p` and `excess` against the controls of the same
        component, family and wait; a family without controls is dropped. The scores of single
        series (`SERIES_SCORES_SCHEMA`) are judged the same way, against the controls of their
        FAMILY: `p` is then the share of the controls where any series of the family scored as
        high, never lower than the series' own would be; the version holds none per series. Raises
        `ValueError` for a wait the version was not fitted at."""
        if wait_s not in self.waits:
            raise ValueError(
                f"Wait {wait_s} s: expected one of {list(self.waits)} s, the waits "
                f"{self.version_id} was fitted at"
            )
        rows = []
        for *of, score in scores.iter_rows():
            controls = self.controls.get((of[0], of[1], wait_s))
            if controls is None or not controls.size:
                continue
            at_or_above = controls.size - int(np.searchsorted(controls, score, side="left"))
            p = (1 + at_or_above) / (1 + controls.size)
            quantile = float(np.quantile(controls, EXCESS_QUANTILE))
            rows.append((*of, score, p, score / max(quantile, SCALE_EPSILON)))
        schema = {**scores.schema, "p": pl.Float64, "excess": pl.Float64}
        return pl.DataFrame(rows, schema=schema, orient="row")


def controls_series(family: str, wait_s: int) -> str:
    return f"{family}@{wait_s}s"


def calibration_rows(
    version_id: str, control_scores: pl.DataFrame, counters: pl.DataFrame
) -> list[tuple[str, str, str, str, dict[str, Any]]]:
    """The `normal_state` rows of a fit, the payload as a dict: per (component, family,
    wait_s) of `control_scores` (`component`, `family`, `wait_s`, `score`, one row per
    control time scored) its sorted scores; per counter, its steps (`counter_steps`'
    columns). Sorted by component and series."""
    grouped = control_scores.group_by("component", "family", "wait_s").agg(
        pl.col("score").sort().alias("scores")
    )
    rows = [
        (
            version_id,
            component,
            controls_series(family, wait_s),
            CONTROLS_PAYLOAD,
            {"family": family, "wait_s": wait_s, "scores": scores, "scoring": scoring_values()},
        )
        for component, family, wait_s, scores in grouped.iter_rows()
    ]
    rows += [
        (
            version_id,
            component,
            series,
            COUNTER_PAYLOAD,
            {"steps": steps, "negative_steps": negative, "positive_steps": positive},
        )
        for component, series, steps, negative, positive in counters.select(
            "component", "series", "steps", "negative", "positive"
        ).iter_rows()
    ]
    return sorted(rows, key=lambda row: (row[1], row[2]))


def calibration_of(
    version_id: str, days: Sequence[date], rows: Iterable[tuple[str, str, str, dict[str, Any]]]
) -> Calibration:
    """The calibration of a version's rows (`component`, `series`, `payload_kind`,
    `payload`). Raises `CalibrationMismatchError` for a row of another payload kind or
    controls scored with other hand values."""
    controls: dict[tuple[str, str, int], np.ndarray] = {}
    counters = []
    for component, series, payload_kind, payload in rows:
        if payload_kind == COUNTER_PAYLOAD:
            counters.append((component, series))
        elif payload_kind == CONTROLS_PAYLOAD:
            if payload["scoring"] != scoring_values():
                raise CalibrationMismatchError(
                    f"{version_id}: controls of {component}/{series} scored with "
                    f"{payload['scoring']}. Expected {scoring_values()}: refit the calibration"
                )
            key = (component, payload["family"], int(payload["wait_s"]))
            controls[key] = np.sort(np.asarray(payload["scores"], dtype=np.float64))
        else:
            raise CalibrationMismatchError(
                f"{version_id}: row {component}/{series} of payload kind {payload_kind!r}. "
                f"Expected {CONTROLS_PAYLOAD} or {COUNTER_PAYLOAD}"
            )
    frame = pl.DataFrame(counters, schema=COUNTERS_SCHEMA, orient="row")
    return Calibration(version_id, tuple(days), controls, frame)
