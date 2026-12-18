"""Fit the calibration of the rules explainer's evidence families on the normal period of train
days: a normal state of kind `family_calibration` (`.claude/decisions/architecture.md`,
2026-12-18, "The first explainer ranks components by the detector's rule decisions, then by
calibrated cause families, and names the reason from a fixed rule table"). The method and its
hand values: `explainer.calibration`; the families: `explainer.families`.

1. Counters: per container series of a component of the closed list, its steps on the days
   fitted (each day apart, summed), and the series that only grow (`counter_series`).
2. Control times, per day: every `CONTROL_SPACING` from the start of the day (from
   `REFERENCE_SPAN` after it when the day before is not a day of the dataset: no reference
   hour before), while `t + WINDOW_BEFORE_T0 + WINDOW_AFTER_T0` is at or before the end of
   the day. A control stands for a trigger at t: it is kept when the detection window an
   incident at t would have, `[t - WINDOW_BEFORE_T0, t + WINDOW_AFTER_T0]`, meets no
   incident's detection window widened by `CONTROL_MARGIN` on both sides, no exclusion
   window, and no listed abnormal window (`ml.abnormal_windows`, any component) widened by
   `CONTROL_MARGIN`. The study of 2026-12-18 counted 491 on the four train days.
3. Scores: the telemetry of the day is read from `LOOKBACK` before its first control to the
   last control plus the longest wait (`explainer.telemetry`, the day before included when it
   is a day of the dataset, a train day like every day read); its family points are computed
   once (`explainer.families`, whose points up to an instant do not depend on how far the
   read went), then the window score of every family at each control and each wait of
   `scoring.supplied_trigger.WAITS` (`window_scores`), as the explainer computes them at a
   trigger.

Reads: bronze `metric_container`, `trace_span` and `log_service` of the days fitted and the day
before each when it is a day of the dataset, one day at a time, every partition listed before
it is read. The labels and the exclusions through their readers, and the abnormal window file
through its reader: this offline step is label-aware, the explainer is not; it receives the
controls' scores only.
Writes: one `normal_state_version` row and its `normal_state` rows in one transaction
(`ml.normal_state`): per (component, family, wait), the sorted scores of the controls; per
counter, its steps. An MLflow run (experiment `normal-state`): the hand values, the days, the
control times per day, the counts; the control times as `controls.json`. A version is
immutable: a re-run with the same id is refused before bronze is read.

Refused before anything is opened: a range holding a day that is not a train day, a version id
that is not a lowercase slug. Refused before bronze is read: an existing version id, an invalid
abnormal window file.

Run: `just step fit_family_calibration --start-date 2021-03-04 --end-date 2021-03-07
--version-id family-calibration-train-v1`
Exit codes: 0, written (or computed, under `--dry-run`); 1, a refusal (`EXPECTED_ERRORS`).
"""

import argparse
import resource
from collections import Counter
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from typing import Any

import mlflow
import polars as pl
import psycopg
from psycopg.types.json import Jsonb

from config import get_config
from explainer.calibration import (
    CONTROL_MARGIN,
    CONTROL_SPACING,
    CONTROLS_PAYLOAD,
    COUNTER_PAYLOAD,
    KIND,
    REFERENCE_SPAN,
    calibration_rows,
    counter_series,
    hand_values,
    window_scores,
)
from explainer.families import counter_steps, family_points
from explainer.rules import LOOKBACK
from explainer.telemetry import CONTAINER, read_telemetry, telemetry_days
from ml.abnormal_windows import (
    AbnormalWindow,
    AbnormalWindowFileError,
    abnormal_windows_path,
    abnormal_windows_sha256,
    read_abnormal_windows,
)
from ml.normal_state import (
    NormalStateVersion,
    VersionExistsError,
    check_version_id,
    code_version,
    require_new_version,
    write_version,
)
from ml.reproducibility import log_run_provenance
from replayer.isolation import ForeignEndpointError, require_shelkyr_endpoints
from replayer.replay import DATASET_VERSION
from replayer.window import ReplayWindow
from scoring.day_roles import DAY_ROLES, TrainDaysOnlyError, require_train_days
from scoring.detection import (
    WINDOW_AFTER_T0,
    WINDOW_BEFORE_T0,
    Exclusion,
    Incident,
    exclusions_version,
)
from scoring.exclusions import exclusions_path, read_exclusions
from scoring.labels import read_incidents
from scoring.supplied_trigger import WAITS
from steps.cli import build_step_parser
from storage.locks import LockHeldError, step_lock
from storage.paths import iter_days, partition_bounds, partition_date
from storage.s3_client import MissingPartitionError, S3Client
from utils.logging import get_logger

logger = get_logger(__name__)

STEP = "fit_family_calibration"
MLFLOW_EXPERIMENT = "normal-state"
EXIT_FAILED = 1
CONTROLS_ARTIFACT = "controls.json"

Interval = tuple[datetime, datetime]


class EmptySourceError(ValueError):
    """No control time or no score on the days asked: nothing to fit, nothing written."""


EXPECTED_ERRORS: tuple[type[Exception], ...] = (
    TrainDaysOnlyError,
    AbnormalWindowFileError,
    VersionExistsError,
    EmptySourceError,
    ForeignEndpointError,
    MissingPartitionError,
    LockHeldError,
)


def blocked_windows(
    incidents: Sequence[Incident],
    exclusions: Sequence[Exclusion],
    abnormal: Sequence[AbnormalWindow],
) -> list[Interval]:
    """The windows no control's window may meet (the module docstring, 2)."""
    return [
        *((i.window_start - CONTROL_MARGIN, i.window_end + CONTROL_MARGIN) for i in incidents),
        *((e.window_start, e.window_end) for e in exclusions),
        *((a.start - CONTROL_MARGIN, a.end + CONTROL_MARGIN) for a in abnormal),
    ]


def control_times(day: date, blocked: Sequence[Interval]) -> list[datetime]:
    """The control times of `day`, earliest first (the module docstring, 2)."""
    start, end = partition_bounds(day)
    previous = day - timedelta(days=1)
    moment = start if previous in DAY_ROLES else start + REFERENCE_SPAN
    times = []
    while moment + WINDOW_BEFORE_T0 + WINDOW_AFTER_T0 <= end:
        first, last = moment - WINDOW_BEFORE_T0, moment + WINDOW_AFTER_T0
        if all(last < low or first > high for low, high in blocked):
            times.append(moment)
        moment += CONTROL_SPACING
    return times


def read_counter_steps(s3: S3Client, days: Sequence[date]) -> pl.DataFrame:
    """The steps of every container series read (`counter_steps`), per day, summed. Every
    partition is listed first."""
    keys = s3.partition_keys(CONTAINER, days)
    frames = []
    for day in days:
        rows = (
            s3.scan_parquet(keys[day], dataset=CONTAINER)
            .select("cmdb_id", "kpi_name", "value", "available_time")
            .collect()
        )
        frames.append(counter_steps(rows))
        logger.info("%s: %d container rows for the counters", day, rows.height)
    return (
        pl.concat(frames)
        .group_by("component", "series")
        .agg(pl.col("steps", "negative", "positive").sum())
        .sort("component", "series")
    )


def control_scores(s3: S3Client, times: Sequence[datetime], counters: pl.DataFrame) -> pl.DataFrame:
    """`component`, `family`, `wait_s`, `score`, `time`: the window score of every family at
    each of `times` (of one day) and each wait, from one read of the telemetry around them."""
    longest = max(WAITS)
    telemetry = read_telemetry(s3, times[0] - LOOKBACK, times[-1] + longest)
    points = family_points(telemetry, counters)
    frames = [
        window_scores(points, moment, moment + wait).with_columns(
            pl.lit(int(wait.total_seconds())).alias("wait_s"), pl.lit(moment).alias("time")
        )
        for moment in times
        for wait in WAITS
    ]
    logger.info(
        "%s: %d container rows, %d spans, %d log lines, %d points, %d controls",
        partition_date(times[0]),
        telemetry.container.height,
        telemetry.spans.height,
        telemetry.logs.height,
        points.height,
        len(times),
    )
    return pl.concat(frames).select("component", "family", "wait_s", "score", "time")


def read_blocked(s3: S3Client, days: Sequence[date]) -> list[Interval]:
    """The windows no control may meet, from the labels around `days`, the exclusions and
    the abnormal windows (read and checked first)."""
    abnormal = read_abnormal_windows(abnormal_windows_path())
    window = ReplayWindow(partition_bounds(days[0])[0], partition_bounds(days[-1])[1])
    incidents, _ = read_incidents(s3, window)
    exclusions = read_exclusions(exclusions_path())
    logger.info(
        "Out of the controls: %d incidents, %d exclusions, %d abnormal windows",
        len(incidents),
        len(exclusions),
        len(abnormal),
    )
    return blocked_windows(incidents, exclusions, abnormal)


def fit(s3: S3Client, days: Sequence[date]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The control scores (`control_scores`, every day) and the counters with their steps.
    Raises `EmptySourceError` without a control score; `TrainDaysOnlyError` when a day read
    (a day before included) is not a train day."""
    blocked = read_blocked(s3, days)
    times = {day: control_times(day, blocked) for day in days}
    for day_times in times.values():
        if day_times:
            require_train_days(telemetry_days(day_times[0] - LOOKBACK, day_times[-1]))
    steps = read_counter_steps(s3, days)
    counters = counter_series(steps)
    scores = [control_scores(s3, t, counters) for t in times.values() if t]
    if not scores or not sum(frame.height for frame in scores):
        raise EmptySourceError(
            f"No control score on {[str(d) for d in days]}: expected control times with "
            "telemetry; nothing written"
        )
    return pl.concat(scores), counters


def state_rows(version_id: str, controls: pl.DataFrame, counters: pl.DataFrame) -> list[tuple]:
    """The `normal_state` rows of the fit, payloads as `Jsonb`."""
    return [
        (version, component, series, kind, Jsonb(payload))
        for version, component, series, kind, payload in calibration_rows(
            version_id, controls, counters
        )
    ]


def fit_counts(controls: pl.DataFrame, counters: pl.DataFrame) -> dict[str, int]:
    """What is logged of a fit: counts only."""
    times = controls["time"].unique().to_list()
    by_day = Counter(str(partition_date(moment)) for moment in times)
    keys = controls.select("component", "family", "wait_s").unique()
    return {
        "controls": len(times),
        **{f"controls_{day}": by_day[day] for day in sorted(by_day)},
        "control_series": keys.height,
        "control_scores": controls.height,
        "counters": counters.height,
    }


def fit_params(version_id: str, days: Sequence[date]) -> dict[str, Any]:
    """The MLflow params of a fit: what defines the calibration."""
    return {
        "version_id": version_id,
        "kind": KIND,
        "payload_kinds": f"{CONTROLS_PAYLOAD},{COUNTER_PAYLOAD}",
        "days": ",".join(str(day) for day in days),
        "waits_s": ",".join(str(int(wait.total_seconds())) for wait in WAITS),
        "lookback_s": LOOKBACK.total_seconds(),
        "window_before_t0_s": WINDOW_BEFORE_T0.total_seconds(),
        "window_after_t0_s": WINDOW_AFTER_T0.total_seconds(),
        "exclusions_sha256": exclusions_version(read_exclusions(exclusions_path())),
        "abnormal_windows_sha256": abnormal_windows_sha256(abnormal_windows_path()),
        **{f"hand.{key}": value for key, value in hand_values().items()},
    }


def _parse_args(argv: Sequence[str] | None) -> tuple[argparse.Namespace, list[date]]:
    parser = build_step_parser(__doc__ or STEP)
    parser.add_argument(
        "--version-id",
        required=True,
        type=check_version_id,
        help="The id of the new normal state version; refused when it exists",
    )
    args = parser.parse_args(argv)
    if args.start_date is None or args.end_date is None:
        raise SystemExit("Give both --start-date and --end-date: the days fitted on are named")
    if args.end_date < args.start_date:
        raise SystemExit(f"--end-date {args.end_date} is before --start-date {args.start_date}")
    return args, list(iter_days(args.start_date, args.end_date))


def _fit_and_write(db: Any, s3: S3Client, args: argparse.Namespace, days: list[date]) -> None:
    """Fit and write under an MLflow run whose provenance gives the code version."""
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    with mlflow.start_run(run_name=args.version_id, tags={"normal_state_version": args.version_id}):
        mlflow.log_params(fit_params(args.version_id, days))
        provenance = log_run_provenance(DATASET_VERSION)
        version = NormalStateVersion(args.version_id, KIND, tuple(days), code_version(provenance))
        controls, counters = fit(s3, days)
        counts = fit_counts(controls, counters)
        mlflow.log_metrics({name: float(count) for name, count in counts.items()})
        times = controls.select(pl.col("time").unique().sort().dt.to_string())
        mlflow.log_dict({"controls": times["time"].to_list()}, CONTROLS_ARTIFACT)
        write_version(db, version, state_rows(args.version_id, controls, counters))
    logger.info("Fit of %s on %s: %s", args.version_id, [str(day) for day in days], counts)


def run(args: argparse.Namespace, days: list[date]) -> None:
    config = get_config()
    require_shelkyr_endpoints(config)
    with (
        step_lock(STEP, args.version_id),
        psycopg.connect(
            config.database_url or "",
            autocommit=True,  # set: checked by require_shelkyr_endpoints
        ) as db,
    ):
        require_new_version(db, args.version_id)
        s3 = S3Client.from_config(config)
        if args.dry_run:
            counts = fit_counts(*fit(s3, days))
            logger.info("Dry run, nothing written. Fit of %s: %s", args.version_id, counts)
            return
        mlflow.set_tracking_uri(config.mlflow_tracking_uri)
        _fit_and_write(db, s3, args, days)


def main(argv: Sequence[str] | None = None) -> int:
    args, days = _parse_args(argv)
    try:
        run(args, require_train_days(days))
    except EXPECTED_ERRORS as error:
        logger.error("Fit refused by %s: %s", type(error).__name__, error)
        return EXIT_FAILED
    # ru_maxrss is in KiB on Linux.
    peak_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    logger.info("Peak resident memory: %.0f MiB", peak_mib)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
