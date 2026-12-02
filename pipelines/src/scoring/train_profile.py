"""The train-day profile, `just train-profile`: can the Bank telemetry support detection?

Two measurements, on the train days of `DAY_ROLES` only:

1. For each labelled incident, does a series deviate in its detection window
   (`scoring.visibility`), on the component's own container metrics (any series, then the
   series its reason names) and on the business KPIs, next to the same test on control
   windows drawn in the normal period of the same component and day.
2. The episodes where the business KPIs show the system failing for its users
   (`scoring.user_episodes`), labelled or not, the silences apart; for the largest unlabelled
   ones, which components' container metrics move with them.

Offline and label-aware: it describes the train days, tunes nothing, and no component under
test reads what it writes. It is scoring-side code because only scoring code reads the labels
(`rca-evaluation` rule 2).

Reads: the labels of the train days (`scoring.labels`), and bronze `metric_container` and
`metric_app` one day partition at a time, lazily, the projection and the time filter pushed
down; never logs nor traces. A day of another role is refused before anything is read
(`require_train_days`, `span_days`); a day that is not a dataset day (03-03, 03-08) is
skipped, so the references of the first hours of 03-04 are short.
Writes: CSV and Markdown under `--output` (`DEFAULT_OUTPUT`); nothing to the object store,
Postgres or MLflow. A re-run on the same data writes the same files.

Exit codes: 0, the files are written; 1, a refusal raised on purpose (`EXPECTED_ERRORS`).
"""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from config import get_config
from replayer.isolation import ForeignEndpointError, require_shelkyr_endpoints
from scoring.day_roles import DAY_ROLES, DayRole
from scoring.detection import Incident
from scoring.labels import read_dataset_incidents
from scoring.train_profile_report import EpisodeRecord, Profile, write_report
from scoring.user_episodes import (
    EVENT,
    RULES,
    STRICT,
    Episode,
    find_episodes,
    overlapping_incidents,
    silences,
)
from scoring.visibility import (
    CONTROL_SEED,
    CONTROLS_PER_INCIDENT,
    REFERENCE_SPAN,
    SERIES,
    TIME,
    VALUE,
    Z_THRESHOLDS,
    Interval,
    SeriesStatus,
    component_kind,
    control_t0s,
    first_over_column,
    is_reason_series,
    series_deviations,
    window_of,
)
from storage.datasets import BANK_AVAILABLE_TIME
from storage.paths import iter_days, partition_bounds, partition_date
from storage.s3_client import MissingPartitionError, S3Client
from utils.logging import get_logger

logger = get_logger(__name__)

TRAIN_DAYS = tuple(sorted(day for day, role in DAY_ROLES.items() if role is DayRole.TRAIN))
DEFAULT_OUTPUT = Path("~/.local/state/shelkyr/train-profile")
CONTAINER = "bronze_bank_metric_container"
APP = "bronze_bank_metric_app"
APP_KPIS = ("rr", "sr", "cnt", "mrt")
# The largest unlabelled episodes of the strict rule whose components are examined.
EPISODES_EXAMINED = 3
# Keeps the seeds of the episodes' control draws apart from the incidents' (their rank).
EPISODE_SEED_OFFSET = 1000
EXIT_FAILED = 1
_MINUTE = timedelta(minutes=1)


class TrainDaysOnlyError(ValueError):
    """A day that is not a train day was asked for, or would be read."""


EXPECTED_ERRORS: tuple[type[Exception], ...] = (
    TrainDaysOnlyError,
    ForeignEndpointError,
    MissingPartitionError,
)


def require_train_days(days: Sequence[date]) -> list[date]:
    """`days` sorted, each once. Raises `TrainDaysOnlyError` naming any that is not a train day."""
    refused = sorted({day for day in days if DAY_ROLES.get(day) is not DayRole.TRAIN})
    if refused:
        roles = ", ".join(f"{day} ({DAY_ROLES.get(day, 'no role')})" for day in refused)
        raise TrainDaysOnlyError(
            f"{roles}: not a train day. Expected days of {[str(day) for day in TRAIN_DAYS]}"
        )
    return sorted(set(days))


def span_days(start: datetime, end: datetime) -> list[date]:
    """The train day partitions `[start, end)` reaches. A day without a role (not a dataset
    day) is skipped; a day of another role raises `TrainDaysOnlyError`."""
    days = list(iter_days(partition_date(start), partition_date(end - timedelta(milliseconds=1))))
    other = [day for day in days if day in DAY_ROLES and DAY_ROLES[day] is not DayRole.TRAIN]
    if other:
        raise TrainDaysOnlyError(
            f"[{start}, {end}) reaches {[str(day) for day in other]}, not train days. "
            "Expected a span of train days"
        )
    return [day for day in days if day in DAY_ROLES]


def read_span(s3: S3Client, dataset: str, columns: Sequence[str], span: Interval) -> pl.DataFrame:
    """The rows of `dataset` available in `[start, end)`, read one train day partition at a
    time. A missing partition of a train day raises `MissingPartitionError`."""
    # Polars compares instants of one time zone only: bronze is in UTC.
    start, end = (moment.astimezone(UTC) for moment in span)
    days = span_days(start, end)
    keys = s3.partition_keys(dataset, days)
    available = pl.col(BANK_AVAILABLE_TIME)
    frames = [
        s3.scan_parquet(keys[day], dataset=dataset)
        .filter(available >= start, available < end)
        .select(columns)
        .collect()
        for day in days
    ]
    logger.info("%s: %d rows of %s read", dataset, sum(len(f) for f in frames), days)
    return pl.concat(frames)


def container_points(frame: pl.DataFrame) -> pl.DataFrame:
    """Bronze container rows as points: the series is the KPI name, the time its available
    time (equal to its event time)."""
    return frame.select(
        "cmdb_id",
        pl.col("kpi_name").alias(SERIES),
        pl.col(BANK_AVAILABLE_TIME).alias(TIME),
        pl.col(VALUE),
    )


def app_points(frame: pl.DataFrame) -> pl.DataFrame:
    """Bronze business KPI rows as points, one series per (service, KPI), at the time a row
    is available: one minute after its event time."""
    return frame.unpivot(
        on=list(APP_KPIS), index=["tc", BANK_AVAILABLE_TIME], variable_name="kpi"
    ).select(
        pl.concat_str("tc", pl.lit("/"), "kpi").alias(SERIES),
        pl.col(BANK_AVAILABLE_TIME).alias(TIME),
        pl.col(VALUE).cast(pl.Float64),
    )


@dataclass(frozen=True)
class ProfileWindow:
    kind: str  # incident, control
    incident: str  # the incident's id; a control window carries its incident's
    component: str
    reason: str
    t0: datetime  # a pseudo t0 for a control window


@dataclass(frozen=True)
class Context:
    """What every window of a day is tested against."""

    excluded: tuple[Interval, ...]  # every labelled detection window
    episodes: tuple[Interval, ...]  # every unlabelled episode, of either rule
    components: dict[str, pl.DataFrame]  # the day's container points by component
    app: pl.DataFrame  # the business KPI points of the train days


def view_fields(view: str, deviations: pl.DataFrame, t0: datetime) -> dict:
    """The columns of one view of a window: the series counted and scored, whether a constant
    series changed, the largest z, and per threshold whether one scored series reached it
    and how long after t0. Visibility is None (not testable) when no series was scored."""
    scored = deviations.filter(pl.col("status") == SeriesStatus.SCORED.value)
    columns = [first_over_column(threshold) for threshold in Z_THRESHOLDS]
    largest = scored.select(pl.col("max_z").max(), *(pl.col(c).min() for c in columns)).row(0)
    fields: dict[str, Any] = {
        f"{view}_series": deviations.height,
        f"{view}_scored": scored.height,
        f"{view}_level_change": deviations["level_change"].any(),
        f"{view}_max_z": largest[0],
    }
    for threshold, first in zip(Z_THRESHOLDS, largest[1:], strict=True):
        visible = None if not scored.height else first is not None
        delay = None if first is None else (first - t0) / _MINUTE
        fields[f"{view}_z{threshold:g}"] = visible
        fields[f"{view}_z{threshold:g}_delay_min"] = delay
    return fields


def window_row(window: ProfileWindow, context: Context) -> dict:
    """One row of `windows.csv`: the window and its three views."""
    empty = pl.DataFrame(
        schema={SERIES: pl.String, TIME: pl.Datetime("ms", "UTC"), VALUE: pl.Float64}
    )
    points = context.components.get(window.component, empty)
    own = series_deviations(points, window.t0, context.excluded)
    start, end = window_of(window.t0)
    row = {
        "kind": window.kind,
        "incident": window.incident,
        "component": window.component,
        "component_kind": component_kind(window.component),
        "reason": window.reason,
        "day": str(partition_date(window.t0)),
        "t0": window.t0,
        "in_unlabelled_episode": any(lo < end and hi >= start for lo, hi in context.episodes),
    }
    row |= view_fields("any", own, window.t0)
    row |= view_fields("reason", own.filter(is_reason_series(window.reason)), window.t0)
    app = series_deviations(context.app, window.t0, context.excluded)
    return row | view_fields("app", app, window.t0)


def day_windows(day: date, incidents: Sequence[Incident]) -> list[ProfileWindow]:
    """The windows of the incidents of `day` (of `incidents`, every train-day incident in t0
    order) and `CONTROLS_PER_INCIDENT` control windows for each, on the same component and
    day, far from every labelled window (`control_t0s`). An incident's draw is seeded by
    `CONTROL_SEED` and its rank, whatever days are run."""
    avoid = [(i.window_start, i.window_end) for i in incidents]
    windows = []
    for rank, incident in enumerate(incidents):
        if partition_date(incident.t0) != day:
            continue
        name = f"I{rank:02d}"
        windows.append(
            ProfileWindow("incident", name, incident.component, incident.reason, incident.t0)
        )
        rng = np.random.default_rng([CONTROL_SEED, rank])
        for t0 in control_t0s(partition_bounds(day), avoid, CONTROLS_PER_INCIDENT, rng):
            windows.append(ProfileWindow("control", name, incident.component, incident.reason, t0))
    return windows


def episode_components(rank: int, episode: Episode, context: Context) -> list[dict]:
    """For each component of the day: how many of its series deviate in the window of the
    episode's start, against the same count in control windows of the day (far from every
    labelled window and from the episode), seeded by `CONTROL_SEED` and the episode's rank."""
    name = f"S{rank}"
    rng = np.random.default_rng([CONTROL_SEED, EPISODE_SEED_OFFSET, rank])
    avoid = [*context.excluded, (episode.start, episode.end)]
    day = partition_bounds(partition_date(episode.start))
    controls = control_t0s(day, avoid, CONTROLS_PER_INCIDENT, rng)
    rows = []
    for component, points in sorted(context.components.items()):
        own = series_deviations(points, episode.start, context.excluded)
        scored = own.filter(pl.col("status") == SeriesStatus.SCORED.value)
        row: dict[str, Any] = {"episode": name, "component": component, "scored": scored.height}
        counts = np.array(
            [_deviating(series_deviations(points, t0, context.excluded)) for t0 in controls]
        ).reshape(len(controls), len(Z_THRESHOLDS))
        for position, (threshold, count) in enumerate(
            zip(Z_THRESHOLDS, _deviating(own), strict=True)
        ):
            control = counts[:, position]
            row[f"deviating_z{threshold:g}"] = count
            row[f"control_median_z{threshold:g}"] = (
                float(np.median(control)) if len(control) else None
            )
            row[f"control_p90_z{threshold:g}"] = (
                float(np.quantile(control, 0.9)) if len(control) else None
            )
        row["top_series"] = top_series(scored)
        row["controls"] = len(controls)
        rows.append(row)
    return rows


def top_series(scored: pl.DataFrame, count: int = 3) -> str:
    """The `count` scored series with the largest z, as `name (z k)`."""
    top = scored.sort("max_z", descending=True).head(count)
    return "; ".join(f"{s} (z {z:.0f})" for s, z in top.select(SERIES, "max_z").iter_rows())


def _deviating(deviations: pl.DataFrame) -> list[int]:
    """Per threshold, the scored series that reach it."""
    scored = deviations.filter(pl.col("status") == SeriesStatus.SCORED.value)
    return [int(scored[first_over_column(t)].is_not_null().sum()) for t in Z_THRESHOLDS]


def labelled_episodes(app: pl.DataFrame, incidents: Sequence[Incident]) -> list[EpisodeRecord]:
    """Every episode of each rule, with the incidents whose window it overlaps."""
    return [
        EpisodeRecord(episode, tuple(overlapping_incidents(episode.start, episode.end, incidents)))
        for rule in RULES
        for episode in find_episodes(app, rule)
    ]


def examined(records: Sequence[EpisodeRecord]) -> list[tuple[int, Episode]]:
    """The `EPISODES_EXAMINED` largest unlabelled episodes of the strict rule, by qualifying
    minutes then services, with their rank in time (1 for the first of the train days)."""
    strict = [r.episode for r in records if r.episode.rule == STRICT.name and not r.overlap]
    ranks = {episode.start: rank for rank, episode in enumerate(strict, start=1)}
    largest = sorted(strict, key=lambda e: (e.qualifying_minutes, e.max_services), reverse=True)
    return [(ranks[e.start], e) for e in largest[:EPISODES_EXAMINED]]


def kpi_names(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.select("cmdb_id", pl.col(SERIES).alias("kpi_name")).unique()


def run(s3: S3Client, days: Sequence[date], output: Path) -> None:
    """Both measurements on `days` (train days, checked), written under `output`."""
    days = require_train_days(days)
    incidents = sorted(read_dataset_incidents(s3, list(TRAIN_DAYS)))
    first, last = partition_bounds(TRAIN_DAYS[0])[0], partition_bounds(TRAIN_DAYS[-1])[1]
    raw_app = read_span(
        s3, APP, ["tc", "sr", "rr", "cnt", "mrt", EVENT, BANK_AVAILABLE_TIME], (first, last)
    )
    episodes = labelled_episodes(raw_app, incidents)
    unlabelled = tuple((r.episode.start, r.episode.end) for r in episodes if not r.overlap)
    excluded = tuple((i.window_start, i.window_end) for i in incidents)
    chosen = examined(episodes)
    business = app_points(raw_app)
    rows, components, names = [], [], []
    for day in days:
        day_start, day_end = partition_bounds(day)
        # Every window of the day with its reference: from before the first to past the last.
        span = (window_of(day_start)[0] - REFERENCE_SPAN, window_of(day_end)[1] + _MINUTE)
        points = container_points(
            read_span(s3, CONTAINER, ["cmdb_id", "kpi_name", VALUE, BANK_AVAILABLE_TIME], span)
        )
        by_component = {
            key[0]: frame.drop("cmdb_id")
            for key, frame in points.partition_by("cmdb_id", as_dict=True).items()
        }
        context = Context(excluded, unlabelled, by_component, business)
        windows = day_windows(day, incidents)
        rows += [window_row(window, context) for window in windows]
        logger.info("%s: %d window(s) tested", day, len(windows))
        for rank, episode in chosen:
            if partition_date(episode.start) == day:
                components += episode_components(rank, episode, context)
        names.append(kpi_names(points))
    profile = Profile(
        days=days,
        incidents=incidents,
        windows=pl.DataFrame(rows, infer_schema_length=None),
        episodes=episodes,
        silences=silences(raw_app),
        examined=[(f"S{rank}", episode) for rank, episode in chosen],
        components=pl.DataFrame(components, infer_schema_length=None),
        kpi_names=pl.concat(names).unique(),
    )
    for path in write_report(output, profile):
        logger.info("Wrote %s", path)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Profile the train days: incident visibility, user-facing episodes"
    )
    parser.add_argument(
        "days", nargs="*", type=date.fromisoformat, help="Train days (default: every train day)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Directory of the CSV and Markdown files",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    config = get_config()
    try:
        days = require_train_days(args.days or TRAIN_DAYS)
        require_shelkyr_endpoints(config)
        run(S3Client.from_config(config), days, args.output.expanduser())
    except EXPECTED_ERRORS as error:
        logger.error("Train profile refused by %s: %s", type(error).__name__, error)
        return EXIT_FAILED
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
