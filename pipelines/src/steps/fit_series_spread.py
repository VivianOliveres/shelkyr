"""Fit the spread of every container series on train days: a normal state of kind
`series_spread` (`.claude/decisions/architecture.md`, 2026-12-15, step 4).

The spread of a series (component `cmdb_id`, series `kpi_name`, the key the detector looks a
series up by: `service-anomaly-detector/src/robust_z.rs`) is `MAD_TO_SIGMA` x the median
absolute deviation from the median of its finite values over the days fitted, or, when that
is 0, `MEAN_AD_TO_SIGMA` x their mean absolute deviation from the median: the constants of
the detector's own scale (`scoring.visibility`, held equal to the Rust copy by
`service-anomaly-detector/tests/contract.rs`). A constant series gets 0. A median of an even
count is the mean of the two middle values, as in the detector. A non-finite value is not a
point; a series without a finite value gets no row.

Reads: bronze `metric_container` of the days asked, one day partition at a time, three
columns, the component and the KPI name as categoricals: what is held is the finite values
of the whole range (an exact median needs every value of a series) at 16 bytes a point, plus
one day's projection while it is read; the fit then groups one component at a time. Never
logs, traces or the labels. A missing day partition is refused before any is read; no
finite point on all the days is an empty source, refused, nothing written (an empty version
would leave every series of a listed family without a spread, so it would never deviate).
Writes: one `normal_state_version` row and one `normal_state` row per series (payload kind
`series_spread.v1`: `{"spread", "points"}`), in one transaction; and an MLflow run (counts,
provenance), whose git commit is the version's code version.

Refused before anything is opened: a range holding a day that is not a train day
(`DAY_ROLES`), a version id that is not a lowercase slug. Refused before bronze is read: a
version id already written. A version is immutable: no overwrite, no delete-before-write; a
re-run with the same id is refused, a corrected fit gets a new id.

Run: `just step fit_series_spread --start-date 2021-03-04 --end-date 2021-03-07
--version-id series-spread-train-v1`
Exit codes: 0, written (or computed, under `--dry-run`); 1, a refusal (`EXPECTED_ERRORS`).
"""

import argparse
import itertools
import re
import resource
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

import mlflow
import polars as pl
import psycopg
from psycopg.types.json import Jsonb

from config import get_config
from ml.reproducibility import log_run_provenance
from replayer.isolation import ForeignEndpointError, require_shelkyr_endpoints
from replayer.replay import DATASET_VERSION
from scoring.day_roles import TrainDaysOnlyError, require_train_days
from scoring.visibility import MAD_TO_SIGMA, MEAN_AD_TO_SIGMA
from steps.cli import build_step_parser
from storage.locks import LockHeldError, step_lock
from storage.paths import iter_days
from storage.s3_client import MissingPartitionError, S3Client
from utils.logging import get_logger

logger = get_logger(__name__)

STEP = "fit_series_spread"
DATASET = "bronze_bank_metric_container"
KIND = "series_spread"
PAYLOAD_KIND = "series_spread.v1"
MLFLOW_EXPERIMENT = "normal-state"
# Rows per executemany: a few thousand series in all, sent in pipeline mode.
BATCH_ROWS = 1000
# A slug: an experiment file names it, and it is a lock file name.
_VERSION_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,127}")
EXIT_FAILED = 1

_SELECT_VERSION = "SELECT kind FROM normal_state_version WHERE version_id = %s"
_INSERT_VERSION = """
    INSERT INTO normal_state_version (version_id, kind, days, code_version)
    VALUES (%s, %s, %s, %s)
"""
_INSERT_STATE = """
    INSERT INTO normal_state (version_id, component, series, payload_kind, payload)
    VALUES (%s, %s, %s, %s, %s)
"""


class EmptySourceError(ValueError):
    """No finite point on the days asked: nothing to fit, nothing written."""


class VersionIdError(ValueError):
    """A version id that is not a lowercase slug."""


class VersionExistsError(RuntimeError):
    """The version id is already written: a version is immutable."""


EXPECTED_ERRORS: tuple[type[Exception], ...] = (
    TrainDaysOnlyError,
    VersionExistsError,
    EmptySourceError,
    ForeignEndpointError,
    MissingPartitionError,
    LockHeldError,
)


@dataclass(frozen=True)
class NormalStateVersion:
    """The `normal_state_version` row."""

    version_id: str
    kind: str
    days: tuple[date, ...]
    code_version: str


def check_version_id(text: str) -> str:
    if not _VERSION_ID.fullmatch(text):
        raise VersionIdError(
            f"Version id {text!r}. Expected a lowercase slug of 1 to 128 characters, "
            "[a-z0-9] then [a-z0-9._-], e.g. series-spread-train-v1"
        )
    return text


def read_points(s3: S3Client, days: Sequence[date]) -> pl.DataFrame:
    """The finite points of every container series on `days`: `cmdb_id` and `kpi_name` as
    categoricals, `value`. Every partition is listed first: a missing day raises
    `MissingPartitionError` before any is read."""
    keys = s3.partition_keys(DATASET, days)
    frames = []
    for day in days:
        frame = (
            s3.scan_parquet(keys[day], dataset=DATASET)
            .select(
                pl.col("cmdb_id").cast(pl.Categorical),
                pl.col("kpi_name").cast(pl.Categorical),
                pl.col("value"),
            )
            .collect()
        )
        finite = frame.filter(pl.col("value").is_finite())
        logger.info(
            "%s: %d rows, %d non-finite ignored", day, frame.height, frame.height - finite.height
        )
        frames.append(finite)
    points = pl.concat(frames)
    if points.is_empty():
        raise EmptySourceError(
            f"No finite point of {DATASET} in {len(days)} day(s) {[str(d) for d in days]}. "
            "Expected container metrics to fit on; nothing written"
        )
    return points


def _deviation_stats(points: pl.DataFrame) -> pl.DataFrame:
    """Per series of `points`: the count, the MAD and the mean absolute deviation."""
    key = ["cmdb_id", "kpi_name"]
    centres = points.group_by(key).agg(pl.col("value").median().alias("median"))
    deviations = points.join(centres, on=key, how="left", validate="m:1").select(
        *key, (pl.col("value") - pl.col("median")).abs().alias("deviation")
    )
    return deviations.group_by(key).agg(
        pl.len().alias("points"),
        pl.col("deviation").median().alias("mad"),
        pl.col("deviation").mean().alias("mean_ad"),
    )


def series_spreads(points: pl.DataFrame) -> pl.DataFrame:
    """One row per series: `component`, `series`, `spread`, `points`, sorted by the key.
    Raises ValueError naming a series whose spread is not finite (it overflowed)."""
    # One component at a time: a series never spans two, and the scratch memory of a grouped
    # median grows with the points grouped (about 570 MiB more over every component at once
    # on the four train days, about 150 MiB one at a time).
    components = points["cmdb_id"].unique()
    stats = pl.concat([_deviation_stats(points.filter(pl.col("cmdb_id") == c)) for c in components])
    spread = (
        pl.when(pl.col("mad") > 0)
        .then(pl.col("mad") * MAD_TO_SIGMA)
        .otherwise(pl.col("mean_ad") * MEAN_AD_TO_SIGMA)
    )
    spreads = stats.select(
        pl.col("cmdb_id").cast(pl.String).alias("component"),
        pl.col("kpi_name").cast(pl.String).alias("series"),
        spread.alias("spread"),
        pl.col("points").cast(pl.UInt32),
    ).sort("component", "series")
    overflowed = spreads.filter(~pl.col("spread").is_finite())
    if overflowed.height:
        named = [f"{c} {s}" for c, s in overflowed.select("component", "series").iter_rows()]
        raise ValueError(f"Spread not finite for {named}. Expected finite values to give one")
    return spreads


def state_rows(version_id: str, spreads: pl.DataFrame) -> list[tuple[Any, ...]]:
    """The `normal_state` rows of `spreads`, payload `{"spread": float, "points": int}`."""
    return [
        (version_id, component, series, PAYLOAD_KIND, Jsonb({"spread": spread, "points": points}))
        for component, series, spread, points in spreads.iter_rows()
    ]


def require_new_version(db: Any, version_id: str) -> None:
    """Raise `VersionExistsError` when `version_id` is written. `db`: a psycopg connection."""
    found = db.execute(_SELECT_VERSION, (version_id,)).fetchone()
    if found is not None:
        raise VersionExistsError(
            f"Normal state version {version_id!r} already exists (kind {found[0]}). A version "
            "is immutable: expected a new version id"
        )


def write_version(db: Any, version: NormalStateVersion, spreads: pl.DataFrame) -> None:
    """The version row, then its rows in batches, in one transaction: on any failure nothing
    is written. `db`: a psycopg connection in autocommit, so the transaction is a real one."""
    version_params = (version.version_id, version.kind, list(version.days), version.code_version)
    rows = state_rows(version.version_id, spreads)
    with db.transaction(), db.cursor() as cursor:
        try:
            cursor.execute(_INSERT_VERSION, version_params)
        except psycopg.errors.UniqueViolation as error:
            # Written since require_new_version: the key holds the immutability.
            raise VersionExistsError(
                f"Normal state version {version.version_id!r} already exists. A version is "
                "immutable: expected a new version id"
            ) from error
        for batch in itertools.batched(rows, BATCH_ROWS):
            cursor.executemany(_INSERT_STATE, batch)
    logger.info("Version %s written: %d series", version.version_id, len(rows))


def fit_counts(spreads: pl.DataFrame) -> dict[str, int]:
    """What is logged of a fit: counts only."""
    return {
        "series": spreads.height,
        "constant_series": spreads.filter(pl.col("spread") == 0).height,
        "single_point_series": spreads.filter(pl.col("points") == 1).height,
        "points": int(spreads["points"].sum()),
    }


def _code_version(provenance: dict[str, str]) -> str:
    """The git commit, suffixed `.dirty` like the detector's build version when the tree had
    uncommitted changes."""
    dirty = provenance["git_dirty"] == "true"
    return provenance["git_sha"] + (".dirty" if dirty else "")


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


def _fit_and_write(db: Any, s3: S3Client, version_id: str, days: list[date]) -> None:
    """Read, fit and write under an MLflow run whose provenance gives the code version."""
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    with mlflow.start_run(run_name=version_id, tags={"normal_state_version": version_id}):
        mlflow.log_params(
            {
                "version_id": version_id,
                "kind": KIND,
                "payload_kind": PAYLOAD_KIND,
                "days": ",".join(str(day) for day in days),
                "dataset": DATASET,
            }
        )
        version = NormalStateVersion(
            version_id, KIND, tuple(days), _code_version(log_run_provenance(DATASET_VERSION))
        )
        spreads = series_spreads(read_points(s3, days))
        counts = fit_counts(spreads)
        mlflow.log_metrics({name: float(count) for name, count in counts.items()})
        write_version(db, version, spreads)
    logger.info("Fit of %s on %s: %s", version_id, [str(day) for day in days], counts)


def run(version_id: str, days: list[date], *, dry_run: bool) -> None:
    config = get_config()
    require_shelkyr_endpoints(config)
    with (
        step_lock(STEP, version_id),
        psycopg.connect(
            config.database_url or "",
            autocommit=True,  # set: checked by require_shelkyr_endpoints
        ) as db,
    ):
        require_new_version(db, version_id)
        s3 = S3Client.from_config(config)
        if dry_run:
            counts = fit_counts(series_spreads(read_points(s3, days)))
            logger.info("Dry run, nothing written. Fit of %s: %s", version_id, counts)
            return
        mlflow.set_tracking_uri(config.mlflow_tracking_uri)
        _fit_and_write(db, s3, version_id, days)


def main(argv: Sequence[str] | None = None) -> int:
    args, days = _parse_args(argv)
    try:
        run(args.version_id, require_train_days(days), dry_run=args.dry_run)
    except EXPECTED_ERRORS as error:
        logger.error("Fit refused by %s: %s", type(error).__name__, error)
        return EXIT_FAILED
    # ru_maxrss is in KiB on Linux.
    peak_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    logger.info("Peak resident memory: %.0f MiB", peak_mib)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
