"""Fit the level of every series of the detector's rule table on the normal period of train
days: a normal state of kind `rule_level` (`.claude/decisions/architecture.md`, 2026-12-16,
"The detector becomes a rule table per component type, its levels fitted on the normal period
of the train days"; 2026-12-17, "The memory rise gets a floor, IG gets a user-CPU rule with one
level per type, and the fit leaves out listed abnormal windows"; 2026-12-17, "The detector gets
one last pass (`rule-levels-v4`)..."). A rule the table marks not `fitted` (`tier_share_low`)
gets no row: its level is the experiment's static level.

The rules, their readings and their decisions are defined in `ml.rule_features`, the one
definition this step and the parity fixture of the Rust service share. The level of a series
is the `quantile` of its statistic (its value, or its rise for a rise rule) over the readings
of the normal period, `1 - quantile` for a rule that fires below its level; linear
interpolation between the two closest values (numpy's default). The normal period of a
component is the days fitted minus every incident's detection window and every exclusion
window, as `scoring.detection` defines them (`Incident`, `Exclusion`), and minus the abnormal
windows listed for THAT component (the hand-written file of `ml.abnormal_windows`),
all bounds included: a reading of the component at time t is normal when t is in none. Too
little to fit gives no row, so the series never decides: a series with under `MIN_READINGS`
readings or under `MIN_DISTINCT` distinct values on the days fitted (every window included),
or under `MIN_NORMAL_POINTS` statistics in the normal period.

A rule's level is per series, except on the types of its `pooled_types` (`user_cpu_high` and
`jvm_cpu_high` on IG): there one level for the type, the quantile of the normal statistics of
its members' series pooled, a member counting when its series has enough readings
(`MIN_READINGS`, `MIN_DISTINCT`). That level is written in the row of each such member, with
`points` the pooled count, `MIN_NORMAL_POINTS` applying to it.

Reads: bronze `metric_container` (the KPI rows of the rules, the filter pushed down) and
`trace_span` (five columns), one day partition at a time; every partition of both is listed
before any is read, so a missing day is refused first. The labels of the days fitted and the
days their detection windows reach (`scoring.labels`) and the exclusion file
(`scoring.exclusions`): this offline step is label-aware, the detector is not; it receives
the levels only. The abnormal window file, read and checked before bronze; the fit is its one
reader (no scoring and no publishing code reaches it: a detection in such a window stays a
false positive). A day is read alone: a call whose two spans lie on two days is not paired,
as a replay starts with no span waiting (a few calls in the first minutes of a day; the
KPI points of the days are read together). No reading on all the days is an empty source,
refused, nothing written.
Writes: one `normal_state_version` row and one `normal_state` row per series, in one
transaction (`ml.normal_state`); an MLflow run (parameters, among them the SHA-256 of the
abnormal window file and its count of windows; counts, among them the readings each listed
component lost to its abnormal windows, `abnormal_removed_<component>`; provenance; the levels
as `levels.json`), whose git commit is the version's code version. A version is immutable: a
re-run with the same id is refused before bronze is read, a corrected fit gets a new id.

Refused before anything is opened: a range holding a day that is not a train day
(`DAY_ROLES`), a version id that is not a lowercase slug, a quantile outside (0.5, 1).
Refused before bronze is read: an existing version id, an invalid abnormal window file (a
window on a tuning or eval day included).

## The contract of the Rust side (`rule_level.v1`)

- Version: `normal_state_version.kind = 'rule_level'`. Rows: `normal_state` keyed by
  (`version_id`, `component`, `series`), `payload_kind = 'rule_level.v1'`. `component` is the
  `cmdb_id`. `series` is the `kpi_name` for a KPI rule, as in the replay message, and the
  feature name for a trace rule: `trace:inbound_gap` or `trace:tier_share`.
- Payload, every field required, no other: `{"rule": string, "level": number, "quantile":
  number, "points": integer}`. `rule` is the rule's name in the table below, the one whose
  level this is: a loader refuses a row whose rule is not the rule the experiment assigns to
  that series. `level` is compared as described below; a level fitted per type is the same
  number in each member's row, the service reads it as any other. `quantile` (0.999 by
  default, its mirror for a rule firing below) and `points` (the normal statistics fitted
  on, pooled for a level per type) are provenance. A rule not `fitted` has no row.
- The rules (name, family, series, component types, statistic, direction), in this order:
  `cpu_high`, cpu, KPI suffix `CPU_CPU_CPUCpuUtil`, every type but IG, value, above;
  `jvm_cpu_high`, cpu, `JVM_JVM_CPULoad`, IG and MG, value, above; `inbound_gap_high`,
  network, `trace:inbound_gap`, MG and Tomcat, value, above; `tier_share_low`, network,
  `trace:tier_share`, MG and Tomcat, value, below; `memory_rise`, memory,
  `MEMORY_MEMORY_NoCacheMemPerc`, every type, rise, above; `nonheap_rise`, memory,
  `JVM_Memory_NoHeapMemoryUsed`, IG and MG, rise, above; `user_cpu_high`, cpu,
  `CPU_CPU_CPUUserTime`, IG, value, above. Every type: apache, IG, MG, Mysql, Redis, Tomcat;
  a component's type is its `cmdb_id` without its trailing ASCII digits. A series is read by
  one rule. Every rule is `fitted` but `tier_share_low`; `memory_rise` and `nonheap_rise`
  are `silent_after_restart`.
- Readings. KPI: each `metric_container` point of a non-finite value excepted, at its event
  time; a point not after its series' last is no reading. Trace, by available time, UTC
  minutes, a minute judged once when the replay clock reaches its end, its reading at that
  end: `trace:inbound_gap` of a component is the mean of `client duration - server duration`
  (ms) over the calls it is the callee of in the minute, from any caller including itself,
  a call counted in the minute of the later of its two spans, the spans paired as
  `edge_gap.rs` pairs them (`pairing_minutes` 10); a reading when at least 10 calls
  (`min_calls`). `trace:tier_share` of a member is its server spans over its tier's in the
  minute (0 for a member without any); a reading for every member when the tier holds at
  least 20 server spans (`min_tier_spans`); tiers MG = MG01, MG02 and Tomcat = Tomcat01 to
  Tomcat04. A minute that gives no reading is skipped: it neither counts nor breaks a run.
- Statistic: value rules, the reading; rise rules, the reading minus the lowest reading of
  its series with time in `[t - 5 min, t)` (`rise.rs`), none without one.
- Floors: `[detector.rule_levels.floors]` of the experiment, by rule name, a number (e.g.
  `memory_rise = 2.0`); an alert-design choice, never fitted and never in the normal state.
  Only a rule firing `above` may have one; a rule without one has none.
- Static levels: `[detector.rule_levels.static_levels]`, by rule name, a number at or above
  0 (e.g. `tier_share_low = 0.05`), the level of every series of a rule not `fitted`, in
  place of a row of the normal state, which is not read for it. Only a rule not `fitted`
  may have one.
- Restart silence: `restart_silence_minutes` of `[detector.rule_levels]`, an integer of at
  least 1, none without the key; the restarts and the silenced decisions are those of
  `ml.rule_features` (its module docstring).
- Decision, at the reading's time (a trace minute: the clock that closed it), with the
  rule's family: `above`, the statistic is at or above the level (`>=`), or, for a rule with
  a floor, at or above `max(level, floor)`; `below`, at or below the level (`<=`). A value
  rule decides when its reading and the 2 readings of its series before it
  all hold, whatever the time between them, and again at each later reading while they do; a
  rise rule decides on one reading. A series without a row decides nothing.
- Grouping: the decisions go through the episodes of the method, keyed as the experiment's
  `episode_key` says (`component` from `rule-levels-v4` on), `quiet_minutes` 15.
- The log share drop (`[detector.log_share_drop]`) has no level and no row:
  `ml.rule_features.LogShareDrop`.
- Parity fixture: `service-anomaly-detector/tests/fixtures/rule_levels.json`, written by
  `generate_rule_levels.py` beside it from `ml.rule_features`, held equal to it by
  `pipelines/tests/unit/test_rule_levels_fixture.py`.

Run: `just step fit_rule_levels --start-date 2021-03-04 --end-date 2021-03-07
--version-id rule-levels-train-v4`
Exit codes: 0, written (or computed, under `--dry-run`); 1, a refusal (`EXPECTED_ERRORS`).
"""

import argparse
import resource
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import mlflow
import polars as pl
import psycopg
from psycopg.types.json import Jsonb

from config import get_config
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
from ml.rule_features import (
    FITTED_RULES,
    LEVEL_KIND,
    LEVEL_PAYLOAD,
    MIN_CALLS,
    MIN_TIER_SPANS,
    PAIRING_MINUTES,
    READINGS,
    RISE_WITHIN_MINUTES,
    RULE_BY_NAME,
    RULES,
    TIERS,
    Direction,
    component_type,
    kpi_filter,
    kpi_readings,
    span_filter,
    statistics,
    trace_readings,
)
from replayer.isolation import ForeignEndpointError, require_shelkyr_endpoints
from replayer.replay import DATASET_VERSION
from replayer.window import ReplayWindow
from scoring.day_roles import TrainDaysOnlyError, require_train_days
from scoring.detection import WINDOW_AFTER_T0, WINDOW_BEFORE_T0, exclusions_version
from scoring.exclusions import exclusions_path, read_exclusions
from scoring.labels import read_incidents
from steps.cli import build_step_parser
from storage.locks import LockHeldError, step_lock
from storage.paths import iter_days, partition_bounds
from storage.s3_client import MissingPartitionError, S3Client
from utils.logging import get_logger

logger = get_logger(__name__)

STEP = "fit_rule_levels"
CONTAINER = "bronze_bank_metric_container"
SPANS = "bronze_bank_trace_span"
KIND = LEVEL_KIND
PAYLOAD_KIND = LEVEL_PAYLOAD
MLFLOW_EXPERIMENT = "normal-state"
DEFAULT_QUANTILE = 0.999
# Too little to fit: the thresholds of the offline study the levels come from.
MIN_READINGS = 200
MIN_DISTINCT = 2
MIN_NORMAL_POINTS = 50
EXIT_FAILED = 1

Interval = tuple[datetime, datetime]
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


class EmptySourceError(ValueError):
    """No reading on the days asked: nothing to fit, nothing written."""


EXPECTED_ERRORS: tuple[type[Exception], ...] = (
    TrainDaysOnlyError,
    AbnormalWindowFileError,
    VersionExistsError,
    EmptySourceError,
    ForeignEndpointError,
    MissingPartitionError,
    LockHeldError,
)


def read_readings(s3: S3Client, days: Sequence[date]) -> pl.DataFrame:
    """The readings of every rule on `days` (`ml.rule_features.READINGS_SCHEMA`). Every
    partition is listed first: a missing day raises `MissingPartitionError` before any is
    read."""
    container_keys = s3.partition_keys(CONTAINER, days)
    span_keys = s3.partition_keys(SPANS, days)
    frames = []
    for day in days:
        points = (
            s3.scan_parquet(container_keys[day], dataset=CONTAINER)
            .filter(kpi_filter())
            .select("cmdb_id", "kpi_name", "value", "available_time")
            .collect()
        )
        spans = (
            s3.scan_parquet(span_keys[day], dataset=SPANS)
            .filter(span_filter())
            .select("cmdb_id", "span_id", "parent_id", "duration", "available_time")
            .collect()
        )
        readings = pl.concat([kpi_readings(points), trace_readings(spans)])
        logger.info(
            "%s: %d KPI rows, %d spans, %d readings",
            day,
            points.height,
            spans.height,
            readings.height,
        )
        frames.append(readings)
    readings = pl.concat(frames).sort("rule", "component", "series", "at")
    if readings.is_empty():
        raise EmptySourceError(
            f"No reading of {CONTAINER} or {SPANS} in {len(days)} day(s) "
            f"{[str(d) for d in days]}. Expected telemetry to fit on; nothing written"
        )
    return readings


def read_normal_period(s3: S3Client, days: Sequence[date], exclusions_file: Path) -> list[Interval]:
    """The windows out of the normal period of `days`: the detection window of every
    incident of the labels around them, and every exclusion of `exclusions_file`."""
    window = ReplayWindow(partition_bounds(days[0])[0], partition_bounds(days[-1])[1])
    incidents, _ = read_incidents(s3, window)
    exclusions = read_exclusions(exclusions_file)
    logger.info(
        "Out of the normal period: %d incidents, %d exclusions", len(incidents), len(exclusions)
    )
    return [(item.window_start, item.window_end) for item in (*incidents, *exclusions)]


def is_normal(windows: Sequence[Interval]) -> pl.Expr:
    """True on a reading whose `at` is in none of `windows`, both bounds included. Compared
    in ms since the epoch: a bound may be aware in any zone (an exclusion keeps its +08:00)."""
    at = pl.col("at").dt.epoch("ms")
    inside = [at.is_between(_ms(start), _ms(end), closed="both") for start, end in windows]
    return ~pl.any_horizontal(inside) if inside else pl.lit(True)


def is_abnormal(abnormal: Sequence[AbnormalWindow]) -> pl.Expr:
    """True on a reading of a component inside one of ITS abnormal windows, both bounds
    included."""
    at = pl.col("at").dt.epoch("ms")
    inside = [
        (pl.col("component") == window.component)
        & at.is_between(_ms(window.start), _ms(window.end), closed="both")
        for window in abnormal
    ]
    return pl.any_horizontal(inside) if inside else pl.lit(False)


def _ms(moment: datetime) -> int:
    """An aware instant in ms since the epoch, exactly (bronze is in ms)."""
    return (moment - _EPOCH) // timedelta(milliseconds=1)


def rule_quantile(rule: str, quantile: float) -> float:
    """The quantile of a rule's level: `quantile` above, its mirror below."""
    return quantile if RULE_BY_NAME[rule].direction is Direction.ABOVE else round(1 - quantile, 12)


def is_pooled() -> pl.Expr:
    """True on a row whose rule has one level for its component's type (`Rule.pooled_types`)."""
    kind = component_type(pl.col("component"))
    pooled = [
        (pl.col("rule") == rule.name) & kind.is_in(rule.pooled_types)
        for rule in RULES
        if rule.pooled_types
    ]
    return pl.any_horizontal(pooled) if pooled else pl.lit(False)


def _quantiles(normal: pl.DataFrame, by: list[str], quantile: float) -> pl.DataFrame:
    """Per group of `by` (`rule` first) of a fitted rule: `level`, `quantile` and `points` of
    the statistics."""
    frames = [
        normal.filter(pl.col("rule") == rule.name)
        .group_by(by)
        .agg(
            pl.col("statistic")
            .quantile(rule_quantile(rule.name, quantile), "linear")
            .alias("level"),
            pl.lit(rule_quantile(rule.name, quantile)).alias("quantile"),
            pl.len().cast(pl.UInt32).alias("points"),
        )
        for rule in FITTED_RULES
    ]
    return pl.concat(frames)


def fit_levels(
    readings: pl.DataFrame,
    windows: Sequence[Interval],
    abnormal: Sequence[AbnormalWindow],
    quantile: float,
) -> pl.DataFrame:
    """One row per series fitted: `rule`, `component`, `series`, `level`, `quantile`,
    `points`, sorted by component and series, none of a rule not fitted. `readings`:
    `READINGS_SCHEMA`, sorted. A statistic is normal outside every window of `windows` and
    outside its component's `abnormal` windows. A pooled rule's level is fitted on the normal
    statistics of the members of the type with enough readings, and written for each of them."""
    key = ["rule", "component", "series"]
    columns = [*key, "level", "quantile", "points"]
    enough = (
        readings.group_by(key)
        .agg(pl.len().alias("readings"), pl.col("value").n_unique().alias("distinct"))
        .filter((pl.col("readings") >= MIN_READINGS) & (pl.col("distinct") >= MIN_DISTINCT))
        .select(key)
        .with_columns(
            component_type(pl.col("component")).alias("type"), is_pooled().alias("pooled")
        )
    )
    normal = (
        statistics(readings)
        .filter(pl.col("statistic").is_not_null() & is_normal(windows) & ~is_abnormal(abnormal))
        .join(enough, on=key, how="inner", validate="m:1")
    )
    own = _quantiles(normal.filter(~pl.col("pooled")), key, quantile).select(columns)
    of_type = _quantiles(normal.filter(pl.col("pooled")), ["rule", "type"], quantile)
    members = enough.filter(pl.col("pooled")).select(*key, "type")
    pooled = of_type.join(members, on=["rule", "type"], how="inner", validate="1:m")
    levels = pl.concat([own, pooled.select(columns)]).filter(pl.col("points") >= MIN_NORMAL_POINTS)
    return levels.sort("component", "series")


def removed_readings(
    readings: pl.DataFrame, windows: Sequence[Interval], abnormal: Sequence[AbnormalWindow]
) -> dict[str, int]:
    """Per component of `abnormal`, the readings of the normal period of `windows` (every
    rule) that its abnormal windows leave out; 0 for a component without any."""
    counts = dict(
        readings.filter(is_normal(windows) & is_abnormal(abnormal))
        .group_by("component")
        .len()
        .iter_rows()
    )
    return {
        component: counts.get(component, 0) for component in sorted({w.component for w in abnormal})
    }


def state_rows(version_id: str, levels: pl.DataFrame) -> list[tuple[Any, ...]]:
    """The `normal_state` rows of `levels`, payload `rule_level.v1`."""
    return [
        (
            version_id,
            component,
            series,
            PAYLOAD_KIND,
            Jsonb({"rule": rule, "level": level, "quantile": q, "points": points}),
        )
        for rule, component, series, level, q, points in levels.select(
            "rule", "component", "series", "level", "quantile", "points"
        ).iter_rows()
    ]


def fit_counts(levels: pl.DataFrame, removed: dict[str, int]) -> dict[str, int]:
    """What is logged of a fit: counts only, the series of each fitted rule and the readings
    the abnormal windows removed per component (`removed_readings`)."""
    per_rule = dict(levels.group_by("rule").len().iter_rows())
    counts = {f"series_{rule.name}": per_rule.get(rule.name, 0) for rule in FITTED_RULES}
    abnormal = {f"abnormal_removed_{component}": n for component, n in removed.items()}
    return {
        "series": levels.height,
        **counts,
        "points": int(levels["points"].sum()),
        **abnormal,
    }


def fit_params(version_id: str, days: Sequence[date], quantile: float) -> dict[str, Any]:
    """The MLflow params of a fit: what defines the levels."""
    return {
        "version_id": version_id,
        "kind": KIND,
        "payload_kind": PAYLOAD_KIND,
        "days": ",".join(str(day) for day in days),
        "datasets": f"{CONTAINER},{SPANS}",
        "quantile": quantile,
        "rules": ",".join(rule.name for rule in FITTED_RULES),
        "rules_not_fitted": ",".join(rule.name for rule in RULES if not rule.fitted),
        "readings": READINGS,
        "rise_within_minutes": RISE_WITHIN_MINUTES,
        "min_calls": MIN_CALLS,
        "pairing_minutes": PAIRING_MINUTES,
        "min_tier_spans": MIN_TIER_SPANS,
        "tiers": ";".join(f"{tier}={','.join(names)}" for tier, names in TIERS.items()),
        "min_readings": MIN_READINGS,
        "min_distinct": MIN_DISTINCT,
        "min_normal_points": MIN_NORMAL_POINTS,
        "window_before_t0_s": WINDOW_BEFORE_T0.total_seconds(),
        "window_after_t0_s": WINDOW_AFTER_T0.total_seconds(),
        "exclusions_sha256": exclusions_version(read_exclusions(exclusions_path())),
        "abnormal_windows_sha256": abnormal_windows_sha256(abnormal_windows_path()),
        "abnormal_windows": len(read_abnormal_windows(abnormal_windows_path())),
        "pooled_levels": ";".join(
            f"{rule.name}={','.join(rule.pooled_types)}" for rule in RULES if rule.pooled_types
        ),
    }


def check_quantile(text: str) -> float:
    value = float(text)
    if not 0.5 < value < 1:
        raise argparse.ArgumentTypeError(f"Quantile {text}. Expected a number in (0.5, 1)")
    return value


def _parse_args(argv: Sequence[str] | None) -> tuple[argparse.Namespace, list[date]]:
    parser = build_step_parser(__doc__ or STEP)
    parser.add_argument(
        "--version-id",
        required=True,
        type=check_version_id,
        help="The id of the new normal state version; refused when it exists",
    )
    parser.add_argument(
        "--quantile",
        type=check_quantile,
        default=DEFAULT_QUANTILE,
        help="The quantile of a level above the normal (its mirror below); default 0.999",
    )
    args = parser.parse_args(argv)
    if args.start_date is None or args.end_date is None:
        raise SystemExit("Give both --start-date and --end-date: the days fitted on are named")
    if args.end_date < args.start_date:
        raise SystemExit(f"--end-date {args.end_date} is before --start-date {args.start_date}")
    return args, list(iter_days(args.start_date, args.end_date))


def fit(s3: S3Client, days: Sequence[date], quantile: float) -> tuple[pl.DataFrame, dict[str, int]]:
    """Read and fit: the levels of `days`, and the readings the abnormal windows removed per
    component. The abnormal windows are read and checked before bronze."""
    abnormal = read_abnormal_windows(abnormal_windows_path())
    readings = read_readings(s3, days)
    windows = read_normal_period(s3, days, exclusions_path())
    removed = removed_readings(readings, windows, abnormal)
    logger.info(
        "Out of the normal period: %d abnormal window(s), readings removed per component %s",
        len(abnormal),
        removed,
    )
    return fit_levels(readings, windows, abnormal, quantile), removed


def _fit_and_write(db: Any, s3: S3Client, args: argparse.Namespace, days: list[date]) -> None:
    """Read, fit and write under an MLflow run whose provenance gives the code version."""
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    with mlflow.start_run(run_name=args.version_id, tags={"normal_state_version": args.version_id}):
        mlflow.log_params(fit_params(args.version_id, days, args.quantile))
        provenance = log_run_provenance(DATASET_VERSION)
        version = NormalStateVersion(args.version_id, KIND, tuple(days), code_version(provenance))
        levels, removed = fit(s3, days, args.quantile)
        counts = fit_counts(levels, removed)
        mlflow.log_metrics({name: float(count) for name, count in counts.items()})
        mlflow.log_dict({"levels": levels.to_dicts()}, "levels.json")
        write_version(db, version, state_rows(args.version_id, levels))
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
            counts = fit_counts(*fit(s3, days, args.quantile))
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
