"""An experiment's result: the latest `done` run of the experiment on each scenario of a list,
re-scored from its stored `detection` rows and pooled into one score
(`.claude/decisions/evaluation.md`, 2026-12-01). The command is `scoring.aggregate`.

- **Which run counts.** A run is recognised as a scenario's by its window: `replay_run`
  stores the window, not the scenario's name, and a run is `done` only once scored, which
  requires a scenario (`.claude/decisions/evaluation.md`, 2026-11-30), so a `done` run's
  window is the window of the scenario it replayed, as the catalogue gave it then. Of the
  `done` runs of the experiment on a scenario's window, the one started last counts; a run in
  any other status is ignored, a newer one included. A scenario of the list without one
  refuses the whole result (`MissingRunsError`): a result over part of the list is never the
  result. Picking the best run would select on the score: never done.
- **Re-scored, not read back.** Each run is scored again by `scoring.detection` from its
  `detection` rows (a `done` run's rows no longer change: a service writes a run only while
  it is `started` or `published`) against the labels as they are now, with the scenario's
  expected count checked again. The per-run metrics in MLflow are summaries, scored by the
  definition of their day; pooling needs the outcomes and the verdicts themselves.
- **Pooled.** `scoring.detection.pool_scores`: every metric computed once on the pooled
  incidents, detections and normal periods, never a mean of per-run metrics. Scenarios of
  one list must not overlap (a day scenario holds the incident scenarios of its day).
- **Kept out of report tables.** An experiment of `EXCLUDED_EXPERIMENTS` is refused unless
  the caller asks for it (`ExcludedExperimentError`); its result then says so, in its tags
  and on the first line of its table.

Logged: one MLflow run per result, in the MLflow experiment `RESULT_MLFLOW_EXPERIMENT`, with
the experiment's id and name, the scenarios and the replay runs pooled, the scoring
parameters, the code provenance, the pooled metrics (`detection.*`, the same names as a
run's), one tag `undefined.<metric>` per metric without a value, the breakdown per reason and
per component, the runs with their own counts and matching, and the printed table.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import mlflow

from ml.reproducibility import log_run_provenance
from replayer.experiment import Experiment
from replayer.replay import DATASET_VERSION
from replayer.run_registry import RunStatus, check_experiment
from replayer.window import ReplayWindow
from scoring.detection import (
    BOOTSTRAP_CONFIDENCE,
    DetectionScore,
    PooledScore,
    matching_record,
    outcome_breakdown,
    pool_scores,
    score_detections,
    scoring_params,
)
from scoring.labels import read_incidents, require_labelled_dataset_days
from scoring.replay_run import (
    MISSING_LABEL_DAYS_TAG,
    read_detections,
    require_expected_incidents,
)
from scoring.scenarios import Scenario
from storage.s3_client import S3Client

# Experiments kept out of report tables, by name (the file's stem), with the reason. A list
# here rather than a key in the experiment file: the file's values are its id, and a leak
# found in an experiment that already has runs could not be marked without making it another
# experiment. A unit test holds that each name is a file of `experiments/`.
EXCLUDED_EXPERIMENTS: dict[str, str] = {
    "fixed-rate-30min-from-start": (
        "exploits a known leak on purpose: its first tick lands one scenario lead after the "
        "replay's start, on the first incident of an incident scenario"
    ),
}
# Results apart from the replay runs: a search of the runs by experiment finds no result.
RESULT_MLFLOW_EXPERIMENT = "experiment-result"
BREAKDOWN_ARTIFACT = "result/breakdown.json"
RUNS_ARTIFACT = "result/runs.json"
TABLE_ARTIFACT = "result/table.txt"
# Every run of one experiment (the index on experiment_id serves it); selected in Python.
_SELECT_RUNS = """
    SELECT replay_run_id, window_start, window_end, status, started_at FROM replay_run
    WHERE experiment_id = %s
"""


class MissingRunsError(RuntimeError):
    """A scenario of the list has no `done` run of the experiment."""


class ExcludedExperimentError(RuntimeError):
    """An experiment kept out of report tables, aggregated without asking for it."""


@dataclass(frozen=True)
class StoredRun:
    """A `replay_run` row, as the selection reads it."""

    replay_run_id: str
    window: ReplayWindow
    status: str
    started_at: datetime


@dataclass(frozen=True)
class ResultRequest:
    experiment: Experiment
    scenarios: tuple[Scenario, ...]  # in the order given
    allow_excluded: bool = False


@dataclass(frozen=True)
class ScenarioRun:
    scenario: Scenario
    replay_run_id: str
    score: DetectionScore  # re-scored from the run's stored rows


@dataclass(frozen=True)
class ExperimentResult:
    experiment: Experiment
    excluded: str | None  # why it is kept out of report tables; None: it is not
    runs: tuple[ScenarioRun, ...]  # in the order of the request
    pooled: PooledScore
    missing_label_days: tuple[date, ...]  # margin days without labels, read as no incident


def excluded_reason(experiment: Experiment, allow_excluded: bool) -> str | None:
    """Why the experiment is kept out of report tables, or None. Raises
    `ExcludedExperimentError` for one kept out, unless `allow_excluded`."""
    reason = EXCLUDED_EXPERIMENTS.get(experiment.name)
    if reason is not None and not allow_excluded:
        raise ExcludedExperimentError(
            f"Experiment {experiment.name} is kept out of report tables: it {reason}. "
            "Expected an experiment to report, or --allow-excluded "  # pragma: no mutate
            "to aggregate it anyway, marked as such"  # pragma: no mutate - error wording
        )
    return reason


def read_runs(db: Any, experiment_id: str) -> list[StoredRun]:
    """Every `replay_run` row of the experiment. `db`: a psycopg connection."""
    rows = db.execute(_SELECT_RUNS, (experiment_id,)).fetchall()
    return [
        StoredRun(run_id, ReplayWindow(start, end), status, started_at)
        for run_id, start, end, status, started_at in rows
    ]


def select_runs(
    experiment: Experiment, runs: Sequence[StoredRun], scenarios: Sequence[Scenario]
) -> list[str]:
    """The replay run id that counts for each scenario, in order: the `done` run on the
    scenario's exact window started last. Raises `MissingRunsError` naming every scenario
    without one."""
    done = [run for run in runs if run.status == RunStatus.DONE.value]
    chosen: list[str] = []
    missing: list[str] = []
    for scenario in scenarios:
        on = [run for run in done if run.window == scenario.window]
        if on:
            chosen.append(
                max(on, key=lambda run: (run.started_at, run.replay_run_id)).replay_run_id
            )
        else:
            missing.append(scenario.name)
    if missing:
        raise MissingRunsError(
            f"Experiment {experiment.name} ({experiment.experiment_id}) has no done run on "
            f"{len(missing)} of {len(scenarios)} scenario(s): {', '.join(missing)}. Expected a "
            "done run on every scenario of the list: "  # pragma: no mutate - error wording
            "replay them first (just replay-scenarios)"  # pragma: no mutate - error wording
        )
    return chosen


def rescore(
    db: Any, s3: S3Client, scenario: Scenario, replay_run_id: str
) -> tuple[DetectionScore, list[date]]:
    """One run scored again from its stored rows against the labels: (score, the margin days
    without labels). Raises like the check before a replay when the labels no longer give the
    scenario (a cut window, another count, a dataset day without labels)."""
    window = scenario.window
    incidents, missing = read_incidents(s3, window)
    require_labelled_dataset_days(s3, missing)
    score = score_detections(incidents, read_detections(db, replay_run_id), window)
    found = int(score.metrics["detection.incidents"])
    require_expected_incidents(found, scenario.expected_incidents, window)
    return score, missing


def compute_result(db: Any, s3: S3Client, request: ResultRequest) -> ExperimentResult:
    """Read only: the result of `request`. Every refusal comes before anything is logged;
    scenarios that overlap are refused by the pool (`pool_scores`), after the reads."""
    experiment = request.experiment
    excluded = excluded_reason(experiment, request.allow_excluded)
    check_experiment(db, experiment)
    run_ids = select_runs(experiment, read_runs(db, experiment.experiment_id), request.scenarios)
    runs, missing_days = [], set()
    for scenario, run_id in zip(request.scenarios, run_ids, strict=True):
        score, missing = rescore(db, s3, scenario, run_id)
        runs.append(ScenarioRun(scenario, run_id, score))
        missing_days |= set(missing)
    pooled = pool_scores([run.score for run in runs])
    return ExperimentResult(experiment, excluded, tuple(runs), pooled, tuple(sorted(missing_days)))


def log_result(result: ExperimentResult) -> str:
    """One MLflow run for the result; returns its id."""
    experiment = result.experiment
    mlflow.set_experiment(RESULT_MLFLOW_EXPERIMENT)
    run_name = f"{experiment.name} over {len(result.runs)} scenario(s)"
    with mlflow.start_run(run_name=run_name, tags=_tags(result)) as run:
        mlflow.log_params(_params(result))
        log_run_provenance(DATASET_VERSION)
        mlflow.log_metrics(result.pooled.metrics)
        if result.pooled.undefined:
            mlflow.set_tags({f"undefined.{k}": why for k, why in result.pooled.undefined.items()})
        if result.missing_label_days:
            days = ",".join(str(day) for day in result.missing_label_days)
            mlflow.set_tags({MISSING_LABEL_DAYS_TAG: days})
        mlflow.log_text(experiment.config_json, "experiment.json")
        mlflow.log_dict(outcome_breakdown(result.pooled.outcomes), BREAKDOWN_ARTIFACT)
        mlflow.log_dict({"runs": runs_record(result)}, RUNS_ARTIFACT)
        mlflow.log_text(render_table(result), TABLE_ARTIFACT)
    return run.info.run_id


def _tags(result: ExperimentResult) -> dict[str, str]:
    tags = {
        "experiment_id": result.experiment.experiment_id,
        "experiment_name": result.experiment.name,
        "report_excluded": str(result.excluded is not None).lower(),
    }
    if result.excluded is not None:
        tags["report_excluded_reason"] = result.excluded
    return tags


def _params(result: ExperimentResult) -> dict[str, Any]:
    days = sorted({day for run in result.runs for day in run.scenario.window.days()})
    return {
        **scoring_params(),
        "experiment_id": result.experiment.experiment_id,
        "experiment_name": result.experiment.name,
        "scenarios": ",".join(run.scenario.name for run in result.runs),
        "scenario_count": len(result.runs),
        "replay_run_ids": ",".join(run.replay_run_id for run in result.runs),
        "replayed_days": ",".join(str(day) for day in days),
    }


def runs_record(result: ExperimentResult) -> list[dict[str, Any]]:
    """Each run pooled, in the order of the request: its scenario, its id, its own counts
    and its matching, for a reader who audits the pool."""
    return [
        {
            "scenario": run.scenario.name,
            "scenario_kind": run.scenario.kind.value,
            "scenario_day": str(run.scenario.day),
            "replay_run_id": run.replay_run_id,
            "counts": {name: run.score.metrics[f"detection.{name}"] for name in _RUN_COUNTS},
            "matching": matching_record(run.score),
        }
        for run in result.runs
    ]


_RUN_COUNTS = ("incidents", "incidents_detected", "detections", "duplicates", "false_positives")


def render_table(result: ExperimentResult) -> str:
    """The result as printed and logged: the metrics with their counts, the breakdown, the
    runs pooled."""
    experiment = result.experiment
    lines = []
    if result.excluded is not None:
        lines.append(f"KEPT OUT OF REPORT TABLES, aggregated on request: it {result.excluded}")
    lines += [
        f"Experiment {experiment.name} ({experiment.experiment_id}), "
        f"{len(result.runs)} scenario(s): {', '.join(r.scenario.name for r in result.runs)}",
        "",
        *_metric_lines(result.pooled),
    ]
    breakdown = outcome_breakdown(result.pooled.outcomes)
    for key in ("reason", "component"):
        lines += ["", f"{key:<24} {'incidents':>9} {'detected':>9} {'missed':>9}"]
        lines += [
            f"{value:<24} {c['incidents']:>9} {c['detected']:>9} {c['missed']:>9}"
            for value, c in breakdown[key].items()
        ]
    lines += [
        "",
        f"{'scenario':<16} {'replay run id':<33} {'incidents':>9} {'detected':>9} "
        f"{'detections':>10} {'false pos.':>10}",
    ]
    for run in result.runs:
        m = run.score.metrics
        lines.append(
            f"{run.scenario.name:<16} {run.replay_run_id:<33} {m['detection.incidents']:>9.0f} "
            f"{m['detection.incidents_detected']:>9.0f} {m['detection.detections']:>10.0f} "
            f"{m['detection.false_positives']:>10.0f}"
        )
    return "\n".join(lines)


def _metric_lines(pooled: PooledScore) -> list[str]:
    m, undefined = pooled.metrics, pooled.undefined

    def value(name: str, digits: int) -> str:
        return "undefined" if name in undefined else f"{m[name]:.{digits}f}"

    detected, incidents = m["detection.incidents_detected"], m["detection.incidents"]
    interval = (
        f", {BOOTSTRAP_CONFIDENCE:.0%} CI [{m['detection.rate_ci_low']:.3f}, "
        f"{m['detection.rate_ci_high']:.3f}]"
        if "detection.rate" in m
        else f" ({undefined['detection.rate']})"
    )
    over = f"over {detected:.0f} detected incident(s)"
    rows = [
        ("detection rate", value("detection.rate", 3), f"{detected:.0f}/{incidents:.0f}{interval}"),
        ("delay median (s)", value("detection.delay_median_s", 1), over),
        ("delay p90 (s)", value("detection.delay_p90_s", 1), over),
        (
            "detections",
            f"{m['detection.detections']:.0f}",
            f"{m['detection.matches']:.0f} match(es), {m['detection.duplicates']:.0f} "
            f"duplicate(s), {m['detection.false_positives']:.0f} false positive(s)",
        ),
        (
            "false positives / hour",
            value("detection.false_positives_per_hour", 3),
            f"{m['detection.false_positives']:.0f} over {m['detection.normal_period_hours']:.2f} "
            f"h of normal period, {m['detection.replayed_hours']:.2f} h replayed",
        ),
    ]
    return [f"{'metric':<24} {'value':>9}  counts"] + [
        f"{name:<24} {shown:>9}  {note}" for name, shown, note in rows
    ]
