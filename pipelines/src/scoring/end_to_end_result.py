"""The explainer's result at the end-to-end stage (`.claude/decisions/evaluation.md`,
2026-12-19; `scoring.end_to_end`), offline and label-aware: `just score-end-to-end`.

    just score-end-to-end tuning --wait 300 --explainer rules-v2 \
        --calibration family-calibration-train-v2
    just score-end-to-end train --wait 300

The arguments are those of `just score-explainer` (`scoring.explainer_result`), and so are the
explainers: the constant of the train days by default, a version of the rules explainer, or a
prompt of the LLM explainer, scored `--repeats` times in one MLflow run with a run per repeat
inside it (`scoring.llm_result`).
The detector is the frozen one the rules explainer reads, `DETECTOR_EXPERIMENT`: its result
on the scenarios is `just aggregate`'s, the same function (`scoring.experiment_result`), so
the latest `done` run of each scenario counts and a scenario without one refuses the result;
nothing is replayed. Each `detection` row of those runs is a trigger explained up to its time
plus `--wait`. The detections are scored twice by `scoring.detection`, every one and with the
dismissed ones removed; each incident is scored by `scoring.root_cause` on the candidates of
its matched detection, over every incident and over the detected ones.

A list holding a scenario of an eval day is refused before anything is read unless
`--eval-days-granted-by-owner` is given (`scoring.day_roles`). The first line of the table
names the day roles pooled, the stage and the wait.

Reads: the experiment file of the detector, its `replay_run` and `detection` rows (Postgres,
read only), the labels and the exclusions (`scoring.labels`, `scoring.exclusions`); for a
rules explainer, the bronze telemetry around each detection up to its read limit and the two
normal states (Postgres); for the constant, the labels of the train days.
Writes: one MLflow run (experiment `RESULT_MLFLOW_EXPERIMENT` of `scoring.explainer_result`,
tag `stage`): the day roles, the stage, the wait, the detector and its runs, the explainer's
parameters, the scoring parameters, the code provenance, the metrics of both detection rows and
of both root-cause pools, every detection with its verdicts and candidates, every incident,
the matching, the breakdowns and the table.

Exit codes: 0, the result is logged; 2, the arguments are refused; 1, a refusal this command
raises on purpose (`EXPECTED_ERRORS`), logged in one line without a traceback.
"""

from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

import mlflow
import psycopg

from config import Config, get_config
from explainer.llm import LlmExplainer
from explainer.llm_prompt import PROMPTS
from ml.reproducibility import log_run_provenance
from replayer.isolation import require_shelkyr_endpoints
from replayer.replay import DATASET_VERSION
from scoring import aggregate, explainer_result
from scoring.day_roles import require_eval_days_granted, roles_in_order, roles_line
from scoring.detection import (
    DetectionScore,
    MixedExclusionsError,
    PooledScore,
    matching_record,
    pool_scores,
    scoring_params,
)
from scoring.end_to_end import (
    STAGE,
    DetectionExplained,
    IncidentExplained,
    explain_detections,
    explain_incidents,
    root_cause_scores,
    without_dismissed,
)
from scoring.exclusions import exclusions_path, read_exclusions
from scoring.experiment_result import (
    ExperimentResult,
    ResultRequest,
    breakdown_record,
    false_positive_row,
    metric_lines,
    no_incident_heading,
    table_lines,
    versions_text,
)
from scoring.experiment_result import compute_result as compute_detector_result
from scoring.explainer_result import (
    RESULT_MLFLOW_EXPERIMENT,
    ExplainerRequest,
    Scored,
    breakdown_lines,
    build_parser,
    caveat_lines,
    days_of,
    detector_experiment,
    element_lines,
    explainer_or_constant,
    first_pair,
    known_before,
    known_params,
    known_tags,
    load_llm_explainer,
    load_rules_explainer,
    parse_request,
    time_line,
    time_tags,
    workers_of,
)
from scoring.llm_result import (
    Repeat,
    is_repeat,
    llm_artifacts,
    llm_lines,
    llm_metrics,
    log_repeats,
    repeat_name,
    repeat_params,
)
from scoring.replay_run import MISSING_LABEL_DAYS_TAG
from scoring.root_cause import RootCauseScore, breakdown, result_record
from scoring.root_cause import scoring_params as root_cause_params
from scoring.scenarios import Scenario
from storage.s3_client import S3Client
from utils.logging import get_logger

logger = get_logger(__name__)
EXIT_FAILED = 1
# Both commands' refusals, since this one reads what each reads, and the exclusions list
# changed between the two detection rows (`without_dismissed`).
EXPECTED_ERRORS: tuple[type[Exception], ...] = tuple(
    dict.fromkeys(
        (*aggregate.EXPECTED_ERRORS, *explainer_result.EXPECTED_ERRORS, MixedExclusionsError)
    )
)
# The metrics of the second detection row and of the detected incidents: the names of the
# scoring modules, under a prefix.
AFTER_DISMISSAL = "after_dismissal."
DETECTED = "detected."
DETECTIONS_ARTIFACT = "result/detections.json"
INCIDENTS_ARTIFACT = "result/incidents.json"
MATCHING_ARTIFACT = "result/matching.json"
BREAKDOWN_ARTIFACT = "result/breakdown.json"
TABLE_ARTIFACT = "result/table.txt"
DETECTOR_ARTIFACT = "detector_experiment.json"
EVERY_DETECTION_HEADING = "Every detection: the detector alone, the row of `just aggregate`"
AFTER_DISMISSAL_HEADING = "Dismissed removed: the detector and the explainer"
TIME_NOTE = (
    "a candidate's time is the detection time, right when within the tolerance of t0: the "
    "time element measures the detection's delay"
)


@dataclass(frozen=True)
class EndToEndResult:
    explainer: Scored
    wait: timedelta
    detector: ExperimentResult  # every detection: the result `just aggregate` gives
    after_dismissal: PooledScore  # the dismissed detections removed
    after_runs: tuple[DetectionScore, ...]  # per run, in the order of `detector.runs`
    detections: tuple[DetectionExplained, ...]  # in the order they were explained
    incidents: tuple[IncidentExplained, ...]  # earliest first
    score: RootCauseScore  # over every incident
    detected_score: RootCauseScore  # over the incidents with a matched detection

    @property
    def listed(self) -> list[Scenario]:
        return [run.scenario for run in self.detector.runs]

    @property
    def scored_days(self) -> tuple[date, ...]:
        return days_of(self.listed)

    @property
    def dismissed(self) -> int:
        return sum(explained.dismissed for explained in self.detections)


def compute_result(
    db: Any, s3: S3Client, request: ExplainerRequest, explainer: Any = None
) -> EndToEndResult:
    """Read only: the end-to-end result of `request`, its explainer `explainer`, or the
    constant of the train days when None. An eval scenario without the grant is refused before
    anything is read, by the detector's result, the first read; a scenario without a `done` run
    of the detector refuses the result."""
    detector = compute_detector_result(
        db,
        s3,
        ResultRequest(
            detector_experiment(), request.scenarios, eval_days_granted=request.eval_days_granted
        ),
    )
    scored = explainer_or_constant(s3, explainer)
    runs = [(run.scenario.name, run.score) for run in detector.runs]
    detections = explain_detections(
        scored,
        [(name, [verdict.detection for verdict in score.verdicts]) for name, score in runs],
        request.wait,
        workers_of(scored),
    )
    dismissed: dict[str, set[int]] = defaultdict(set)
    for explained in detections:
        if explained.dismissed:
            dismissed[explained.scenario].add(explained.detection.sequence)
    exclusions = read_exclusions(exclusions_path())
    after = [(name, without_dismissed(score, dismissed[name], exclusions)) for name, score in runs]
    incidents = explain_incidents(after, detections)
    every, detected = root_cause_scores(incidents)
    return EndToEndResult(
        scored,
        request.wait,
        detector,
        pool_scores([score for _, score in after]),
        tuple(score for _, score in after),
        tuple(detections),
        tuple(incidents),
        every,
        detected,
    )


def log_result(result: EndToEndResult) -> str:
    """One MLflow run for the result, inside the run of its repeats for a repeat of a model;
    returns its id."""
    mlflow.set_experiment(RESULT_MLFLOW_EXPERIMENT)
    explainer = result.explainer
    name = run_name(result) + repeat_name(explainer)
    with mlflow.start_run(run_name=name, tags=_tags(result), nested=is_repeat(explainer)) as run:
        mlflow.log_params({**_params(result), **repeat_params(explainer)})
        for path, record in llm_artifacts(explainer).items():
            mlflow.log_dict(record, path)
        log_run_provenance(DATASET_VERSION)
        mlflow.log_metrics(metrics_of(result))
        undefined = undefined_of(result)
        if undefined:
            mlflow.set_tags({f"undefined.{k}": why for k, why in undefined.items()})
        missing = result.detector.missing_label_days
        if missing:
            mlflow.set_tags({MISSING_LABEL_DAYS_TAG: ",".join(str(day) for day in missing)})
        mlflow.log_text(result.detector.experiment.config_json, DETECTOR_ARTIFACT)
        mlflow.log_dict({"detections": detections_record(result)}, DETECTIONS_ARTIFACT)
        mlflow.log_dict({"incidents": incidents_record(result)}, INCIDENTS_ARTIFACT)
        mlflow.log_dict({"runs": matching_of(result)}, MATCHING_ARTIFACT)
        mlflow.log_dict(breakdowns(result), BREAKDOWN_ARTIFACT)
        mlflow.log_text(render_table(result), TABLE_ARTIFACT)
    return run.info.run_id


def run_name(result: EndToEndResult) -> str:
    roles = ", ".join(roles_in_order(result.listed))
    wait = f"wait {result.wait.total_seconds():.0f} s"
    return f"{result.explainer.title} end to end on {roles}, {wait}"


def _repeat(result: EndToEndResult) -> Repeat:
    """What the summary of the repeats reads of one."""
    firsts = {e.trigger.trigger_id: first_pair(e.candidates) for e in result.detections}
    table = render_table(result)
    return Repeat(
        run_name(result), _tags(result), _params(result), metrics_of(result), firsts, table
    )


def metrics_of(result: EndToEndResult) -> dict[str, float]:
    """Every detection's metrics under the scoring module's names, the second row's under
    `AFTER_DISMISSAL`, the root cause over every incident under its module's names and over
    the detected ones under `DETECTED`, and the counts of the stage."""
    return {
        **result.detector.pooled.metrics,
        **{AFTER_DISMISSAL + k: v for k, v in result.after_dismissal.metrics.items()},
        **result.score.metrics,
        **{DETECTED + k: v for k, v in result.detected_score.metrics.items()},
        "end_to_end.detections_explained": len(result.detections),
        "end_to_end.detections_dismissed": result.dismissed,
        **llm_metrics(result.explainer),
    }


def undefined_of(result: EndToEndResult) -> dict[str, str]:
    """The metrics without a value, under the names of `metrics_of`, with the reason."""
    return {
        **result.detector.pooled.undefined,
        **{AFTER_DISMISSAL + k: v for k, v in result.after_dismissal.undefined.items()},
        **result.score.undefined,
        **{DETECTED + k: v for k, v in result.detected_score.undefined.items()},
    }


def _tags(result: EndToEndResult) -> dict[str, str]:
    detector = result.detector.experiment
    return {
        **known_tags(result.explainer, result.listed, STAGE),
        "detector_experiment_name": detector.name,
        "detector_experiment_id": detector.experiment_id,
        "time_given_by_trigger": "false",
        **time_tags(result.explainer),
    }


def _params(result: EndToEndResult) -> dict[str, Any]:
    runs = result.detector.runs
    return {
        **scoring_params(result.detector.pooled.exclusions_version),
        **root_cause_params(),
        **known_params(result.explainer, result.listed, result.wait, STAGE),
        "detector.experiment_name": result.detector.experiment.name,
        "detector.experiment_id": result.detector.experiment.experiment_id,
        "detector.replay_run_ids": ",".join(run.replay_run_id for run in runs),
        "detector.service_versions": ";".join(
            sorted({versions_text(run.service_versions) for run in runs})
        ),
    }


def detections_record(result: EndToEndResult) -> list[dict[str, Any]]:
    """Every detection in the order it was explained: its run, its row, its verdict on each
    detection row (None after its dismissal), the read limit and its candidates."""
    run_of = {run.scenario.name: run for run in result.detector.runs}
    after_of = {
        (run.scenario.name, verdict.detection.sequence): verdict.verdict.value
        for run, score in zip(result.detector.runs, result.after_runs, strict=True)
        for verdict in score.verdicts
    }
    before_of = {
        (run.scenario.name, verdict.detection.sequence): verdict.verdict.value
        for run in result.detector.runs
        for verdict in run.score.verdicts
    }
    records = []
    for explained in result.detections:
        key = (explained.scenario, explained.detection.sequence)
        detection = explained.detection
        records.append(
            {
                "scenario": explained.scenario,
                "replay_run_id": run_of[explained.scenario].replay_run_id,
                "sequence": detection.sequence,
                "detected_at": _iso(detection.detected_at),
                "component": detection.component,
                "verdict": before_of[key],
                "verdict_after_dismissal": after_of.get(key),
                "dismissed": explained.dismissed,
                # Said when it is so: without a usable answer the detection is not dismissed.
                **({} if explained.answered else {"answered": False}),
                "trigger_id": explained.trigger.trigger_id,
                "read_until": _iso(explained.trigger.read_until(result.wait)),
                "candidates": [
                    {
                        "rank": rank,
                        "component": candidate.component,
                        "reason": candidate.reason,
                        "time": _iso(candidate.time),
                        "valid": candidate.valid,
                    }
                    for rank, candidate in enumerate(explained.candidates, start=1)
                ],
            }
        )
    return records


def incidents_record(result: EndToEndResult) -> list[dict[str, Any]]:
    """Every incident, earliest first: its scenario, its matched detection on the row with the
    dismissals removed and its delay, its label, its candidates and the rank of each
    element."""
    return [
        {
            "scenario": incident.scenario,
            "matched_sequence": None if match is None else match.sequence,
            "matched_component": None if match is None else match.component,
            "delay_s": None if delay is None else delay.total_seconds(),
            **result_record(incident.result),
        }
        for incident in result.incidents
        for match, delay in [(incident.outcome.match, incident.outcome.delay)]
    ]


def matching_of(result: EndToEndResult) -> list[dict[str, Any]]:
    """Each run's matching (`matching_record`) on both detection rows."""
    return [
        {
            "scenario": run.scenario.name,
            "replay_run_id": run.replay_run_id,
            "every_detection": matching_record(run.score),
            "after_dismissal": matching_record(after),
        }
        for run, after in zip(result.detector.runs, result.after_runs, strict=True)
    ]


def breakdowns(result: EndToEndResult) -> dict[str, Any]:
    """Root cause per reason and per component, over every incident and over the detected
    ones; detection per reason, per component and per exclusion category, on both rows."""
    return {
        "root_cause": breakdown(result.score.results),
        "root_cause_detected": breakdown(result.detected_score.results),
        "detection": breakdown_record(result.detector.pooled),
        "detection_after_dismissal": breakdown_record(result.after_dismissal),
    }


def render_table(result: EndToEndResult) -> str:
    """The result as printed and logged."""
    detector = result.detector
    every = int(result.score.metrics["root_cause.incidents"])
    detected = int(result.detected_score.metrics["root_cause.incidents"])
    return "\n".join(
        [
            f"{roles_line(result.listed)}. Stage: {STAGE} of {detector.experiment.name}, wait "
            f"{result.wait.total_seconds():.0f} s",
            result.explainer.describe(),
            time_line(result.explainer, f"TIME FROM THE DETECTION: {TIME_NOTE}"),
            *caveat_lines(result.explainer, result.scored_days),
            f"Detector {detector.experiment.name} ({detector.experiment.experiment_id}), "
            f"{len(detector.runs)} scenario(s): "
            + ", ".join(f"{run.scenario.name} {run.replay_run_id}" for run in detector.runs),
            f"{len(result.detections)} detection(s) explained, {result.dismissed} dismissed",
            "",
            *detection_lines(result),
            "",
            f"Root cause over every incident ({every}): an undetected one has no candidate",
            *element_lines(result.score),
            "",
            f"Root cause over the detected incidents ({detected})",
            *element_lines(result.detected_score),
            *llm_lines(result.explainer),
            "",
            "Root cause over every incident, per reason and per component",
            *breakdown_lines(result.score.results),
        ]
    )


def detection_lines(result: EndToEndResult) -> list[str]:
    """Each detection row as `just aggregate` renders it, then the false positives of the
    scenarios without incident apart (rule 6: a day without incident has almost no traffic, so
    its rate is not that of a busy day)."""
    lines = [
        EVERY_DETECTION_HEADING,
        *metric_lines(result.detector.pooled),
        "",
        AFTER_DISMISSAL_HEADING,
        *metric_lines(result.after_dismissal),
    ]
    quiet = [
        (run, after)
        for run, after in zip(result.detector.runs, result.after_runs, strict=True)
        if not run.score.outcomes
    ]
    if quiet:
        rows = [
            false_positive_row(pool_scores([run.score for run, _ in quiet]), "every detection"),
            false_positive_row(pool_scores([after for _, after in quiet]), "dismissed removed"),
        ]
        lines += [
            "",
            no_incident_heading([run for run, _ in quiet]),
            *table_lines("detection row", rows),
        ]
    return lines


def run(request: ExplainerRequest, config: Config) -> str:
    """Compute, log and print the result; returns its MLflow run id."""
    # Refused before any client opens; `compute_result` refuses too, for its own callers.
    require_eval_days_granted(request.scenarios, request.eval_days_granted)
    require_shelkyr_endpoints(config)
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    s3 = S3Client.from_config(config)
    # autocommit: set, checked by require_shelkyr_endpoints; read only, it scores.
    with psycopg.connect(config.database_url or "", autocommit=True) as db:
        db.read_only = True
        explainer = None
        if request.explainer in PROMPTS:
            model = load_llm_explainer(db, s3, request, config.llm_base_url)
            return _run_repeats(db, s3, request, model)
        if request.explainer != explainer_result.NAME:
            explainer = load_rules_explainer(db, s3, request)
        result = compute_result(db, s3, request, explainer)
    run_id = log_result(result)
    logger.info("Result logged to MLflow run %s:\n%s", run_id, render_table(result))
    return run_id


def _run_repeats(db: Any, s3: S3Client, request: ExplainerRequest, explainer: LlmExplainer) -> str:
    """The same for a model, scored `request.repeats` times."""

    def score(one: LlmExplainer) -> Repeat:
        result = compute_result(db, s3, request, one)
        log_result(result)
        return _repeat(result)

    known = known_before(request, explainer, STAGE)
    run_id, table = log_repeats(explainer, request.repeats, score, known)
    logger.info("Result logged to MLflow run %s:\n%s", run_id, table)
    return run_id


def main(argv: list[str] | None = None) -> int:
    parser = build_parser("scoring.end_to_end_result", __doc__)
    request = parse_request(argv, parser)
    try:
        run(request, get_config())
    except EXPECTED_ERRORS as error:
        logger.error("End-to-end scoring refused by %s: %s", type(error).__name__, error)
        return EXIT_FAILED
    return 0


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat()


if __name__ == "__main__":
    raise SystemExit(main())
