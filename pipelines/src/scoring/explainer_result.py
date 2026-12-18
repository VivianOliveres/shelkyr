"""The explainer's result on a trigger supplied at t0 (`.claude/decisions/evaluation.md`,
2026-12-18), offline and label-aware: `just score-explainer`.

    just score-explainer tuning --wait 180
    just score-explainer train --wait 600

A scenario is a name of the catalogue (`scenarios/bank.toml`), `days` for every day scenario,
or `train` or `tuning` for the day scenarios of that role (`scoring.catalogue`). For each
incident of the listed scenarios, a trigger at its t0 (`scoring.supplied_trigger`); the
explainer reads up to the trigger time plus `--wait`, one of the three waits, and gives its
ranked candidates; each incident is scored by `scoring.root_cause` and every metric is
computed once over the pooled incidents.

The explainer is the constant of `explainer.constant`, the number to beat (`rca-evaluation`
rule 11), fitted here on the labels of the train days and nothing else; scored on a train day,
the result is in-sample and says so.

A list holding a scenario of an eval day is refused before anything is read unless
`--eval-days-granted-by-owner` is given (`scoring.day_roles`). The first line of the table
names the day roles pooled, the stage and the wait.

Reads: the labels (`scoring.labels`), the train days' and the listed scenarios'. No telemetry.
Writes: one MLflow run (experiment `RESULT_MLFLOW_EXPERIMENT`): the day roles, the stage, the
wait, the explainer's parameters, the scoring parameters, the code provenance, the metrics,
every incident with its trigger and candidates, the breakdowns and the table.

Exit codes: 0, the result is logged; 2, the arguments are refused; 1, a refusal this command
raises on purpose (`EXPECTED_ERRORS`), logged in one line without a traceback.
"""

import argparse
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

import mlflow

from config import Config, get_config
from explainer.constant import NAME, ConstantExplainer, fit_constant_explainer
from ml.reproducibility import log_run_provenance
from replayer.isolation import ForeignEndpointError, require_shelkyr_endpoints
from replayer.replay import DATASET_VERSION
from scoring.catalogue import (
    DAY_SCENARIOS,
    ROLE_SCENARIOS,
    catalogue_path,
    read_catalogue,
    select_scenarios,
)
from scoring.day_roles import (
    EVAL_DAYS_FLAG,
    TRAIN_DAYS,
    DayRole,
    EvalDaysNotGrantedError,
    TrainDaysOnlyError,
    require_eval_days_granted,
    roles_in_order,
    roles_line,
)
from scoring.detection import incidents_inside, require_disjoint_windows
from scoring.labels import read_dataset_incidents, read_incidents, require_labelled_dataset_days
from scoring.replay_run import (
    MISSING_LABEL_DAYS_TAG,
    ExpectedIncidentsError,
    require_expected_incidents,
)
from scoring.root_cause import (
    TOP_K,
    Element,
    IncidentResult,
    RootCauseScore,
    UnknownLabelError,
    breakdown,
    metric_name,
    pool_results,
    result_record,
    scoring_params,
)
from scoring.scenarios import Scenario
from scoring.supplied_trigger import (
    STAGE,
    TIME_ELEMENT_NOTE,
    WAITS,
    Trigger,
    explain_supplied,
    supplied_triggers,
)
from storage.s3_client import MissingPartitionError, S3Client
from utils.logging import get_logger

logger = get_logger(__name__)
EXIT_FAILED = 1
# Apart from the detection results: a search of those finds no explainer result.
RESULT_MLFLOW_EXPERIMENT = "explainer-result"
INCIDENTS_ARTIFACT = "result/incidents.json"
BREAKDOWN_ARTIFACT = "result/breakdown.json"
TABLE_ARTIFACT = "result/table.txt"
EXPECTED_ERRORS: tuple[type[Exception], ...] = (
    ForeignEndpointError,  # an endpoint is not Shelkyr's
    EvalDaysNotGrantedError,  # a scenario of an eval day, without the owner's grant
    MissingPartitionError,  # a labels day is absent
    ExpectedIncidentsError,  # the labels changed since: another count than the scenario's
    TrainDaysOnlyError,  # the labels of the train days hold an incident of another day
    UnknownLabelError,  # a label off the closed lists
)
_ELEMENT_NAMES = {Element.ALL: "all three"}


@dataclass(frozen=True)
class ExplainerRequest:
    scenarios: tuple[Scenario, ...]  # in the order given
    wait: timedelta  # one of `WAITS`
    eval_days_granted: bool = False  # the owner granted scoring the eval days, this time


@dataclass(frozen=True)
class ScenarioExplained:
    scenario: Scenario
    explained: tuple[tuple[Trigger, IncidentResult], ...]  # earliest first


@dataclass(frozen=True)
class ExplainerResult:
    explainer: ConstantExplainer
    wait: timedelta
    scenarios: tuple[ScenarioExplained, ...]  # in the order of the request
    score: RootCauseScore
    missing_label_days: tuple[date, ...]  # margin days without labels, read as no incident

    @property
    def listed(self) -> list[Scenario]:
        return [explained.scenario for explained in self.scenarios]

    @property
    def scored_days(self) -> tuple[date, ...]:
        return tuple(sorted({day for s in self.listed for day in s.window.days()}))

    @property
    def in_sample_days(self) -> tuple[date, ...]:
        """The days scored that the explainer was fitted on."""
        return tuple(day for day in self.scored_days if day in self.explainer.fitted_on)


def wait_choices() -> list[int]:
    """The waits the command offers, in seconds."""
    return [int(wait.total_seconds()) for wait in WAITS]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scoring.explainer_result",
        description=__doc__,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "scenarios",
        nargs="+",
        metavar="SCENARIO",  # pragma: no mutate - help wording
        help=f"A scenario name, '{DAY_SCENARIOS}' for every day scenario, or "  # pragma: no mutate
        f"{' or '.join(ROLE_SCENARIOS)} for the day scenarios of that role",  # pragma: no mutate
    )
    parser.add_argument(
        "--wait",
        type=int,
        required=True,
        choices=wait_choices(),
        help="Seconds after the trigger the explainer may read up to",  # pragma: no mutate
    )
    parser.add_argument(
        EVAL_DAYS_FLAG,
        action="store_true",
        help="The owner granted scoring the eval days, this time",  # pragma: no mutate - help
    )
    return parser


def parse_request(argv: list[str] | None = None) -> ExplainerRequest:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        scenarios = select_scenarios(args.scenarios, read_catalogue(catalogue_path()))
        require_disjoint_windows([(scenario.name, scenario.window) for scenario in scenarios])
    except ValueError as error:  # CatalogueError, OverlappingWindowsError
        parser.error(str(error))
    return ExplainerRequest(
        tuple(scenarios), timedelta(seconds=args.wait), args.eval_days_granted_by_owner
    )


def compute_result(s3: S3Client, request: ExplainerRequest) -> ExplainerResult:
    """Read only: the constant fitted on the train days' labels, then each scenario's
    incidents explained from a trigger at their t0 and scored. An eval scenario without the
    grant is refused before anything is read."""
    require_eval_days_granted(request.scenarios, request.eval_days_granted)
    train = read_dataset_incidents(s3, list(TRAIN_DAYS))
    explainer = fit_constant_explainer(train, TRAIN_DAYS)
    triggered, scenario_of, missing_days = [], {}, set()
    for scenario in request.scenarios:
        incidents, missing = read_incidents(s3, scenario.window)
        require_labelled_dataset_days(s3, missing)
        inside = incidents_inside(incidents, scenario.window)
        require_expected_incidents(len(inside), scenario.expected_incidents, scenario.window)
        for trigger, incident in supplied_triggers(scenario.name, inside):
            triggered.append((trigger, incident))
            scenario_of[trigger.trigger_id] = scenario.name
        missing_days |= set(missing)
    # One call over every scenario: the triggers are explained in time order across them.
    explained = explain_supplied(explainer, triggered, request.wait)
    scenarios = tuple(
        ScenarioExplained(
            scenario, tuple(e for e in explained if scenario_of[e[0].trigger_id] == scenario.name)
        )
        for scenario in request.scenarios
    )
    # Pooled in time order: the interval does not depend on the order the scenarios are listed.
    score = pool_results([result for _, result in explained])
    return ExplainerResult(explainer, request.wait, scenarios, score, tuple(sorted(missing_days)))


def log_result(result: ExplainerResult) -> str:
    """One MLflow run for the result; returns its id."""
    mlflow.set_experiment(RESULT_MLFLOW_EXPERIMENT)
    roles = ", ".join(roles_in_order(result.listed))
    run_name = f"{NAME} on {roles}, wait {result.wait.total_seconds():.0f} s"
    with mlflow.start_run(run_name=run_name, tags=_tags(result)) as run:
        mlflow.log_params(_params(result))
        log_run_provenance(DATASET_VERSION)
        mlflow.log_metrics(result.score.metrics)
        if result.score.undefined:
            mlflow.set_tags({f"undefined.{k}": why for k, why in result.score.undefined.items()})
        if result.missing_label_days:
            days = ",".join(str(day) for day in result.missing_label_days)
            mlflow.set_tags({MISSING_LABEL_DAYS_TAG: days})
        mlflow.log_dict({"incidents": incidents_record(result)}, INCIDENTS_ARTIFACT)
        mlflow.log_dict(breakdown(result.score.results), BREAKDOWN_ARTIFACT)
        mlflow.log_text(render_table(result), TABLE_ARTIFACT)
    return run.info.run_id


def _tags(result: ExplainerResult) -> dict[str, str]:
    return {
        "day_roles": ",".join(roles_in_order(result.listed)),
        "eval_days_scored": str(DayRole.EVAL in roles_in_order(result.listed)).lower(),
        "stage": STAGE,
        "explainer_name": NAME,
        "in_sample": str(bool(result.in_sample_days)).lower(),
        "time_given_by_trigger": "true",
        "time_element_note": TIME_ELEMENT_NOTE,
    }


def _params(result: ExplainerResult) -> dict[str, Any]:
    return {
        **scoring_params(),
        **result.explainer.params(),
        "stage": STAGE,
        "wait_s": int(result.wait.total_seconds()),
        "scenarios": ",".join(scenario.name for scenario in result.listed),
        "scenario_count": len(result.listed),
        "scored_days": ",".join(str(day) for day in result.scored_days),
    }


def incidents_record(result: ExplainerResult) -> list[dict[str, Any]]:
    """Every incident scored, in the order of the request, with its trigger, the instant the
    explainer could read up to, its label, its candidates and their ranks."""
    return [
        {
            "scenario": explained.scenario.name,
            "trigger_id": trigger.trigger_id,
            "trigger_time": _iso(trigger.time),
            "read_until": _iso(trigger.read_until(result.wait)),
            **result_record(incident_result),
        }
        for explained in result.scenarios
        for trigger, incident_result in explained.explained
    ]


def render_table(result: ExplainerResult) -> str:
    """The result as printed and logged."""
    fitted = result.explainer
    incidents = int(result.score.metrics["root_cause.incidents"])
    lines = [
        f"{roles_line(result.listed)}. Stage: {STAGE}, wait {result.wait.total_seconds():.0f} s",
        f"Explainer {NAME}: {fitted.component}, {fitted.reason} at the trigger time; fitted on "
        f"{fitted.incidents} incident(s) of {', '.join(str(d) for d in fitted.fitted_on)}; "
        "reads no telemetry",
        f"TIME GIVEN BY THE TRIGGER: {TIME_ELEMENT_NOTE}",
    ]
    if result.in_sample_days:
        days = ", ".join(str(day) for day in result.in_sample_days)
        lines.append(
            f"IN-SAMPLE: scored on days the explainer was fitted on ({days}): not a measure of "
            "what it does on other days"
        )
    lines += [
        f"{len(result.listed)} scenario(s): {', '.join(s.name for s in result.listed)}; "
        f"{incidents} incident(s)",
        "",
        f"{'element':<12}" + "".join(f"{f'top-{k}':<30}" for k in TOP_K),
        *(_element_line(result.score, element) for element in Element),
        "",
        _candidates_line(result.score),
    ]
    tables = breakdown(result.score.results)
    for key in ("reason", "component"):
        lines += ["", f"{key:<30} {'incidents':>9}" + "".join(f"{h:>9}" for h in _HEADS)]
        lines += [
            f"{value:<30} {counts['incidents']:>9}"
            + "".join(f"{counts[column]:>9}" for column in _COLUMNS)
            for value, counts in tables[key].items()
        ]
    return "\n".join(lines)


_COLUMNS = [metric_name(e, k).removeprefix("root_cause.") for e in Element for k in TOP_K]
_HEADS = [f"{e.value[:6]}@{k}" for e in Element for k in TOP_K]


def _element_line(score: RootCauseScore, element: Element) -> str:
    """`right/incidents share [low, high]` at each k; `undefined` with no incident."""
    m = score.metrics
    cells = []
    for k in TOP_K:
        name = metric_name(element, k)
        counts = f"{m[name]:.0f}/{m['root_cause.incidents']:.0f}"
        if f"{name}_share" in m:
            interval = f"[{m[f'{name}_ci_low']:.3f}, {m[f'{name}_ci_high']:.3f}]"
            cells.append(f"{counts} {m[f'{name}_share']:.3f} {interval}")
        else:
            cells.append(f"{counts} undefined")
    return f"{_ELEMENT_NAMES.get(element, element.value):<12}" + "".join(
        f"{cell:<30}" for cell in cells
    )


def _candidates_line(score: RootCauseScore) -> str:
    m = score.metrics
    return (
        f"candidates: {m['root_cause.candidates']:.0f} over {m['root_cause.incidents']:.0f} "
        f"incident(s); invalid (off the closed lists): {m['root_cause.invalid_candidates']:.0f}; "
        f"incidents without a candidate: {m['root_cause.incidents_without_candidate']:.0f}"
    )


def run(request: ExplainerRequest, config: Config) -> str:
    """Compute, log and print the result; returns its MLflow run id."""
    # Refused before any client opens; `compute_result` checks again, for its own callers.
    require_eval_days_granted(request.scenarios, request.eval_days_granted)
    require_shelkyr_endpoints(config)
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    result = compute_result(S3Client.from_config(config), request)
    run_id = log_result(result)
    logger.info("Result logged to MLflow run %s:\n%s", run_id, render_table(result))
    return run_id


def main(argv: list[str] | None = None) -> int:
    request = parse_request(argv)
    try:
        run(request, get_config())
    except EXPECTED_ERRORS as error:
        logger.error("Explainer scoring refused by %s: %s", type(error).__name__, error)
        return EXIT_FAILED
    return 0


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat()


if __name__ == "__main__":
    raise SystemExit(main())
