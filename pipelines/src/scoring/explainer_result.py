"""The explainer's result on a trigger supplied at t0 (`.claude/decisions/evaluation.md`,
2026-12-18), offline and label-aware: `just score-explainer`.

    just score-explainer tuning --wait 180
    just score-explainer train --wait 600
    just score-explainer tuning --wait 300 --explainer rules-v1 \
        --calibration family-calibration-train-v1 [--source families] [--design D2]
    just score-explainer tuning --wait 300 --explainer rules-v2 \
        --calibration family-calibration-train-v2

A scenario is a name of the catalogue (`scenarios/bank.toml`), `days` for every day scenario,
or `train` or `tuning` for the day scenarios of that role (`scoring.catalogue`). For each
incident of the listed scenarios, a trigger at its t0 (`scoring.supplied_trigger`); the
explainer reads up to the trigger time plus `--wait`, one of the three waits, and gives its
ranked candidates; each incident is scored by `scoring.root_cause` and every metric is
computed once over the pooled incidents.

The explainer (`--explainer`) is, by default, the constant of `explainer.constant`, the number
to beat (`rca-evaluation` rule 11), fitted here on the labels of the train days and nothing
else. `rules-v1`, `rules-v2` and `rules-v3` are the versions of the rules explainer of
`explainer.rules` (`VERSIONS`): it reads the telemetry up to each trigger's read limit, the
normal state of levels its detector experiment names and the calibration `--calibration` names,
both read
from Postgres and fitted on train days only, and that experiment's quiet period; `--source`
(`rules`, the default, or `families`) and `--design` (`D1`, the default, or `D2`) choose its
variant and are refused with the constant. Scored on a day an explainer was fitted
on, the result is in-sample and says so.

A list holding a scenario of an eval day is refused before anything is read unless
`--eval-days-granted-by-owner` is given (`scoring.day_roles`). The first line of the table
names the day roles pooled, the stage and the wait.

Reads: the labels (`scoring.labels`) of the listed scenarios, and the train days' for the
constant. For a rules explainer: the bronze telemetry around each trigger, up to its read limit
(`explainer.telemetry`), the two normal states (Postgres, read only), the experiment file.
Writes: one MLflow run (experiment `RESULT_MLFLOW_EXPERIMENT`): the day roles, the stage, the
wait, the explainer's parameters, the scoring parameters, the code provenance, the metrics,
every incident with its trigger and candidates, the breakdowns and the table.

Exit codes: 0, the result is logged; 2, the arguments are refused; 1, a refusal this command
raises on purpose (`EXPECTED_ERRORS`), logged in one line without a traceback.
"""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

import mlflow
import psycopg

from config import Config, get_config
from explainer.calibration import KIND as CALIBRATION_KIND
from explainer.calibration import CalibrationMismatchError, calibration_of
from explainer.constant import NAME, ConstantExplainer, fit_constant_explainer
from explainer.rules import (
    DETECTOR_EXPERIMENT,
    VERSIONS,
    Design,
    DetectorEvidence,
    RulesExplainer,
    Source,
    rule_levels,
)
from ml.normal_state import UnknownVersionError, check_version_id, read_version
from ml.reproducibility import log_run_provenance
from ml.rule_features import LEVEL_KIND, DetectorRules
from replayer.experiment import Experiment, load_experiment
from replayer.isolation import ForeignEndpointError, require_shelkyr_endpoints
from replayer.replay import DATASET_VERSION
from scoring.catalogue import (
    DAY_SCENARIOS,
    ROLE_SCENARIOS,
    catalogue_path,
    read_catalogue,
    repository_root,
    select_scenarios,
)
from scoring.day_roles import (
    EVAL_DAYS_FLAG,
    TRAIN_DAYS,
    DayRole,
    EvalDaysNotGrantedError,
    TrainDaysOnlyError,
    day_role,
    require_eval_days_granted,
    require_train_days,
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
    UnknownVersionError,  # a normal state of the rules explainer is not written
    CalibrationMismatchError,  # its calibration was scored with other hand values
)
EXPLAINERS = (NAME, *VERSIONS)
_RULES_NAMES = f"{', '.join([*VERSIONS][:-1])} and {[*VERSIONS][-1]}"
# Said beside a result of a version that estimates the onset (`RulesExplainer.estimates_onset`),
# at both stages, in place of the note on the trigger's time.
ONSET_NOTE = (
    "a candidate's time is the explainer's estimate of the onset, at or before the trigger time "
    "(t0 at the supplied stage, the detection time end to end): the time element measures that "
    "estimate"
)
_ELEMENT_NAMES = {Element.ALL: "all three", Element.COMPONENT_REASON: "comp+reason"}
# The head of an element's columns in the breakdowns: its name's first six letters, but for
# component and reason together, whose six would be component's.
_ELEMENT_HEADS = {Element.COMPONENT_REASON: "c+r"}


@dataclass(frozen=True)
class ExplainerRequest:
    scenarios: tuple[Scenario, ...]  # in the order given
    wait: timedelta  # one of `WAITS`
    eval_days_granted: bool = False  # the owner granted scoring the eval days, this time
    explainer: str = NAME  # one of `EXPLAINERS`
    source: Source = Source.RULES  # of the rules explainer
    design: Design = Design.D1  # of the rules explainer
    calibration: str | None = None  # the calibration version of the rules explainer


@dataclass(frozen=True)
class ScenarioExplained:
    scenario: Scenario
    explained: tuple[tuple[Trigger, IncidentResult], ...]  # earliest first


@dataclass(frozen=True)
class ExplainerResult:
    explainer: ConstantExplainer | RulesExplainer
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
        return in_sample_days(self.explainer, self.scored_days)

    @property
    def rules_in_view_days(self) -> tuple[date, ...]:
        return rules_in_view_days(self.explainer, self.scored_days)

    @property
    def version_tuning_in_view(self) -> bool:
        return version_tuning_in_view(self.explainer)

    @property
    def chosen_tuning_days(self) -> tuple[date, ...]:
        return chosen_tuning_days(self.explainer, self.scored_days)


Scored = ConstantExplainer | RulesExplainer


def in_sample_days(explainer: Scored, days: Sequence[date]) -> tuple[date, ...]:
    """The days of `days` that `explainer` was fitted on."""
    return tuple(day for day in days if day in explainer.fitted_on)


def rules_in_view_days(explainer: Scored, days: Sequence[date]) -> tuple[date, ...]:
    """The tuning days of `days` when the explainer reads the detector's rules: those rules
    were designed with these days in view (`.claude/decisions/architecture.md`, 2026-12-18), so
    the score on them flatters the variant."""
    if not isinstance(explainer, RulesExplainer) or explainer.source is not Source.RULES:
        return ()
    return tuple(day for day in days if day_role(day) is DayRole.TUNING)


def version_tuning_in_view(explainer: Scored) -> bool:
    """The explainer is a rules version chosen with the tuning days in view."""
    return isinstance(explainer, RulesExplainer) and explainer.version.tuning_in_view


def chosen_tuning_days(explainer: Scored, days: Sequence[date]) -> tuple[date, ...]:
    """The tuning days of `days` scored by a version chosen with them in view: its number on
    them is a chosen one (`.claude/decisions/architecture.md`, 2026-12-18, rules-v2)."""
    if not version_tuning_in_view(explainer):
        return ()
    return tuple(day for day in days if day_role(day) is DayRole.TUNING)


def estimates_onset(explainer: Scored) -> bool:
    """The explainer states its estimate of the onset as its candidates' time."""
    return isinstance(explainer, RulesExplainer) and explainer.estimates_onset


def time_line(explainer: Scored, trigger_line: str) -> str:
    """The table's line on the candidates' time: `trigger_line`, the stage's, when it is the
    trigger time, else the onset note."""
    if estimates_onset(explainer):
        return f"TIME FROM THE ONSET ESTIMATE: {ONSET_NOTE}"
    return trigger_line


def time_tags(explainer: Scored) -> dict[str, str]:
    """The tags on the candidates' time of a version that estimates the onset; none for the
    others, whose tags are unchanged."""
    return {"candidate_time": "onset estimate"} if estimates_onset(explainer) else {}


def caveat_tags(explainer: Scored, days: Sequence[date]) -> dict[str, str]:
    """What the explainer's number on `days` is not, as MLflow tags: in-sample, flattered by
    the detector's rules, chosen on the tuning days (the last two only for a version chosen
    there: the tags of the others are unchanged)."""
    chosen = (
        {
            "version_chosen_with_tuning_in_view": "true",
            "tuning_number_chosen": str(bool(chosen_tuning_days(explainer, days))).lower(),
        }
        if version_tuning_in_view(explainer)
        else {}
    )
    return {
        **chosen,
        "in_sample": str(bool(in_sample_days(explainer, days))).lower(),
        "detector_rules_in_view": str(bool(rules_in_view_days(explainer, days))).lower(),
    }


def caveat_lines(explainer: Scored, days: Sequence[date]) -> list[str]:
    """The same, as lines of a result table; none when the number is none of them."""
    lines = []
    if found := in_sample_days(explainer, days):
        lines.append(
            f"IN-SAMPLE: scored on days the explainer was fitted on ({_days_text(found)}): not "
            "a measure of what it does on other days"
        )
    if found := rules_in_view_days(explainer, days):
        lines.append(
            "RULES IN VIEW: the detector's rules were designed with these days in view "
            f"({_days_text(found)}): a rules-source score on them flatters the variant, not a "
            "clean measure"
        )
    if found := chosen_tuning_days(explainer, days):
        lines.append(
            f"CHOSEN ON THE TUNING DAYS: {explainer.name} was chosen with these days in view "
            f"({_days_text(found)}): its number on them is a chosen one, not a clean measure"
        )
    return lines


def _days_text(days: Sequence[date]) -> str:
    return ", ".join(str(day) for day in days)


def wait_choices() -> list[int]:
    """The waits the command offers, in seconds."""
    return [int(wait.total_seconds()) for wait in WAITS]


def build_parser(
    prog: str = "scoring.explainer_result", description: str | None = __doc__
) -> argparse.ArgumentParser:
    """The arguments of an explainer's result, shared by the end-to-end stage
    (`scoring.end_to_end_result`) under its own name and description."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description=description,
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
    parser.add_argument(
        "--explainer",
        choices=EXPLAINERS,
        default=NAME,
        help="The explainer scored; default the constant, the number to beat",  # pragma: no mutate
    )
    parser.add_argument(
        "--source",
        choices=[source.value for source in Source],
        help="rules explainers only: what ranks the components; default rules",  # pragma: no mutate
    )
    parser.add_argument(
        "--design",
        choices=[design.value for design in Design],
        help="rules explainers only: the order of the candidates; default D1",  # pragma: no mutate
    )
    parser.add_argument(
        "--calibration",
        type=check_version_id,
        help="rules explainers only, required: the version of its calibration",  # pragma: no mutate
    )
    return parser


def _variant(parser: argparse.ArgumentParser, args: argparse.Namespace) -> dict[str, Any]:
    """The explainer's fields of the request; a variant option of another explainer, or the
    rules explainer without its calibration, is refused (exit 2)."""
    variant = {"source": args.source, "design": args.design, "calibration": args.calibration}
    if args.explainer not in VERSIONS:
        given = [f"--{key}" for key, value in variant.items() if value is not None]
        if given:
            parser.error(f"{', '.join(given)}: options of {_RULES_NAMES} only")
        return {"explainer": args.explainer}
    if args.calibration is None:
        parser.error(f"--explainer {args.explainer} needs --calibration VERSION")
    return {
        "explainer": args.explainer,
        "source": Source(args.source or Source.RULES.value),
        "design": Design(args.design or Design.D1.value),
        "calibration": args.calibration,
    }


def parse_request(
    argv: list[str] | None = None, parser: argparse.ArgumentParser | None = None
) -> ExplainerRequest:
    """The request of `argv`, parsed by `parser` (`build_parser()` when None)."""
    parser = parser or build_parser()
    args = parser.parse_args(argv)
    try:
        scenarios = select_scenarios(args.scenarios, read_catalogue(catalogue_path()))
        require_disjoint_windows([(scenario.name, scenario.window) for scenario in scenarios])
    except ValueError as error:  # CatalogueError, OverlappingWindowsError
        parser.error(str(error))
    return ExplainerRequest(
        tuple(scenarios),
        timedelta(seconds=args.wait),
        args.eval_days_granted_by_owner,
        **_variant(parser, args),
    )


def detector_experiment() -> Experiment:
    """The frozen detector whose rule decisions the rules explainer reads, from its file."""
    return load_experiment(repository_root() / "experiments" / f"{DETECTOR_EXPERIMENT}.toml")


def load_rules_explainer(db: Any, s3: S3Client, request: ExplainerRequest) -> RulesExplainer:
    """The rules explainer of `request`, of the version it names: its detector experiment's
    rules and quiet period (the experiment file of `DETECTOR_EXPERIMENT`), the normal state of
    levels it names and the calibration of the request, both read from `db` and fitted on
    train days only (`TrainDaysOnlyError`)."""
    experiment = detector_experiment()
    section = experiment.config["detector"]
    rules = DetectorRules.of_section(section)
    levels_days, level_rows = read_version(db, rules.normal_state, LEVEL_KIND)
    calibration_days, calibration_rows = read_version(
        db, request.calibration or "", CALIBRATION_KIND
    )
    detector = DetectorEvidence(
        experiment.name,
        experiment.experiment_id,
        rules,
        rule_levels(level_rows),
        tuple(require_train_days(levels_days)),
        timedelta(minutes=section["quiet_minutes"]),
    )
    calibration = calibration_of(
        request.calibration or "", require_train_days(calibration_days), calibration_rows
    )
    return RulesExplainer(
        s3, calibration, detector, request.source, request.design, VERSIONS[request.explainer]
    )


def explainer_or_constant(s3: S3Client, explainer: RulesExplainer | None) -> Scored:
    """`explainer`, or when None the constant fitted on the labels of the train days and
    nothing else, the number to beat (`rca-evaluation` rule 11)."""
    if explainer is not None:
        return explainer
    train = read_dataset_incidents(s3, list(TRAIN_DAYS))
    return fit_constant_explainer(train, TRAIN_DAYS)


def compute_result(
    s3: S3Client, request: ExplainerRequest, explainer: RulesExplainer | None = None
) -> ExplainerResult:
    """Read only: each scenario's incidents explained from a trigger at their t0 and scored,
    by `explainer`, or by the constant fitted on the train days' labels when None. An eval
    scenario without the grant is refused before anything is read."""
    require_eval_days_granted(request.scenarios, request.eval_days_granted)
    scored = explainer_or_constant(s3, explainer)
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
    explained = explain_supplied(scored, triggered, request.wait)
    scenarios = tuple(
        ScenarioExplained(
            scenario, tuple(e for e in explained if scenario_of[e[0].trigger_id] == scenario.name)
        )
        for scenario in request.scenarios
    )
    # Pooled in time order: the interval does not depend on the order the scenarios are listed.
    score = pool_results([result for _, result in explained])
    return ExplainerResult(scored, request.wait, scenarios, score, tuple(sorted(missing_days)))


def log_result(result: ExplainerResult) -> str:
    """One MLflow run for the result; returns its id."""
    mlflow.set_experiment(RESULT_MLFLOW_EXPERIMENT)
    roles = ", ".join(roles_in_order(result.listed))
    run_name = f"{result.explainer.title} on {roles}, wait {result.wait.total_seconds():.0f} s"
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
        **caveat_tags(result.explainer, result.scored_days),
        "day_roles": ",".join(roles_in_order(result.listed)),
        "eval_days_scored": str(DayRole.EVAL in roles_in_order(result.listed)).lower(),
        "stage": STAGE,
        "explainer_name": result.explainer.name,
        "time_given_by_trigger": "true",
        "time_element_note": ONSET_NOTE if estimates_onset(result.explainer) else TIME_ELEMENT_NOTE,
        **time_tags(result.explainer),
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
    incidents = int(result.score.metrics["root_cause.incidents"])
    lines = [
        f"{roles_line(result.listed)}. Stage: {STAGE}, wait {result.wait.total_seconds():.0f} s",
        result.explainer.describe(),
        time_line(result.explainer, f"TIME GIVEN BY THE TRIGGER: {TIME_ELEMENT_NOTE}"),
        *caveat_lines(result.explainer, result.scored_days),
        f"{len(result.listed)} scenario(s): {', '.join(s.name for s in result.listed)}; "
        f"{incidents} incident(s)",
        "",
        *element_lines(result.score),
        *breakdown_lines(result.score.results),
    ]
    return "\n".join(lines)


def element_lines(score: RootCauseScore) -> list[str]:
    """Each element at top-1 and top-3, as counts, shares and intervals, component and reason
    together last, then the candidates given: the block of a root-cause score in a result
    table."""
    return [
        f"{'element':<12}" + "".join(f"{f'top-{k}':<30}" for k in TOP_K),
        *(_element_line(score, element) for element in Element),
        "",
        _candidates_line(score),
    ]


def breakdown_lines(results: Sequence[IncidentResult]) -> list[str]:
    """Per reason and per component of the labels, the counts of `breakdown`, each table after
    an empty line."""
    lines: list[str] = []
    tables = breakdown(results)
    for key in ("reason", "component"):
        lines += ["", f"{key:<30} {'incidents':>9}" + "".join(f"{h:>9}" for h in _HEADS)]
        lines += [
            f"{value:<30} {counts['incidents']:>9}"
            + "".join(f"{counts[column]:>9}" for column in _COLUMNS)
            for value, counts in tables[key].items()
        ]
    return lines


_COLUMNS = [metric_name(e, k).removeprefix("root_cause.") for e in Element for k in TOP_K]
_HEADS = [f"{_ELEMENT_HEADS.get(e, e.value[:6])}@{k}" for e in Element for k in TOP_K]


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
    s3 = S3Client.from_config(config)
    explainer = None
    if request.explainer in VERSIONS:
        # autocommit: set, checked by require_shelkyr_endpoints; read only, it loads.
        with psycopg.connect(config.database_url or "", autocommit=True) as db:
            db.read_only = True
            explainer = load_rules_explainer(db, s3, request)
    result = compute_result(s3, request, explainer)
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
