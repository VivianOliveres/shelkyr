"""Aggregate an experiment's replay runs over a list of scenarios into one result
(`scoring.experiment_result`; `.claude/decisions/evaluation.md`, 2026-12-01).

    just aggregate experiments/fixed-rate-15min.toml 2021-03-04-02 2021-03-04-04
    just aggregate experiments/NAME.toml train
    just aggregate experiments/NAME.toml days --eval-days-granted-by-owner

A scenario is a name of the catalogue (`scenarios/bank.toml`), `days` for every day
scenario, or `train` or `tuning` for the day scenarios of that role. The run that counts for
a scenario is the latest `done` run of the experiment on it; a scenario without one refuses
the result, naming it. Each run is scored again from its `detection` rows and the runs are
pooled: each metric is computed once over every incident of the list, never averaged over
runs. The result is one MLflow run (experiment
`experiment-result`) and the same table, printed.

A list holding a scenario of an eval day (`scoring.day_roles`; `days` holds them) is refused
before anything is read unless `--eval-days-granted-by-owner` is given: scoring the eval days
is the owner's decision, each time. The result names the day roles it pools on the first
line of its table and in its tags. An experiment kept out of report tables (one exploiting a
known leak on purpose) is refused unless `--allow-excluded` is given; runs made by different
builds of a service under test are refused unless `--allow-mixed-builds` is given. Either
result then says so.

Exit codes: 0, the result is logged; 2, the arguments are refused (usage: an experiment file
or a scenario list that cannot be read, scenarios that overlap); 1, a refusal this command
raises on purpose (`EXPECTED_ERRORS`): its message is logged, without a traceback. Any
other exception is a bug: Python prints its traceback and exits 1.
"""

import argparse
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mlflow
import psycopg

from config import Config, get_config
from replayer.experiment import load_experiment
from replayer.isolation import ForeignEndpointError, require_shelkyr_endpoints
from replayer.run_registry import ExperimentConflictError
from scoring.catalogue import (
    DAY_SCENARIOS,
    ROLE_SCENARIOS,
    catalogue_path,
    read_catalogue,
    select_scenarios,
)
from scoring.day_roles import EVAL_DAYS_FLAG, EvalDaysNotGrantedError, require_eval_days_granted
from scoring.detection import (
    CutWindowError,
    DetectionOutsideReplayError,
    require_disjoint_windows,
)
from scoring.exclusions import ExclusionFileError
from scoring.experiment_result import (
    ExcludedExperimentError,
    MissingRunsError,
    MixedBuildsError,
    ResultRequest,
    compute_result,
    excluded_reason,
    log_result,
    render_table,
)
from scoring.replay_run import ExpectedIncidentsError
from storage.s3_client import MissingPartitionError, S3Client
from utils.logging import get_logger

logger = get_logger(__name__)
EXIT_FAILED = 1
# The refusals this command raises on purpose, each with a message saying what is wrong and
# what to do: `main` logs it and exits EXIT_FAILED, without a traceback.
EXPECTED_ERRORS: tuple[type[Exception], ...] = (
    ForeignEndpointError,  # an endpoint is not Shelkyr's
    ExcludedExperimentError,  # kept out of report tables, and not asked for
    EvalDaysNotGrantedError,  # a scenario of an eval day, without the owner's grant
    ExperimentConflictError,  # the experiment id is stored with another configuration
    MissingRunsError,  # a scenario of the list has no done run
    MixedBuildsError,  # the runs were made by different builds, and not asked for
    MissingPartitionError,  # a labels day is absent
    CutWindowError,  # the labels changed since: a scenario now cuts a detection window
    ExpectedIncidentsError,  # the labels changed since: another count than the scenario's
    DetectionOutsideReplayError,  # a stored detection the replay clock never reached
    ExclusionFileError,  # the exclusion file is invalid
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scoring.aggregate", description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "experiment",
        type=Path,
        help="The experiment file (experiments/*.toml)",  # pragma: no mutate - help wording
    )
    parser.add_argument(
        "scenarios",
        nargs="+",
        metavar="SCENARIO",  # pragma: no mutate - help wording
        help=f"A scenario name, '{DAY_SCENARIOS}' for every day scenario, or "  # pragma: no mutate
        f"{' or '.join(ROLE_SCENARIOS)} for the day scenarios of that role",  # pragma: no mutate
    )
    parser.add_argument(
        EVAL_DAYS_FLAG,
        action="store_true",
        help="The owner granted scoring the eval days, this time",  # pragma: no mutate - help
    )
    parser.add_argument(
        "--allow-excluded",
        action="store_true",
        help="Aggregate an experiment kept out of report tables",  # pragma: no mutate - help
    )
    parser.add_argument(
        "--allow-mixed-builds",
        action="store_true",
        help="Pool runs made by different builds of a service",  # pragma: no mutate - help
    )
    return parser


def parse_request(argv: list[str] | None = None) -> ResultRequest:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        experiment = load_experiment(args.experiment)
        scenarios = select_scenarios(args.scenarios, read_catalogue(catalogue_path()))
        require_disjoint_windows([(scenario.name, scenario.window) for scenario in scenarios])
    except ValueError as error:  # ExperimentFileError, CatalogueError, OverlappingWindowsError
        parser.error(str(error))
    return ResultRequest(
        experiment,
        tuple(scenarios),
        args.allow_excluded,
        args.allow_mixed_builds,
        args.eval_days_granted_by_owner,
    )


@contextmanager
def open_clients(config: Config) -> Generator[tuple[Any, S3Client]]:
    """The database and the object store, on endpoints checked to be Shelkyr's own; MLflow's
    tracking URI set. Read only, but for the MLflow run."""
    require_shelkyr_endpoints(config)
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    # Checked by require_shelkyr_endpoints: the URL is set.
    with psycopg.connect(config.database_url or "", autocommit=True) as db:
        yield db, S3Client.from_config(config)


def aggregate(request: ResultRequest, config: Config) -> str:
    """Compute, log and print the result; returns its MLflow run id."""
    # Refused before any client opens; `compute_result` checks again, for its own callers.
    excluded_reason(request.experiment, request.allow_excluded)
    require_eval_days_granted(request.scenarios, request.eval_days_granted)
    with open_clients(config) as (db, s3):
        result = compute_result(db, s3, request)
    run_id = log_result(result)
    logger.info("Result logged to MLflow run %s:\n%s", run_id, render_table(result))
    return run_id


def main(argv: list[str] | None = None) -> int:
    request = parse_request(argv)
    try:
        aggregate(request, get_config())
    except EXPECTED_ERRORS as error:
        logger.error("Aggregation refused by %s: %s", type(error).__name__, error)
        return EXIT_FAILED
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
