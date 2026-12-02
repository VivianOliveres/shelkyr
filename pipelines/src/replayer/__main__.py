"""Replay one window of `bronze/Bank/` to the replay topic: reset, start, publish, close, wait
for the services under test, and score the run against the labelled incidents.

    just replay experiments/skeleton.toml --scenario 2021-03-12-01 [--speed 60]
    just replay experiments/NAME.toml \\
        --start 2021-03-04T10:00:00+08:00 --end 2021-03-04T11:00:00+08:00

A scenario (`scenarios/bank.toml`, written by `just scenarios`) is a window that cuts no
incident's detection window, named after its day: `<day>-day` for a whole day, `<day>-NN`
for a group of close incidents. Its name, kind, day and expected incident count go to the
MLflow run, and the score must find that count.

An experiment with a `[detector]` section puts service-anomaly-detector under test (`just
detector`), and its run is scored: it replays a scenario, and `--start`/`--end` are
refused. The service must answer before anything is touched, and report the run done
within `--wait-timeout` seconds after the close. The run is then scored: its detections are
matched to the incidents and the detection metrics logged to its MLflow run; it ends `done`.
It is refused before anything is touched when the scenario cuts a detection window or the
labels do not give its expected count.

An experiment without a service under test waits for no service, is not scored and ends
`published`. Its window is a scenario, or one given by hand: `[start, end)` on available
time, both bounds ISO 8601 instants WITH an offset (a naive one is refused, since the
dataset's days are UTC+8 and its data UTC).

A scenario of an eval day (`scoring.day_roles`) is refused before anything is read or
touched unless `--eval-days-granted-by-owner` is given: scoring the eval days is the owner's
decision, each time. The run's MLflow tags then say so (`eval_days_scored`), and its params
name the scenario's role.

`--speed` paces the replay against available time (60: one hour of data per minute); by
default it goes as fast as the broker accepts. The speed never changes what is published.

Every endpoint must be Shelkyr's own (loopback, Shelkyr's port range): checked before any
client is opened.

Exit codes: 0, the run is `done` or `published`; 2, the arguments are refused (usage);
1, the replay stopped on an error it raises on purpose (a refusal before anything is
touched, or a failed run): its message is logged, without a traceback; 143, SIGTERM. Any
other exception is a bug: Python prints its traceback and exits 1.
"""

import argparse
import dataclasses
import math
import signal
from collections.abc import Generator
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import mlflow
import psycopg
from confluent_kafka.admin import AdminClient
from confluent_kafka.schema_registry import SchemaRegistryClient

from config import Config, get_config
from replayer.broker import DeliveryError, ReplayProducer, TopicResetError
from replayer.experiment import load_experiment
from replayer.isolation import ForeignEndpointError, require_shelkyr_endpoints
from replayer.replay import ReplayRequest, ReplayResult, ReplayTerminated, Stack, run_replay
from replayer.run_registry import ExperimentConflictError
from replayer.wait import (
    DETECTOR,
    WAIT_TIMEOUT_S,
    Service,
    ServiceNotReadyError,
    ServiceRunError,
    ServiceWaitTimeout,
)
from replayer.window import ReplayWindow, parse_instant
from scoring.catalogue import catalogue_path, find_scenario
from scoring.day_roles import EVAL_DAYS_FLAG, EvalDaysNotGrantedError, require_eval_days_granted
from scoring.detection import CutWindowError, DetectionOutsideReplayError
from scoring.exclusions import ExclusionFileError
from scoring.replay_run import (
    DetectionCountError,
    ExpectedIncidentsError,
    check_replay_window,
    score_replay_run,
)
from scoring.scenarios import Scenario
from storage.frames import ControlTotalError
from storage.locks import LockHeldError
from storage.s3_client import MissingPartitionError, S3Client
from utils.logging import get_logger

logger = get_logger(__name__)
# The shell's convention for a process ended by SIGTERM: the run is `failed` in Postgres.
EXIT_TERMINATED = 128 + signal.SIGTERM
# A replay stopped by one of EXPECTED_ERRORS: the shell's generic failure.
EXIT_FAILED = 1
# The errors a replay raises on purpose, each with a message saying what is wrong and what to
# do: `main` logs the message and exits EXIT_FAILED, without a traceback. Any other exception
# is a bug and keeps its traceback. A unit test classifies every exception class of the
# replayer, the scoring and the storage: a new one is listed here or knowingly left out.
EXPECTED_ERRORS: tuple[type[Exception], ...] = (
    ForeignEndpointError,  # an endpoint, or an advertised broker, is not Shelkyr's
    EvalDaysNotGrantedError,  # a scenario of an eval day, without the owner's grant
    MissingPartitionError,  # a bronze day of the window, or a labels day, is absent
    CutWindowError,  # the window cuts a detection window
    ExpectedIncidentsError,  # the labels do not give the scenario's count
    ServiceNotReadyError,  # a service under test is down, or built on another schema
    ExperimentConflictError,  # the experiment id is stored with another configuration
    LockHeldError,  # another replay holds the topic
    TopicResetError,  # the topic cannot be emptied as it stands
    DeliveryError,  # a message may not be on the topic
    ControlTotalError,  # the published count differs from bronze
    ServiceWaitTimeout,  # a service did not report the run done in time
    ServiceRunError,  # a service reported the run done with a problem
    DetectionOutsideReplayError,  # a service stored a detection the replay clock never reached
    DetectionCountError,  # the rows read are not the ones the services reported committed
    ExclusionFileError,  # the exclusion file is invalid: checked before the reset
)


def _positive(text: str) -> float | None:
    """The number `text` names if it is positive and finite, else None."""
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) and value > 0 else None


def _speed(text: str) -> float:
    speed = _positive(text)
    if speed is None:
        raise argparse.ArgumentTypeError(
            f"Replay speed '{text}': expected a positive factor, e.g. 60 for an hour a minute"
        )
    return speed


def _wait_timeout(text: str) -> float:
    seconds = _positive(text)
    if seconds is None:
        raise argparse.ArgumentTypeError(
            f"Wait timeout '{text}': expected a positive number of seconds"
        )
    return seconds


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="replayer", description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "experiment",
        type=Path,
        help="The experiment file (experiments/*.toml)",  # pragma: no mutate - help wording
    )
    parser.add_argument(
        "--scenario",
        metavar="NAME",  # pragma: no mutate - help wording
        help="Catalogue scenario; required with a service under test",  # pragma: no mutate - help
    )
    parser.add_argument(
        "--start",
        type=parse_instant,
        help="Window start, included (no service under test)",  # pragma: no mutate - help wording
    )
    parser.add_argument(
        "--end",
        type=parse_instant,
        help="Window end, excluded (no service under test)",  # pragma: no mutate - help wording
    )
    parser.add_argument(
        "--speed",
        type=_speed,
        help="Pace factor on available time (default: max)",  # pragma: no mutate - help wording
    )
    parser.add_argument(
        "--wait-timeout",
        type=_wait_timeout,
        default=WAIT_TIMEOUT_S,
        metavar="SECONDS",
        help="Per service, in seconds (default: %(default)s)",  # pragma: no mutate - help wording
    )
    parser.add_argument(
        EVAL_DAYS_FLAG,
        action="store_true",
        help="The owner granted scoring the eval days, this time",  # pragma: no mutate - help
    )
    return parser


def parse_request(argv: list[str] | None = None) -> ReplayRequest:
    """The request `argv` gives. Exits 2 on a usage error; raises `EvalDaysNotGrantedError`
    for a scenario of an eval day without `EVAL_DAYS_FLAG`, before anything is read."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        window, scenario = _window(args)
        experiment = load_experiment(args.experiment)
        # Refuses a scored run without a scenario: the request is the one place that does.
        request = ReplayRequest(experiment, window, args.speed, args.wait_timeout, scenario)
        replayed = [] if scenario is None else [scenario]
        granted = require_eval_days_granted(replayed, args.eval_days_granted_by_owner)
    except ValueError as error:  # ExperimentFileError, CatalogueError, ScoredRunWithout...
        parser.error(str(error))
    # Tagged on the run when it is scored: a publish-only run on an eval day scores nothing.
    return dataclasses.replace(request, eval_days_scored=bool(granted and request.scored))


def _window(args: argparse.Namespace) -> tuple[ReplayWindow, Scenario | None]:
    """The scenario's window, or the one given by hand. Raises ValueError for both or none."""
    if args.scenario is not None:
        if args.start is not None or args.end is not None:
            raise ValueError(f"--scenario {args.scenario} gives the window: drop --start and --end")
        scenario = find_scenario(args.scenario, catalogue_path())
        return scenario.window, scenario
    if args.start is None or args.end is None:
        raise ValueError("No window: expected --scenario NAME, or both --start and --end")
    return ReplayWindow(args.start, args.end), None


@contextmanager
def open_stack(config: Config) -> Generator[Stack]:
    """The clients of a replay, on endpoints checked to be Shelkyr's own, and its scoring
    bound to them: the composition root, the one replayer module that reaches the labels."""
    require_shelkyr_endpoints(config)
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    admin = AdminClient({"bootstrap.servers": config.kafka_bootstrap_servers})
    registry = SchemaRegistryClient({"url": config.schema_registry_url})
    # Checked by require_shelkyr_endpoints: the URL is set.
    with psycopg.connect(config.database_url or "", autocommit=True) as db:
        s3 = S3Client.from_config(config)
        yield Stack(
            s3=s3,
            admin=admin,
            registry=registry,
            producer=ReplayProducer(config.kafka_bootstrap_servers),
            db=db,
            detector=Service(DETECTOR, config.anomaly_detector_url),
            check=partial(check_replay_window, s3),
            score=partial(score_replay_run, db, s3),
        )


def replay(request: ReplayRequest, config: Config) -> ReplayResult:
    with open_stack(config) as stack:
        return run_replay(request, stack)


def main(argv: list[str] | None = None) -> int:
    try:
        result = replay(parse_request(argv), get_config())
    except ReplayTerminated as stop:
        logger.error(
            "%s. The replay run is marked failed",
            stop,
        )
        return EXIT_TERMINATED
    except EXPECTED_ERRORS as error:
        logger.error(
            "Replay stopped by %s: %s",
            type(error).__name__,
            error,
        )
        return EXIT_FAILED
    logger.info(
        "Replay run id: %s, status %s",
        result.replay_run_id,
        result.status.value,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
