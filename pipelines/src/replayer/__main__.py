"""Replay one window of `bronze/Bank/` to the replay topic: reset, start, publish, close, wait
for the services under test, and score the run against the labelled incidents.

    just replay experiments/skeleton.toml \\
        --start 2021-03-04T10:00:00+08:00 --end 2021-03-04T11:00:00+08:00 [--speed 60]

The window is `[start, end)` on available time. Both bounds are ISO 8601 instants WITH an
offset: a naive one is refused, since the dataset's days are UTC+8 and its data UTC.
`--speed` paces the replay against available time (60: one hour of data per minute); by
default it goes as fast as the broker accepts. The speed never changes what is published.

An experiment with a `[detector]` section waits for service-anomaly-detector (`just
detector`): it must answer before anything is touched, and report the run done within
`--wait-timeout` seconds after the close. The run is then scored: its detections are
matched to the incidents and the detection metrics logged to its MLflow run; it ends `done`.
Without one, the replay waits for no service, is not scored and ends `published`.

Every endpoint must be Shelkyr's own (loopback, Shelkyr's port range): checked before any
client is opened.
"""

import argparse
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
from replayer.broker import ReplayProducer
from replayer.experiment import load_experiment
from replayer.isolation import require_shelkyr_endpoints
from replayer.replay import ReplayRequest, ReplayResult, ReplayTerminated, Stack, run_replay
from replayer.wait import DETECTOR, WAIT_TIMEOUT_S, Service
from replayer.window import ReplayWindow, parse_instant
from scoring.replay_run import score_replay_run
from storage.s3_client import S3Client
from utils.logging import get_logger

logger = get_logger(__name__)
# The shell's convention for a process ended by SIGTERM: the run is `failed` in Postgres.
EXIT_TERMINATED = 128 + signal.SIGTERM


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
        "--start",
        type=parse_instant,
        required=True,
        help="Window start, included",  # pragma: no mutate - help wording
    )
    parser.add_argument(
        "--end",
        type=parse_instant,
        required=True,
        help="Window end, excluded",  # pragma: no mutate - help wording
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
    return parser


def parse_request(argv: list[str] | None = None) -> ReplayRequest:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        window = ReplayWindow(args.start, args.end)
        experiment = load_experiment(args.experiment)
    except ValueError as error:  # ExperimentFileError included
        parser.error(str(error))
    return ReplayRequest(experiment, window, args.speed, args.wait_timeout)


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
    logger.info(
        "Replay run id: %s, status %s",
        result.replay_run_id,
        result.status.value,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
