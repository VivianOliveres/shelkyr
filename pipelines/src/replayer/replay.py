"""One replay run, end to end: reset, start, publish, close (the `replay` skill, steps 1-4).

What can fail without a side effect runs first: the partitions of the window are listed (a
missing one raises) and counted, the brokers the cluster advertises are checked, and the
experiment id is checked against the `experiment` table. Then, holding the topic's lock
(a second replay would delete the topic under this one), the topic is reset, the schema
registered, the experiment row written, the MLflow run opened (its id is the replay run
id) and the `replay_run` row written as `started`. Every message carries both ids. The
rows are flushed before the end marker is sent, then the marker is flushed and the row
becomes `published`. Any error on the way, Ctrl-C and SIGTERM included, makes it `failed`
and ends the MLflow run FAILED. Rows of earlier runs are kept.

The labels never enter this module or anything it imports: a unit test holds it on the
import graph of the package.
"""

import signal
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import mlflow

from ml.reproducibility import log_run_provenance
from replayer.broker import advertised_brokers, register_schema, reset_topic
from replayer.contract import SIGNALS, TOPIC, RunIds, encode, end_message, start_message
from replayer.experiment import Experiment
from replayer.isolation import ForeignEndpointError, require_shelkyr_brokers
from replayer.publish import (
    SLICE_WIDTH,
    Pacer,
    Plan,
    iter_rows,
    plan_window,
    publish_rows,
    window_counts,
)
from replayer.run_registry import (
    RunStatus,
    check_experiment,
    insert_replay_run,
    set_status,
    write_experiment,
)
from replayer.window import ReplayWindow
from storage.frames import check_control_total
from storage.locks import step_lock
from storage.s3_client import S3Client
from utils.logging import get_logger

logger = get_logger(__name__)

# One MLflow experiment holds every replay run; the Shelkyr experiment is a tag of the run.
MLFLOW_EXPERIMENT = "replay"
DATASET_VERSION = "bronze/Bank"
LOCK_STEP = "replay"


class ReplayTerminated(BaseException):
    """SIGTERM arrived during a replay."""


__all__ = ["ForeignEndpointError", "ReplayRequest", "ReplayResult", "Stack", "run_replay"]


@dataclass(frozen=True)
class ReplayRequest:
    experiment: Experiment
    window: ReplayWindow
    speed: float | None  # None: as fast as the broker accepts


@dataclass(frozen=True)
class ReplayResult:
    replay_run_id: str
    counts: dict[str, int]
    publish_seconds: float


@dataclass
class Stack:
    """The clients a replay uses, opened by the caller (`replayer.__main__.open_stack`)."""

    s3: S3Client
    admin: Any  # confluent_kafka.admin.AdminClient
    registry: Any  # confluent_kafka.schema_registry.SchemaRegistryClient
    producer: Any  # replayer.broker.ReplayProducer
    db: Any  # psycopg.Connection, in autocommit


def run_replay(request: ReplayRequest, stack: Stack) -> ReplayResult:
    window = request.window
    plan = plan_window(stack.s3, window)
    expected = window_counts(stack.s3, plan, window)
    logger.info(
        "Replay of %s to %s: %s rows in bronze",  # pragma: no mutate - log wording
        window.start,
        window.end,
        expected,
    )
    require_shelkyr_brokers(advertised_brokers(stack.admin))
    check_experiment(stack.db, request.experiment)
    # From the reset to the close the topic is this run's: a second replay would delete it.
    with step_lock(LOCK_STEP, TOPIC), _sigterm_unwinds():
        reset_topic(stack.admin)
        schema_id = register_schema(stack.registry)
        write_experiment(stack.db, request.experiment)
        result = _run(request, stack, _Prepared(schema_id, plan, expected))
        # Delivery C adds here, under the lock, the wait for the services (replay skill,
        # step 5), then the score (step 6): both start from a run in status `published`.
    logger.info(
        "Replay run %s published: %s in %.1f s",  # pragma: no mutate - log wording
        result.replay_run_id,
        result.counts,
        result.publish_seconds,
    )
    return result


def _run(request: ReplayRequest, stack: Stack, prepared: "_Prepared") -> ReplayResult:
    """The MLflow run and the `replay_run` row around the publication: `failed` on any error."""
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    with mlflow.start_run(run_name=_run_name(request), tags=_tags(request.experiment)) as run:
        replay_run_id = run.info.run_id
        insert_replay_run(stack.db, replay_run_id, request.experiment, request.window)
        try:
            _log_params(request, prepared.schema_id)
            ids = (request.experiment.experiment_id, replay_run_id)
            started = time.monotonic()
            counts = _publish(request, stack, ids, prepared)
            seconds = time.monotonic() - started
            set_status(stack.db, replay_run_id, RunStatus.PUBLISHED)
            _log_metrics(counts, seconds)
        except BaseException:  # Ctrl-C and SIGTERM included
            set_status(stack.db, replay_run_id, RunStatus.FAILED)
            raise
    return ReplayResult(replay_run_id, counts, seconds)


@contextmanager
def _sigterm_unwinds() -> Generator[None]:
    """SIGTERM raises ReplayTerminated, so a stop unwinds like Ctrl-C: the run ends `failed`.

    The previous handler comes back on exit. Only the main thread can install a handler.
    """

    def terminate(signum: int, _frame: object) -> None:
        raise ReplayTerminated(f"Signal {signum} received: the replay stops")

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


@dataclass(frozen=True)
class _Prepared:
    """What a run publishes with, known before its MLflow run: its schema, its files, the
    bronze counts."""

    schema_id: int
    plan: Plan
    expected: dict[str, int]


def _publish(
    request: ReplayRequest, stack: Stack, ids: RunIds, publication: _Prepared
) -> dict[str, int]:
    """Start message, every row, control total, flush, end message, flush. Returns the counts."""
    window = request.window

    def emit(message: dict) -> None:
        stack.producer.send(encode(publication.schema_id, message))

    emit(start_message(ids, request.experiment, window))
    pacer = Pacer(request.speed, origin_ms=window.start_ms)
    counts = publish_rows(iter_rows(stack.s3, publication.plan, window), ids, emit, pacer)
    for name in SIGNALS:
        check_control_total(f"{name} messages", publication.expected[name], counts[name])
    # Every row is confirmed on the topic before the end marker exists: a consumer that reads
    # the marker has read the whole window.
    stack.producer.flush()
    emit(end_message(ids, window, counts))
    stack.producer.flush()
    return counts


def _run_name(request: ReplayRequest) -> str:
    return f"{request.experiment.name} {request.window.start:%Y-%m-%dT%H:%M:%SZ}"


def _tags(experiment: Experiment) -> dict[str, str]:
    return {"experiment_id": experiment.experiment_id, "experiment_name": experiment.name}


def _log_params(request: ReplayRequest, schema_id: int) -> None:
    experiment = request.experiment
    mlflow.log_params(
        {
            "experiment_id": experiment.experiment_id,
            "experiment_name": experiment.name,
            "window_start": request.window.start.isoformat(),
            "window_end": request.window.end.isoformat(),
            "speed": "max" if request.speed is None else str(request.speed),
            "topic": TOPIC,
            "schema_id": schema_id,
            "slice_seconds": SLICE_WIDTH.total_seconds(),
        }
    )
    mlflow.log_text(experiment.config_json, "experiment.json")
    log_run_provenance(DATASET_VERSION)


def _log_metrics(counts: dict[str, int], seconds: float) -> None:
    total = sum(counts.values())
    mlflow.log_metrics(
        {
            **{f"messages_{signal}": count for signal, count in counts.items()},
            "messages_total": total,
            "publish_seconds": seconds,
            "messages_per_second": total / seconds if seconds else 0.0,
        }
    )
