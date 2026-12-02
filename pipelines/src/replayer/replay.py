"""One replay run, end to end: reset, start, publish, close, wait, score (the `replay`
skill, steps 1-6).

A run with a service under test is scored, and replays a scenario: a request for one
without a scenario is refused as it is built (`ReplayRequest`), and a publish-only run
replays a scenario or a window given by hand (`.claude/decisions/evaluation.md`,
2026-11-30). What can fail without a side effect runs first: the partitions of the window
are listed (a missing one raises) and counted, the brokers the cluster advertises are
checked, a scored run's scenario must cut no incident's detection window and hold its
expected incident count (`Stack.check`), each service under test must answer `/ready`
(`wait`), and the experiment id is checked against the `experiment` table. Then, holding the
topic's lock (a second replay would empty the topic under this one), the topic is reset,
the schema registered, the experiment row written, the MLflow run opened (its id is the
replay run id) and the `replay_run` row written as `started`. Every message carries both
ids. The rows are flushed before the end marker is sent, then the marker is flushed and the
row becomes `published`. Still under the
lock, each service under test is waited for until it reports this run done; its build
version is recorded, the row becomes `scoring` (no service writes the run any more), the run
is scored into its MLflow run (`Stack.score`) and the row becomes `done`. A replay with no
service under test ends `published`, unscored, and is never `scoring`. Any error on
the way, Ctrl-C and SIGTERM included, makes it `failed` and ends the MLflow run FAILED. A
SIGTERM takes effect inside the reset, the publication, the wait and the score only: one
arriving while the row is written waits, and a second one is ignored.
Rows of earlier runs are kept.

The labels never enter this module or anything it imports: a unit test holds it on the
import graph of the package. The window check and the score are the steps that read them, so
they come in as functions of the stack, bound by the caller (`replayer.__main__.open_stack`).
A scenario arrives resolved (`ReplayRequest.scenario`): its window, and its name, kind, day,
role and expected count, which go to the MLflow run and to the score, never to the topic.
Whether it may be an eval day is decided before the request reaches this module.
"""

import signal
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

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
    set_service_versions,
    set_status,
    write_experiment,
)
from replayer.wait import (
    WAIT_TIMEOUT_S,
    Published,
    Service,
    ServiceDone,
    require_ready,
    sections_under_test,
    services_under_test,
    wait_until_done,
)
from replayer.window import ReplayWindow
from storage.frames import check_control_total
from storage.locks import step_lock
from storage.s3_client import S3Client
from utils.logging import get_logger

if TYPE_CHECKING:  # the publishing code never loads the score, nor its numeric stack
    from scoring.detection import DetectionScore
    from scoring.scenarios import Scenario

logger = get_logger(__name__)

# One MLflow experiment holds every replay run; the Shelkyr experiment is a tag of the run.
MLFLOW_EXPERIMENT = "replay"
DATASET_VERSION = "bronze/Bank"
LOCK_STEP = "replay"


class ReplayTerminated(BaseException):
    """SIGTERM arrived during a replay."""


class ScoredRunWithoutScenarioError(ValueError):
    """A run with a service under test was requested on a window that is not a scenario."""


__all__ = [
    "ForeignEndpointError",
    "ReplayRequest",
    "ReplayResult",
    "ScoredRunWithoutScenarioError",
    "Stack",
    "run_replay",
]


@dataclass(frozen=True)
class ReplayRequest:
    experiment: Experiment
    window: ReplayWindow
    speed: float | None  # None: as fast as the broker accepts
    wait_timeout_s: float = WAIT_TIMEOUT_S  # per service under test, after the close
    scenario: "Scenario | None" = None  # the scenario replayed; None: a window given by hand
    # A scored run on an eval day, granted by the owner: set by the entry point once the grant
    # is checked (`scoring.day_roles.require_eval_days_granted`), and tagged on the run.
    eval_days_scored: bool = False

    def __post_init__(self) -> None:
        if self.scenario is not None and self.scenario.window != self.window:
            raise ValueError(
                f"Scenario {self.scenario.name} is {self.scenario.window}, the request's window "
                f"{self.window}. Expected the scenario's own window"
            )
        sections = sections_under_test(self.experiment)
        if sections and self.scenario is None:
            raise ScoredRunWithoutScenarioError(
                f"Experiment {self.experiment.name} has a [{sections[0]}] section: its run is "
                "scored, and a scored run replays a scenario. Pass --scenario NAME instead of "
                "--start and --end"  # pragma: no mutate - error wording
            )

    @property
    def scored(self) -> "Scenario | None":
        """The scenario the run is checked and scored on; None when no service is under test,
        so nothing is scored."""
        return self.scenario if sections_under_test(self.experiment) else None


@dataclass(frozen=True)
class ReplayResult:
    replay_run_id: str
    counts: dict[str, int]
    publish_seconds: float
    status: RunStatus
    service_versions: dict[str, str]  # {"<service>": "<build version>"}, empty without one
    score: "DetectionScore | None"  # None: no service under test, so nothing to score


@dataclass
class Stack:
    """The clients a replay uses, opened by the caller (`replayer.__main__.open_stack`)."""

    s3: S3Client
    admin: Any  # confluent_kafka.admin.AdminClient
    registry: Any  # confluent_kafka.schema_registry.SchemaRegistryClient
    producer: Any  # replayer.broker.ReplayProducer
    db: Any  # psycopg.Connection, in autocommit
    detector: Service  # waited for only when the experiment has a [detector] section
    # Before the reset of a scored run (its scenario's window and expected incidents): raises
    # when the window cuts a detection window or the count differs
    # (scoring.replay_run.check_replay_window).
    check: Callable[[ReplayWindow, int], None]
    # Step 6: scores a run (its id, its scenario's window and expected incidents, the
    # detections its services reported committed) and logs it to the active MLflow run;
    # raises when the rows read are not the ones reported (scoring.replay_run).
    score: Callable[[str, ReplayWindow, int, int], "DetectionScore"]


def run_replay(request: ReplayRequest, stack: Stack) -> ReplayResult:
    window = request.window
    plan = plan_window(stack.s3, window)
    expected = window_counts(stack.s3, plan, window)
    logger.info(
        "Replay of %s to %s: %s rows in bronze",
        window.start,
        window.end,
        expected,
    )
    require_shelkyr_brokers(advertised_brokers(stack.admin))
    waited = services_under_test(request.experiment, stack.detector)
    scored = request.scored
    if scored is not None:
        stack.check(window, scored.expected_incidents)
    for service in waited:
        require_ready(service)
    check_experiment(stack.db, request.experiment)
    # From the reset to the end of the wait the topic is this run's: a second replay would
    # empty it under a service still reading.
    with step_lock(LOCK_STEP, TOPIC), _sigterm_unwinds() as termination:
        with termination.interruptible():
            start_offset = reset_topic(stack.admin)
            schema_id = register_schema(stack.registry)
            write_experiment(stack.db, request.experiment)
        prepared = _Prepared(schema_id, start_offset, plan, expected, waited)
        result = _run(request, stack, prepared, termination)
    logger.info(
        "Replay run %s %s: %s published in %.1f s",
        result.replay_run_id,
        result.status.value,
        result.counts,
        result.publish_seconds,
    )
    return result


def _run(
    request: ReplayRequest, stack: Stack, prepared: "_Prepared", termination: "_Termination"
) -> ReplayResult:
    """The MLflow run and the `replay_run` row around the publication: `failed` on any error.

    The row is written outside any interruptible block: a SIGTERM during its insert, or
    during the failure handler, waits, so the row never stays `started`, `published` or
    `scoring`.
    """
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    with mlflow.start_run(run_name=_run_name(request), tags=_tags(request)) as run:
        replay_run_id = run.info.run_id
        insert_replay_run(stack.db, replay_run_id, request.experiment, request.window)
        try:
            with termination.interruptible():
                result = _steps(request, stack, prepared, replay_run_id)
        except BaseException:  # Ctrl-C and SIGTERM included
            set_status(stack.db, replay_run_id, RunStatus.FAILED)
            raise
    return result


def _steps(
    request: ReplayRequest, stack: Stack, prepared: "_Prepared", replay_run_id: str
) -> ReplayResult:
    """Publish, close, wait and score, for the run whose row exists."""
    _log_params(request, prepared)
    ids = (request.experiment.experiment_id, replay_run_id)
    started = time.monotonic()
    counts = _publish(request, stack, ids, prepared)
    seconds = time.monotonic() - started
    set_status(stack.db, replay_run_id, RunStatus.PUBLISHED)
    _log_metrics(counts, seconds)
    scored = request.scored
    if scored is None:  # no service under test wrote anything to score
        return ReplayResult(replay_run_id, counts, seconds, RunStatus.PUBLISHED, {}, None)
    published = Published(replay_run_id, counts, prepared.start_offset)
    finished = _wait(request, stack, prepared.waited, published)
    versions = {done.name: done.build_version for done in finished}
    # Step 6: what the services wrote for this run, exactly the rows they reported committed;
    # `done` only once it is scored. `scoring` before the first row is read: a service writes
    # a run only while it is `started` or `published`, so one restarted now cannot rewrite
    # the rows under the score. The update takes the row lock, so it waits for a write in
    # progress (`.claude/decisions/architecture.md`, 2026-12-01).
    set_status(stack.db, replay_run_id, RunStatus.SCORING)
    reported = sum(done.detections for done in finished)
    score = stack.score(replay_run_id, request.window, scored.expected_incidents, reported)
    set_status(stack.db, replay_run_id, RunStatus.DONE)
    return ReplayResult(replay_run_id, counts, seconds, RunStatus.DONE, versions, score)


def _wait(
    request: ReplayRequest, stack: Stack, waited: list[Service], published: Published
) -> list[ServiceDone]:
    """Step 5: every service under test reports the run done, as it reported it."""
    finished = [wait_until_done(s, published, request.wait_timeout_s) for s in waited]
    versions = {done.name: done.build_version for done in finished}
    set_service_versions(stack.db, published.replay_run_id, versions)
    _log_services(finished)
    return finished


@dataclass
class _Termination:
    """SIGTERM as a replay takes it: ReplayTerminated, raised inside `interruptible()` blocks
    only, and once. A SIGTERM outside them waits for the next one; a SIGTERM while the replay
    already stops is ignored, so the failure handler always ends."""

    pending: int | None = None  # the signal received and not yet raised, or raised
    raised: bool = False
    interruptible_now: bool = False

    def handle(self, signum: int, _frame: object) -> None:
        if self.raised:
            return
        self.pending = signum
        if self.interruptible_now:
            self._raise()

    def _raise(self) -> None:
        self.raised = True
        raise ReplayTerminated(f"Signal {self.pending} received: the replay stops")

    @contextmanager
    def interruptible(self) -> Generator[None]:
        """A stop raises inside the block, a pending one at its start."""
        self.interruptible_now = True
        try:
            if self.pending is not None and not self.raised:
                self._raise()
            yield
        finally:
            self.interruptible_now = False


@contextmanager
def _sigterm_unwinds() -> Generator[_Termination]:
    """SIGTERM raises ReplayTerminated, so a stop unwinds like Ctrl-C: the run ends `failed`.

    The previous handler comes back on exit. Only the main thread can install a handler.
    """
    termination = _Termination()
    previous = signal.signal(signal.SIGTERM, termination.handle)
    try:
        yield termination
    finally:
        signal.signal(signal.SIGTERM, previous)
        if termination.pending is not None and not termination.raised:
            logger.warning(
                "Signal %d arrived after the last step it could stop: the run keeps its status",
                termination.pending,
            )


@dataclass(frozen=True)
class _Prepared:
    """What a run publishes with, known before its MLflow run: its schema, the offset of its
    start message, its files, the bronze counts, the services it waits for."""

    schema_id: int
    start_offset: int
    plan: Plan
    expected: dict[str, int]
    waited: list[Service]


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


def _tags(request: ReplayRequest) -> dict[str, str]:
    return {
        "experiment_id": request.experiment.experiment_id,
        "experiment_name": request.experiment.name,
        "eval_days_scored": str(request.eval_days_scored).lower(),
    }


def _log_params(request: ReplayRequest, prepared: _Prepared) -> None:
    experiment = request.experiment
    mlflow.log_params(
        {
            "experiment_id": experiment.experiment_id,
            "experiment_name": experiment.name,
            "window_start": request.window.start.isoformat(),
            "window_end": request.window.end.isoformat(),
            "speed": "max" if request.speed is None else str(request.speed),
            "topic": TOPIC,
            "schema_id": prepared.schema_id,
            "topic_start_offset": prepared.start_offset,
            "slice_seconds": SLICE_WIDTH.total_seconds(),
        }
    )
    if request.scenario is not None:
        mlflow.log_params(_scenario_params(request.scenario))
    mlflow.log_text(experiment.config_json, "experiment.json")
    log_run_provenance(DATASET_VERSION)


def _scenario_params(scenario: "Scenario") -> dict[str, str | int]:
    return {
        "scenario": scenario.name,
        "scenario_kind": scenario.kind.value,
        "scenario_day": str(scenario.day),
        "scenario_role": scenario.role.value,
        "scenario_expected_incidents": scenario.expected_incidents,
        "scenario_lead_shortened": str(scenario.lead_shortened).lower(),
    }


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


def _log_services(finished: list[ServiceDone]) -> None:
    """A build that is not a commit's is recorded, not refused: development runs are dirty by
    nature, and a scored run on one stays findable (tag `<service>.build_committed`)."""
    for done in finished:
        mlflow.log_params({f"{done.name}.build_version": done.build_version})
        mlflow.set_tag(f"{done.name}.build_committed", str(done.build_committed).lower())
        if not done.build_committed:
            logger.warning(
                "%s %s is not a commit's build (uncommitted "
                "changes, or built without git): this run is "
                "not reproducible from a commit",
                done.name,
                done.build_version,
            )
        mlflow.log_metrics(
            {f"{done.name}.messages_{signal}": count for signal, count in done.counts.items()}
            | {f"{done.name}.detections": done.detections}
        )
