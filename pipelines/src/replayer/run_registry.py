"""The `experiment` and `replay_run` rows of a replay (`infra-local/migrations/000001_*`).

Statements take bound parameters only. The connection is in autocommit: a status is
visible to another session as soon as it is written. Rows of earlier runs are never
touched: a replay writes its own `replay_run` row, keyed by its MLflow run id.
"""

from enum import StrEnum
from typing import Any

from psycopg.types.json import Jsonb

from replayer.experiment import Experiment
from replayer.window import ReplayWindow

_INSERT_EXPERIMENT = """
    INSERT INTO experiment (experiment_id, name, config) VALUES (%s, %s, %s)
    ON CONFLICT (experiment_id) DO NOTHING
"""
_SELECT_EXPERIMENT = "SELECT name, config FROM experiment WHERE experiment_id = %s"
_INSERT_REPLAY_RUN = """
    INSERT INTO replay_run (replay_run_id, experiment_id, window_start, window_end, status)
    VALUES (%s, %s, %s, %s, %s)
"""
# `finished_at` marks the end of the whole replay run: `done` or a failure ends it;
# `published` and `scoring` do not, since the wait and the score steps come after them.
# The UPDATE takes the row lock: a service's write holding its share lock on the row is
# waited for, and a write that waited for it sees the new status.
_UPDATE_STATUS = """
    UPDATE replay_run SET status = %s, finished_at = CASE WHEN %s THEN now() END
    WHERE replay_run_id = %s
"""
_UPDATE_SERVICE_VERSIONS = "UPDATE replay_run SET service_versions = %s WHERE replay_run_id = %s"
_FINAL = frozenset({"done", "failed"})


class ExperimentConflictError(RuntimeError):
    """An experiment id is stored with another configuration than the one it was hashed from."""


class RunStatus(StrEnum):
    """The statuses of a replay run, in order: `started`, `published`, then for a scored run
    `scoring` and `done`; `failed` from any of them. A run that waits for no service stays
    `published`, unscored. `scoring`: every service under test reported the run done and its
    rows are being read; a service writes a run only while it is `started` or `published`
    (`.claude/decisions/architecture.md`, 2026-12-01). `done`: the run is scored."""

    STARTED = "started"
    PUBLISHED = "published"
    SCORING = "scoring"
    DONE = "done"
    FAILED = "failed"


def check_experiment(db: Any, experiment: Experiment) -> None:
    """Read only: raise when the id is stored with another configuration. Run before the reset."""
    stored = db.execute(_SELECT_EXPERIMENT, (experiment.experiment_id,)).fetchone()
    if stored is not None and stored != (experiment.name, experiment.config):
        raise ExperimentConflictError(
            f"Experiment {experiment.experiment_id} is stored as {stored}, but this file gives "
            f"{(experiment.name, experiment.config)}. Expected one configuration per id"
        )


def write_experiment(db: Any, experiment: Experiment) -> None:
    """Idempotent: the row is written once per experiment id, and checked on every later run."""
    params = (experiment.experiment_id, experiment.name, Jsonb(experiment.config))
    if db.execute(_INSERT_EXPERIMENT, params).rowcount != 1:
        check_experiment(db, experiment)  # another run inserted it since the check


def insert_replay_run(
    db: Any, replay_run_id: str, experiment: Experiment, window: ReplayWindow
) -> None:
    params = (
        replay_run_id,
        experiment.experiment_id,
        window.start,
        window.end,
        RunStatus.STARTED.value,
    )
    db.execute(_INSERT_REPLAY_RUN, params)


def set_service_versions(db: Any, replay_run_id: str, versions: dict[str, str]) -> None:
    """The build version each service under test reported: {"<service>": "<version>"}."""
    if db.execute(_UPDATE_SERVICE_VERSIONS, (Jsonb(versions), replay_run_id)).rowcount != 1:
        raise LookupError(f"No replay_run row {replay_run_id} to record {versions} on")


def set_status(db: Any, replay_run_id: str, status: RunStatus) -> None:
    params = (status.value, status.value in _FINAL, replay_run_id)
    if db.execute(_UPDATE_STATUS, params).rowcount != 1:
        raise LookupError(f"No replay_run row {replay_run_id} to set to {status.value}")
