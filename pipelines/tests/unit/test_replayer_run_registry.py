from dataclasses import dataclass, field
from datetime import UTC, datetime

import pytest

from replayer.experiment import Experiment
from replayer.run_registry import (
    ExperimentConflictError,
    RunStatus,
    check_experiment,
    insert_replay_run,
    set_status,
    write_experiment,
)
from replayer.window import ReplayWindow

EXPERIMENT = Experiment(
    name="skeleton",
    config={"name": "skeleton", "detector": {"algorithm": "skeleton"}},
    config_json='{"detector":{"algorithm":"skeleton"},"name":"skeleton"}',
    experiment_id="0123456789abcdef",
)


def a_window() -> ReplayWindow:
    return ReplayWindow(datetime(2021, 3, 4, 2, tzinfo=UTC), datetime(2021, 3, 4, 3, tzinfo=UTC))


@dataclass
class FakeCursor:
    rowcount: int
    row: tuple | None = None

    def fetchone(self) -> tuple | None:
        return self.row


@dataclass
class FakeConnection:
    """Shaped like psycopg.Connection.execute: records each statement and its parameters."""

    rowcounts: list[int] = field(default_factory=list)
    stored: tuple | None = None
    executed: list[tuple[str, tuple]] = field(default_factory=list)

    def execute(self, sql: str, params: tuple) -> FakeCursor:
        self.executed.append((" ".join(sql.split()), params))
        return FakeCursor(self.rowcounts.pop(0) if self.rowcounts else 1, self.stored)


def test_write_experiment_inserts_id_name_and_config_once():
    db = FakeConnection(rowcounts=[1])

    write_experiment(db, EXPERIMENT)

    ((sql, params),) = db.executed
    assert sql.startswith("INSERT INTO experiment")
    assert "ON CONFLICT (experiment_id) DO NOTHING" in sql
    assert params[:2] == ("0123456789abcdef", "skeleton")
    assert params[2].obj == EXPERIMENT.config


def test_write_experiment_already_stored_with_the_same_config_is_kept():
    db = FakeConnection(rowcounts=[0], stored=("skeleton", EXPERIMENT.config))

    write_experiment(db, EXPERIMENT)

    assert db.executed[1] == (
        "SELECT name, config FROM experiment WHERE experiment_id = %s",
        ("0123456789abcdef",),
    )


def test_write_experiment_stored_with_another_config_raises():
    db = FakeConnection(rowcounts=[0], stored=("skeleton", {"name": "skeleton"}))

    with pytest.raises(ExperimentConflictError, match="0123456789abcdef"):
        write_experiment(db, EXPERIMENT)


def test_check_experiment_not_stored_yet_reads_only():
    db = FakeConnection(stored=None)

    check_experiment(db, EXPERIMENT)

    assert db.executed == [
        ("SELECT name, config FROM experiment WHERE experiment_id = %s", ("0123456789abcdef",))
    ]


def test_check_experiment_stored_with_the_same_config_passes():
    check_experiment(FakeConnection(stored=("skeleton", EXPERIMENT.config)), EXPERIMENT)


def test_check_experiment_stored_with_another_config_raises():
    db = FakeConnection(stored=("skeleton", {"name": "skeleton"}))

    with pytest.raises(ExperimentConflictError, match="0123456789abcdef"):
        check_experiment(db, EXPERIMENT)


def test_insert_replay_run_writes_the_run_as_started_with_its_window():
    db = FakeConnection()

    insert_replay_run(db, "run-1", EXPERIMENT, a_window())

    ((sql, params),) = db.executed
    assert sql.startswith("INSERT INTO replay_run")
    assert params == ("run-1", "0123456789abcdef", a_window().start, a_window().end, "started")


@pytest.mark.parametrize(
    ("status", "finished"), [(RunStatus.PUBLISHED, False), (RunStatus.FAILED, True)]
)
def test_set_status_updates_the_run_and_ends_it_only_on_failure(status, finished):
    db = FakeConnection()

    set_status(db, "run-1", status)

    ((sql, params),) = db.executed
    assert sql.startswith("UPDATE replay_run SET status = %s")
    assert params == (status.value, finished, "run-1")


def test_set_status_of_an_unknown_run_raises():
    db = FakeConnection(rowcounts=[0])

    with pytest.raises(LookupError, match="run-1"):
        set_status(db, "run-1", RunStatus.PUBLISHED)


def test_run_status_values_are_those_the_table_accepts():
    assert {status.value for status in RunStatus} == {"started", "published", "failed"}
