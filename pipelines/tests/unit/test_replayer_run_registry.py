import re
from dataclasses import dataclass, field
from datetime import UTC, datetime

import pytest
from replayer_bronze import REPO

from replayer.experiment import Experiment
from replayer.run_registry import (
    ExperimentConflictError,
    RunStatus,
    check_experiment,
    insert_replay_run,
    set_service_versions,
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
    ("status", "finished"),
    [
        (RunStatus.PUBLISHED, False),
        (RunStatus.SCORING, False),
        (RunStatus.FAILED, True),
        (RunStatus.DONE, True),
    ],
)
def test_set_status_updates_the_run_and_ends_it_when_failed_or_done(status, finished):
    db = FakeConnection()

    set_status(db, "run-1", status)

    ((sql, params),) = db.executed
    assert sql.startswith("UPDATE replay_run SET status = %s")
    assert params == (status.value, finished, "run-1")


def test_set_status_of_an_unknown_run_raises():
    db = FakeConnection(rowcounts=[0])

    with pytest.raises(LookupError, match="run-1"):
        set_status(db, "run-1", RunStatus.PUBLISHED)


def test_run_status_values_are_those_the_check_constraint_of_the_table_accepts():
    # The constraint as the last up migration that defines it leaves it (000001, then 000005).
    migrations = sorted((REPO / "infra-local" / "migrations").glob("*.up.sql"))
    pattern = r"CHECK \(status IN \(([^)]*)\)\)"
    found = [m for path in migrations for m in re.findall(pattern, path.read_text("utf-8"))]

    assert found, "the CHECK constraint of replay_run.status moved"
    accepted = {value.strip().strip("'") for value in found[-1].split(",")}
    assert accepted == {"started", "published", "scoring", "done", "failed"}
    assert {status.value for status in RunStatus} == accepted


def test_set_service_versions_writes_the_version_of_each_service_as_json():
    db = FakeConnection()

    set_service_versions(db, "run-1", {"service-anomaly-detector": "0.1.0+394f1df78fb6"})

    ((sql, params),) = db.executed
    assert sql == "UPDATE replay_run SET service_versions = %s WHERE replay_run_id = %s"
    assert params[0].obj == {"service-anomaly-detector": "0.1.0+394f1df78fb6"}
    assert params[1] == "run-1"


def test_set_service_versions_of_an_unknown_run_raises():
    db = FakeConnection(rowcounts=[0])

    with pytest.raises(LookupError, match="No replay_run row run-1"):
        set_service_versions(db, "run-1", {"service-anomaly-detector": "v"})
