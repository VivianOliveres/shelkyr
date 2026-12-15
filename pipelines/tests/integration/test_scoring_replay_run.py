"""The scoring's read of the `detection` rows (`scoring.replay_run.read_detections`) against
the stack's Postgres: the component a row names reaches the matching, a null one as None.

Needs `just up` with the migrations applied and the environment of `infra-local/.env`
(`just test-integration` loads it). No replay: the test writes one `replay_run` row in
`started` (never `done`, so no result selects it) and its `detection` rows, then removes
them, and the `experiment` row only if it created it.
"""

import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import psycopg
import pytest
from replayer_stack import checked_config

from config import Config
from replayer.experiment import Experiment, load_experiment
from replayer.run_registry import insert_replay_run, write_experiment
from replayer.window import ReplayWindow
from scoring.detection import Detection
from scoring.replay_run import read_detections

pytestmark = pytest.mark.integration

REPO = next(path for path in Path(__file__).resolve().parents if (path / "justfile").is_file())
WINDOW = ReplayWindow(datetime(2021, 3, 12, 2, tzinfo=UTC), datetime(2021, 3, 12, 5, tzinfo=UTC))


def at(minute: int) -> datetime:
    """2021-03-12 at 02:<minute> UTC (10:<minute> UTC+8), inside WINDOW."""
    return datetime(2021, 3, 12, 2, minute, tzinfo=UTC)


_INSERT_DETECTION = """
    INSERT INTO detection (replay_run_id, sequence, experiment_id, stage, detected_at, component)
    VALUES (%s, %s, %s, %s, %s, %s)
"""


@pytest.fixture(scope="module")
def config() -> Config:
    return checked_config()


@pytest.fixture
def stored_run(config) -> Iterator[tuple[str, Experiment]]:
    """A `replay_run` row of `experiments/skeleton.toml`, removed with its rows afterwards."""
    experiment = load_experiment(REPO / "experiments" / "skeleton.toml")
    run_id = f"itest-{uuid.uuid4().hex}"
    with psycopg.connect(config.database_url or "", autocommit=True) as db:
        known = db.execute(
            "SELECT 1 FROM experiment WHERE experiment_id = %s", (experiment.experiment_id,)
        ).fetchone()
        write_experiment(db, experiment)
        insert_replay_run(db, run_id, experiment, WINDOW)
        try:
            yield run_id, experiment
        finally:
            db.execute("DELETE FROM detection WHERE replay_run_id = %s", (run_id,))
            db.execute("DELETE FROM replay_run WHERE replay_run_id = %s", (run_id,))
            if known is None:
                db.execute(
                    "DELETE FROM experiment WHERE experiment_id = %s", (experiment.experiment_id,)
                )


def test_read_detections_returns_the_component_each_row_names(config, stored_run):
    run_id, experiment = stored_run
    rows = [
        (1, "fixed_rate", at(30), None),
        (0, "robust_z", at(26), "IG02"),
    ]
    with psycopg.connect(config.database_url or "", autocommit=True) as db:
        for sequence, stage, detected_at, component in rows:
            db.execute(
                _INSERT_DETECTION,
                (run_id, sequence, experiment.experiment_id, stage, detected_at, component),
            )

        detections = read_detections(db, run_id)

    assert detections == [
        Detection(0, at(26), "robust_z", "IG02"),
        Detection(1, at(30), "fixed_rate", None),
    ]
