"""The write of a family calibration version (`steps.fit_family_calibration.state_rows`
through `ml.normal_state.write_version`) against the stack's Postgres, and its read back by the
explainer's loader (`ml.normal_state.read_version`, `explainer.calibration.calibration_of`):
the kind, the keys, both payloads, and the controls and counters the explainer then holds.

Needs `just up` with the migrations applied and the environment of `infra-local/.env`
(`just test-integration` loads it). Reads no bronze. The test writes under its own version
id `itest-<uuid>` and removes its rows and its version afterwards, nothing else.
"""

import uuid
from collections.abc import Iterator
from datetime import date

import polars as pl
import psycopg
import pytest
from replayer_stack import checked_config

from config import Config
from explainer.calibration import KIND, calibration_of, scoring_values
from ml.normal_state import NormalStateVersion, read_version, write_version
from steps.fit_family_calibration import state_rows

pytestmark = pytest.mark.integration

DAYS = (date(2021, 3, 4), date(2021, 3, 5))


@pytest.fixture(scope="module")
def config() -> Config:
    return checked_config()


@pytest.fixture
def db(config) -> Iterator[psycopg.Connection]:
    with psycopg.connect(config.database_url or "", autocommit=True) as connection:
        yield connection


@pytest.fixture
def version(db) -> Iterator[NormalStateVersion]:
    """A throwaway version id, its rows and its version row removed afterwards."""
    version_id = f"itest-{uuid.uuid4().hex}"
    try:
        yield NormalStateVersion(version_id, KIND, DAYS, "0123abc.dirty")
    finally:
        db.execute("DELETE FROM normal_state WHERE version_id = %s", (version_id,))
        db.execute("DELETE FROM normal_state_version WHERE version_id = %s", (version_id,))


def test_a_family_calibration_written_is_read_back_as_the_controls_and_counters_fitted(db, version):
    controls = pl.DataFrame(
        {
            "component": ["MG01", "MG01", "MG01", "apache02"],
            "family": ["cpu", "cpu", "cpu", "log_errors"],
            "wait_s": [300, 300, 600, 300],
            "score": [0.1 + 0.2, -3.5, 1000.0, 0.0],
            "time": [None] * 4,
        }
    )
    counters = pl.DataFrame(
        {
            "component": ["Mysql01"],
            "series": ["Mysql-MySQL_3306_Com_select"],
            "steps": [5000],
            "negative": [0],
            "positive": [4321],
        }
    )

    write_version(db, version, state_rows(version.version_id, controls, counters))
    days, rows = read_version(db, version.version_id, KIND)
    loaded = calibration_of(version.version_id, days, rows)

    assert days == DAYS
    assert [row[:3] for row in rows] == [
        ("MG01", "cpu@300s", "family_controls.v1"),
        ("MG01", "cpu@600s", "family_controls.v1"),
        ("Mysql01", "Mysql-MySQL_3306_Com_select", "counter_series.v1"),
        ("apache02", "log_errors@300s", "family_controls.v1"),
    ]  # byte order, whatever the database's locale
    assert rows[0][3] == {
        "family": "cpu",
        "wait_s": 300,
        "scores": [-3.5, 0.1 + 0.2],
        "scoring": scoring_values(),
    }
    assert rows[2][3] == {"steps": 5000, "negative_steps": 0, "positive_steps": 4321}
    assert loaded.controls[("MG01", "cpu", 300)].tolist() == [-3.5, 0.1 + 0.2]
    assert loaded.waits == (300, 600)
    assert loaded.counters.rows() == [("Mysql01", "Mysql-MySQL_3306_Com_select")]
