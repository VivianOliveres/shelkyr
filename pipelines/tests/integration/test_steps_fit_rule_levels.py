"""The write of a rule level version (`steps.fit_rule_levels.state_rows` through
`ml.normal_state.write_version`) against the stack's Postgres: the kind, the keys and the
`rule_level.v1` payload as the detector will read them. The transaction and the refusal of an
existing version are held by `test_steps_fit_series_spread.py`, on the same writer.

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
from ml.normal_state import NormalStateVersion, write_version
from steps.fit_rule_levels import KIND, state_rows

pytestmark = pytest.mark.integration

DAYS = (date(2021, 3, 4), date(2021, 3, 5))
CPU = "OSLinux-CPU_CPU_CPUCpuUtil"
SCHEMA = {
    "rule": pl.String,
    "component": pl.String,
    "series": pl.String,
    "level": pl.Float64,
    "quantile": pl.Float64,
    "points": pl.UInt32,
}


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


def test_write_version_of_rule_levels_writes_the_kind_and_the_rule_level_payloads(db, version):
    levels = pl.DataFrame(
        [
            ("cpu_high", "Tomcat01", CPU, 0.1 + 0.2, 0.999, 3221),
            ("tier_share_low", "MG02", "trace:tier_share", 0.0, 0.001, 3697),
        ],
        schema=SCHEMA,
        orient="row",
    )

    write_version(db, version, state_rows(version.version_id, levels))

    kind = db.execute(
        "SELECT kind FROM normal_state_version WHERE version_id = %s", (version.version_id,)
    ).fetchone()
    rows = db.execute(
        "SELECT component, series, payload_kind, payload, jsonb_typeof(payload -> 'level'), "
        "payload ->> 'points' FROM normal_state "
        'WHERE version_id = %s ORDER BY component COLLATE "C", series COLLATE "C"',
        (version.version_id,),
    ).fetchall()
    assert kind == ("rule_level",)
    assert rows == [
        (
            "MG02",
            "trace:tier_share",
            "rule_level.v1",
            {"rule": "tier_share_low", "level": 0.0, "quantile": 0.001, "points": 3697},
            "number",
            "3697",
        ),
        (
            "Tomcat01",
            CPU,
            "rule_level.v1",
            {"rule": "cpu_high", "level": 0.1 + 0.2, "quantile": 0.999, "points": 3221},
            "number",
            "3221",
        ),
    ]
