"""The write of a normal state version (`steps.fit_series_spread.write_version`) against the
stack's Postgres: the keys and the payload as the detector will read them, the refusal of an
existing version, and one transaction for the version and its rows.

Needs `just up` with the migrations applied and the environment of `infra-local/.env`
(`just test-integration` loads it). Reads no bronze. Each test writes under its own version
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
from steps.fit_series_spread import (
    KIND,
    NormalStateVersion,
    VersionExistsError,
    require_new_version,
    write_version,
)

pytestmark = pytest.mark.integration

DAYS = (date(2021, 3, 4), date(2021, 3, 5))
MEMORY = "OSLinux-OSLinux_MEMORY_MEMORY_CacheMem"
SCHEMA = {"component": pl.String, "series": pl.String, "spread": pl.Float64, "points": pl.UInt32}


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


def spreads(rows: list[tuple]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=SCHEMA, orient="row")


def test_write_version_writes_the_version_and_one_row_per_series(db, version):
    write_version(
        db,
        version,
        spreads([("Tomcat01", MEMORY, 0.1 + 0.2, 1440), ("apache01", MEMORY, 0.0, 3)]),
    )

    stored = db.execute(
        "SELECT kind, days, code_version FROM normal_state_version WHERE version_id = %s",
        (version.version_id,),
    ).fetchone()
    rows = db.execute(
        "SELECT component, series, payload_kind, payload FROM normal_state "
        'WHERE version_id = %s ORDER BY component COLLATE "C", series COLLATE "C"',
        (version.version_id,),
    ).fetchall()
    assert stored == ("series_spread", list(DAYS), "0123abc.dirty")
    assert rows == [
        ("Tomcat01", MEMORY, "series_spread.v1", {"spread": 0.1 + 0.2, "points": 1440}),
        ("apache01", MEMORY, "series_spread.v1", {"spread": 0.0, "points": 3}),
    ]
    # Read back as the detector will: the float to the last bit, the count an integer.
    payload_types = db.execute(
        "SELECT jsonb_typeof(payload -> 'spread'), (payload ->> 'points') FROM normal_state "
        "WHERE version_id = %s AND component = 'Tomcat01'",
        (version.version_id,),
    ).fetchone()
    assert payload_types == ("number", "1440")


def test_write_version_with_an_existing_version_raises_and_keeps_the_first(db, version):
    write_version(db, version, spreads([("Tomcat01", MEMORY, 1.0, 10)]))

    with pytest.raises(VersionExistsError, match=version.version_id):
        require_new_version(db, version.version_id)
    with pytest.raises(VersionExistsError, match=version.version_id):
        write_version(db, version, spreads([("Tomcat01", MEMORY, 2.0, 20)]))

    payloads = db.execute(
        "SELECT payload FROM normal_state WHERE version_id = %s", (version.version_id,)
    ).fetchall()
    assert payloads == [({"spread": 1.0, "points": 10},)]


def test_write_version_failing_on_a_row_writes_no_version_and_no_row(db, version):
    # Two rows on one key: the version row is inserted first, then the second row fails.
    duplicated = spreads([("Tomcat01", MEMORY, 1.0, 10), ("Tomcat01", MEMORY, 2.0, 20)])

    with pytest.raises(psycopg.errors.UniqueViolation):
        write_version(db, version, duplicated)

    counts = db.execute(
        "SELECT (SELECT count(*) FROM normal_state_version WHERE version_id = %s), "
        "(SELECT count(*) FROM normal_state WHERE version_id = %s)",
        (version.version_id, version.version_id),
    ).fetchone()
    assert counts == (0, 0)


def test_write_version_writes_more_rows_than_one_batch(db, version, monkeypatch):
    monkeypatch.setattr("steps.fit_series_spread.BATCH_ROWS", 2)
    rows = [("Tomcat01", f"kpi-{n}", float(n), n + 1) for n in range(5)]

    write_version(db, version, spreads(rows))

    count = db.execute(
        "SELECT count(*) FROM normal_state WHERE version_id = %s", (version.version_id,)
    ).fetchone()
    assert count == (5,)
