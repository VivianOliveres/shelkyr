"""The version id and the refusal of an existing version (`ml.normal_state`), shared by the
steps that fit a normal state. The write itself (keys, payload, one transaction) is held
against Postgres by `tests/integration/test_steps_fit_series_spread.py`."""

from datetime import date

import pytest
from normal_state_db import Answers

from ml.normal_state import (
    UnknownVersionError,
    VersionExistsError,
    VersionIdError,
    check_version_id,
    code_version,
    read_version,
    require_new_version,
)


class Stored:
    """A connection holding one version (`kind`, `days`) and its `rows`; records the
    statements."""

    def __init__(self, version: tuple | None, rows: list[tuple]) -> None:
        self.version, self.rows = version, rows
        self.statements: list[tuple[str, tuple]] = []
        self._last = ""

    def execute(self, statement: str, params: tuple = ()) -> "Stored":
        self.statements.append((statement, params))
        self._last = statement
        return self

    def fetchone(self) -> tuple | None:
        return self.version

    def fetchall(self) -> list[tuple]:
        return self.rows


def test_read_version_gives_the_days_and_the_rows_of_a_version_of_its_kind():
    rows = [("MG01", "cpu@300s", "family_controls.v1", {"scores": [1.0]})]
    db = Stored(("family_calibration", [date(2021, 3, 4)]), rows)

    days, found = read_version(db, "v1", "family_calibration")

    assert days == (date(2021, 3, 4),)
    assert found == rows
    assert [params for _, params in db.statements] == [("v1",), ("v1",)]
    assert "FROM normal_state_version" in db.statements[0][0]
    assert 'ORDER BY component COLLATE "C", series COLLATE "C"' in db.statements[1][0]


@pytest.mark.parametrize(
    ("version", "rows", "named"),
    [
        (None, [], "no such version"),
        (("rule_level", [date(2021, 3, 4)]), [("a", "b", "c", {})], "a version of kind rule_level"),
        (("family_calibration", [date(2021, 3, 4)]), [], "has no row"),
    ],
)
def test_read_version_of_a_missing_version_of_another_kind_or_empty_raises(version, rows, named):
    with pytest.raises(UnknownVersionError, match=named):
        read_version(Stored(version, rows), "v1", "family_calibration")


@pytest.mark.parametrize("version_id", ["series-spread-train-v1", "a", "v1.2_b"])
def test_check_version_id_accepts_a_lowercase_slug(version_id):
    assert check_version_id(version_id) == version_id


@pytest.mark.parametrize("version_id", ["", "Series", "-v1", "v 1", "v1/../x", "x" * 129])
def test_check_version_id_refuses_anything_else(version_id):
    with pytest.raises(VersionIdError, match="Expected"):
        check_version_id(version_id)


def test_require_new_version_with_an_existing_version_raises_naming_it():
    db = Answers(("series_spread",))

    with pytest.raises(VersionExistsError, match="'v1' already exists"):
        require_new_version(db, "v1")
    assert db.statements[0][1] == ("v1",)


def test_require_new_version_with_an_unknown_version_passes():
    require_new_version(Answers(None), "v1")


@pytest.mark.parametrize(("dirty", "expected"), [("true", "abc123.dirty"), ("false", "abc123")])
def test_code_version_is_the_commit_marked_dirty_when_the_tree_was(dirty, expected):
    provenance = {"git_sha": "abc123", "git_dirty": dirty, "lockfile_sha256": "f"}

    assert code_version(provenance) == expected
