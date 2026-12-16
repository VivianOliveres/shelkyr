"""The version id and the refusal of an existing version (`ml.normal_state`), shared by the
steps that fit a normal state. The write itself (keys, payload, one transaction) is held
against Postgres by `tests/integration/test_steps_fit_series_spread.py`."""

import pytest
from normal_state_db import Answers

from ml.normal_state import (
    VersionExistsError,
    VersionIdError,
    check_version_id,
    code_version,
    require_new_version,
)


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
