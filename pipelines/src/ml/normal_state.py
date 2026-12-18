"""The write of a normal state version, shared by the steps that fit one
(`steps.fit_series_spread`, `steps.fit_rule_levels`, `steps.fit_family_calibration`), and its
read by an offline reader (the explainer's scoring): the tables of
`infra-local/migrations/000006_normal_state.up.sql`.

A version is immutable: the version id is a lowercase slug, an existing id is refused before
anything is read, and the version row and its rows are written in one transaction, so a
failure writes nothing. A corrected fit gets a new id; there is no overwrite and no
delete-before-write.
"""

import itertools
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

import psycopg

from utils.logging import get_logger

logger = get_logger(__name__)

# Rows per executemany: a few thousand series in all, sent in pipeline mode.
BATCH_ROWS = 1000
# A slug: an experiment file names it, and it is a lock file name.
_VERSION_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,127}")

_SELECT_VERSION = "SELECT kind FROM normal_state_version WHERE version_id = %s"
_SELECT_KIND_DAYS = "SELECT kind, days FROM normal_state_version WHERE version_id = %s"
_SELECT_ROWS = """
    SELECT component, series, payload_kind, payload FROM normal_state
    WHERE version_id = %s ORDER BY component COLLATE "C", series COLLATE "C"
"""
_INSERT_VERSION = """
    INSERT INTO normal_state_version (version_id, kind, days, code_version)
    VALUES (%s, %s, %s, %s)
"""
_INSERT_STATE = """
    INSERT INTO normal_state (version_id, component, series, payload_kind, payload)
    VALUES (%s, %s, %s, %s, %s)
"""


class VersionIdError(ValueError):
    """A version id that is not a lowercase slug."""


class VersionExistsError(RuntimeError):
    """The version id is already written: a version is immutable."""


class UnknownVersionError(LookupError):
    """No version of that id and kind, or one without a row."""


@dataclass(frozen=True)
class NormalStateVersion:
    """The `normal_state_version` row."""

    version_id: str
    kind: str
    days: tuple[date, ...]
    code_version: str


def check_version_id(text: str) -> str:
    if not _VERSION_ID.fullmatch(text):
        raise VersionIdError(
            f"Version id {text!r}. Expected a lowercase slug of 1 to 128 characters, "
            "[a-z0-9] then [a-z0-9._-], e.g. series-spread-train-v1"
        )
    return text


def require_new_version(db: Any, version_id: str) -> None:
    """Raise `VersionExistsError` when `version_id` is written. `db`: a psycopg connection."""
    found = db.execute(_SELECT_VERSION, (version_id,)).fetchone()
    if found is not None:
        raise VersionExistsError(
            f"Normal state version {version_id!r} already exists (kind {found[0]}). A version "
            "is immutable: expected a new version id"
        )


def write_version(db: Any, version: NormalStateVersion, rows: Sequence[tuple[Any, ...]]) -> None:
    """The version row, then `rows` (`normal_state` rows: version id, component, series,
    payload kind, payload) in batches, in one transaction: on any failure nothing is written.
    `db`: a psycopg connection in autocommit, so the transaction is a real one."""
    version_params = (version.version_id, version.kind, list(version.days), version.code_version)
    with db.transaction(), db.cursor() as cursor:
        try:
            cursor.execute(_INSERT_VERSION, version_params)
        except psycopg.errors.UniqueViolation as error:
            # Written since require_new_version: the key holds the immutability.
            raise VersionExistsError(
                f"Normal state version {version.version_id!r} already exists. A version is "
                "immutable: expected a new version id"
            ) from error
        for batch in itertools.batched(rows, BATCH_ROWS):
            cursor.executemany(_INSERT_STATE, batch)
    logger.info("Version %s written: %d series", version.version_id, len(rows))


def read_version(
    db: Any, version_id: str, kind: str
) -> tuple[tuple[date, ...], list[tuple[str, str, str, Any]]]:
    """The days a version was fitted on and its rows (`component`, `series`, `payload_kind`,
    `payload`), sorted by component and series. Raises `UnknownVersionError` for a version
    that does not exist, is of another kind or has no row. `db`: a psycopg connection."""
    found = db.execute(_SELECT_KIND_DAYS, (version_id,)).fetchone()
    if found is None or found[0] != kind:
        what = "no such version" if found is None else f"a version of kind {found[0]}"
        raise UnknownVersionError(
            f"Normal state version {version_id!r}: {what}. Expected a version of kind {kind}"
        )
    rows = [tuple(row) for row in db.execute(_SELECT_ROWS, (version_id,)).fetchall()]
    if not rows:
        raise UnknownVersionError(f"Normal state version {version_id!r} has no row")
    return tuple(found[1]), rows


def code_version(provenance: dict[str, str]) -> str:
    """The git commit, suffixed `.dirty` like the detector's build version when the tree had
    uncommitted changes."""
    dirty = provenance["git_dirty"] == "true"
    return provenance["git_sha"] + (".dirty" if dirty else "")
