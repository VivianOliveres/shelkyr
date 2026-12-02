"""The exclusions of the unlabelled user-facing failures: `scenarios/bank-exclusions.toml`,
written by hand from `just episode-evidence` (`.claude/decisions/evaluation.md`, 2026-12-02,
the last two entries), read and checked here, scored by `scoring.detection`.

Scoring code only, like the labels: the replayer's publishing code never reaches this module
or the file, and the Rust services never read the file (`tests/unit/test_replayer_labels_
guard.py`, `tests/unit/test_scoring_exclusions.py`).

Each `[[exclusion]]` holds exactly `name`, `category` (strict or loose), `first_wrong` and
`back_at_level` (aware times: the first minute visibly wrong, the first minute back at level)
and `why`. The window is derived by `scoring.detection.Exclusion` from the detection window's
margins: the file never states one. `read_exclusions` raises `ExclusionFileError` naming the
offending value for a missing or malformed file, an unknown or missing key, a category outside
the two, a naive time, `back_at_level` not after `first_wrong`, a failure on no dataset day, a
name given twice, and two windows that overlap.
"""

import tomllib
from datetime import datetime
from pathlib import Path
from typing import Any

from scoring.catalogue import repository_root
from scoring.day_roles import DAY_ROLES, owner_day
from scoring.detection import (
    Exclusion,
    ExclusionCategory,
    OverlappingExclusionsError,
    require_disjoint_exclusions,
)
from storage.paths import partition_date

EXCLUSIONS_FILE = Path("scenarios") / "bank-exclusions.toml"  # from the repository root
_TIMES = ("first_wrong", "back_at_level")
_TEXTS = ("name", "why")
_KEYS = frozenset({"name", "category", *_TIMES, "why"})


class ExclusionFileError(ValueError):
    """The exclusion file is missing, malformed, or holds an invalid exclusion."""


def exclusions_path() -> Path:
    """The exclusion file in the repository holding this module."""
    return repository_root() / EXCLUSIONS_FILE


def read_exclusions(path: Path) -> tuple[Exclusion, ...]:
    """The exclusions of `path`, earliest first, checked (module docstring)."""
    try:
        document = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ExclusionFileError(f"Cannot read the exclusions {path}: {error}") from error
    extra = sorted(set(document) - {"exclusion"})
    if extra:
        raise ExclusionFileError(f"{path}: unknown key(s) {extra}. Expected [[exclusion]] only")
    exclusions = [_exclusion(entry, path) for entry in _entries(document, path)]
    names = [exclusion.name for exclusion in exclusions]
    twice = sorted({name for name in names if names.count(name) > 1})
    if twice:
        raise ExclusionFileError(f"{path}: name(s) given twice: {twice}. Expected unique names")
    try:
        require_disjoint_exclusions(exclusions)
    except OverlappingExclusionsError as error:
        raise ExclusionFileError(f"{path}: {error}") from error
    return tuple(sorted(exclusions))


def _entries(document: dict[str, Any], path: Path) -> list[dict[str, Any]]:
    """The `[[exclusion]]` tables of `document`, none when the key is absent."""
    entries = document.get("exclusion", [])
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        raise ExclusionFileError(
            f"{path}: exclusion {entries!r}. Expected an array of [[exclusion]] tables"
        )
    return entries


def _exclusion(entry: dict[str, Any], path: Path) -> Exclusion:
    where = f"{path}, exclusion {entry.get('name')!r}"
    keys = set(entry)
    if keys != _KEYS:
        raise ExclusionFileError(
            f"{where}: missing {sorted(_KEYS - keys)}, unknown {sorted(keys - _KEYS)}. "
            f"Expected exactly {sorted(_KEYS)}"
        )
    for key in _TEXTS:
        if not isinstance(entry[key], str) or not entry[key].strip():
            raise ExclusionFileError(f"{where}: {key} {entry[key]!r}. Expected a non-empty text")
    first_wrong, back_at_level = (
        _aware(entry[key], key, where)  # pragma: no mutate - error wording
        for key in _TIMES
    )
    categories = [category.value for category in ExclusionCategory]
    if entry["category"] not in categories:
        raise ExclusionFileError(
            f"{where}: category {entry['category']!r}. Expected one of {categories}"
        )
    if back_at_level <= first_wrong:
        raise ExclusionFileError(
            f"{where}: back_at_level {back_at_level.isoformat()} is not after first_wrong "
            f"{first_wrong.isoformat()}. Expected a failure that ends after it starts"
        )
    _require_dataset_days(first_wrong, back_at_level, where)  # pragma: no mutate - wording
    return Exclusion(
        first_wrong, back_at_level, entry["name"], ExclusionCategory(entry["category"])
    )


def _aware(value: Any, key: str, where: str) -> datetime:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ExclusionFileError(
            f"{where}: {key} {value!r}. Expected a time with its offset, "
            "e.g. 2021-03-04T09:56:00+08:00"  # pragma: no mutate - error wording
        )
    return value


def _require_dataset_days(first_wrong: datetime, back_at_level: datetime, where: str) -> None:
    """The failure starts on a dataset day or just before one (`owner_day`) and is back at
    level on a dataset day."""
    start_day, end_day = owner_day(first_wrong), partition_date(back_at_level)
    if start_day is None or end_day not in DAY_ROLES:
        days = ", ".join(str(day) for day in DAY_ROLES)  # pragma: no mutate - error wording
        raise ExclusionFileError(
            f"{where}: first_wrong {first_wrong.isoformat()} and back_at_level "
            f"{back_at_level.isoformat()} are not both on a dataset day ({days})"
        )
