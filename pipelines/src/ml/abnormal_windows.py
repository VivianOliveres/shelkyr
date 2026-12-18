"""The abnormal windows of the normal period: `scenarios/bank-fit-abnormal.toml`, written by
hand, read and checked here, left out by the fit of the rule levels
(`.claude/decisions/architecture.md`, 2026-12-17, "The memory rise gets a floor, IG gets a
user-CPU rule with one level per type, and the fit leaves out listed abnormal windows").

A window is an unlabelled fault seen in a component's telemetry on a train day: a level fitted
on a normal period that holds it is a level on the fault. Two fit steps read it, both on train
days only. The fit of the rule levels (`steps.fit_rule_levels`) removes each window from ITS
component's normal period, and from no other's. The fit of the explainer's family calibration
(`steps.fit_family_calibration`) takes no control time whose control window meets any of
them, widened by its margin, whatever the component. Nothing else reads it: not the scoring
(a detection in a window stays a false positive), not the publishing code, not the Rust
services (`tests/unit/test_replayer_labels_guard.py`, `tests/unit/test_ml_abnormal_windows.py`).
It is not the exclusion list (`scoring.exclusions`), which the scoring reads.

Each `[[window]]` holds exactly `id`, `component`, `start`, `end` (aware times, both included)
and `reason`. `read_abnormal_windows` raises `AbnormalWindowFileError` naming the offending
value for a missing or malformed file, an unknown or missing key, an empty text, a component
that is not a `cmdb_id` of a type of the rule table, a naive time, `end` not after `start`, a
window on a day that is not a train day (`DAY_ROLES`), and an id given twice.
"""

import hashlib
import tomllib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl

from ml.rule_features import ALL_TYPES, component_type
from scoring.catalogue import repository_root
from scoring.day_roles import TrainDaysOnlyError, require_train_days
from storage.paths import partition_date

ABNORMAL_WINDOWS_FILE = Path("scenarios") / "bank-fit-abnormal.toml"  # from the repository root
_TEXTS = ("id", "component", "reason")
_KEYS = frozenset({*_TEXTS, "start", "end"})


class AbnormalWindowFileError(ValueError):
    """The abnormal window file is missing, malformed, or holds an invalid window."""


@dataclass(frozen=True, order=True)
class AbnormalWindow:
    """A window of one component left out of its normal period, both bounds included."""

    start: datetime
    end: datetime
    component: str
    id: str
    reason: str


def abnormal_windows_path() -> Path:
    """The abnormal window file in the repository holding this module."""
    return repository_root() / ABNORMAL_WINDOWS_FILE


def abnormal_windows_sha256(path: Path) -> str:
    """The SHA-256 of the file's bytes: two fits with the same hash read the same file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_abnormal_windows(path: Path) -> tuple[AbnormalWindow, ...]:
    """The windows of `path`, earliest first, checked (module docstring)."""
    try:
        document = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise AbnormalWindowFileError(
            f"Cannot read the abnormal windows {path}: {error}"
        ) from error
    extra = sorted(set(document) - {"window"})
    if extra:
        raise AbnormalWindowFileError(f"{path}: unknown key(s) {extra}. Expected [[window]] only")
    entries = document.get("window", [])
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        raise AbnormalWindowFileError(
            f"{path}: window {entries!r}. Expected an array of [[window]] tables"
        )
    windows = [_window(entry, path) for entry in entries]
    ids = [window.id for window in windows]
    twice = sorted({item for item in ids if ids.count(item) > 1})
    if twice:
        raise AbnormalWindowFileError(f"{path}: id(s) given twice: {twice}. Expected unique ids")
    return tuple(sorted(windows))


def _window(entry: dict[str, Any], path: Path) -> AbnormalWindow:
    where = f"{path}, window {entry.get('id')!r}"
    keys = set(entry)
    if keys != _KEYS:
        raise AbnormalWindowFileError(
            f"{where}: missing {sorted(_KEYS - keys)}, unknown {sorted(keys - _KEYS)}. "
            f"Expected exactly {sorted(_KEYS)}"
        )
    for key in _TEXTS:
        if not isinstance(entry[key], str) or not entry[key].strip():
            raise AbnormalWindowFileError(
                f"{where}: {key} {entry[key]!r}. Expected a non-empty text"
            )
    _require_component(entry["component"], where)
    start, end = _aware(entry["start"], "start", where), _aware(entry["end"], "end", where)
    if end <= start:
        raise AbnormalWindowFileError(
            f"{where}: end {end.isoformat()} is not after start {start.isoformat()}. "
            "Expected a window that ends after it starts"  # pragma: no mutate - error wording
        )
    try:
        require_train_days([partition_date(start), partition_date(end)])
    except TrainDaysOnlyError as error:
        raise AbnormalWindowFileError(f"{where}: {error}") from error
    return AbnormalWindow(start, end, entry["component"], entry["id"], entry["reason"])


def _require_component(component: str, where: str) -> None:
    """A `cmdb_id` of a type the rules read: the type followed by its digits."""
    kind = pl.select(component_type(pl.lit(component))).item()
    if kind == component or kind not in ALL_TYPES:
        raise AbnormalWindowFileError(
            f"{where}: component {component!r}. Expected a cmdb_id of a type of the rule "
            f"table, {list(ALL_TYPES)} followed by digits, e.g. IG02"
        )


def _aware(value: Any, key: str, where: str) -> datetime:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise AbnormalWindowFileError(
            f"{where}: {key} {value!r}. Expected a time with its offset, "
            "e.g. 2021-03-05T03:54:00+08:00"  # pragma: no mutate - error wording
        )
    return value
