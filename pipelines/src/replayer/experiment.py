"""An experiment: one configuration under test, a TOML file under `experiments/` in git.

The experiment's name is the file's stem. Its configuration is the parsed file plus that
name, written as canonical JSON (sorted keys, no spaces, UTF-8): the experiment id is the
first 16 hex digits of its SHA-256. A comment or a layout change keeps the id; a changed
value or a renamed file makes a new experiment. The services receive the same JSON in the
start-of-replay message, so any of them can recompute the id.

Since the whole configuration reaches the services, an experiment holds no replay window: a
scenario's bounds come from the labels (`.claude/decisions/evaluation.md`, 2026-11-30), so a
window or a scenario written in the file would tell a detector where the incidents are. The
loader refuses, at any depth, a key in `WINDOW_KEYS` (any case) and any TOML date, date-time
or time value: an experiment has no reason to hold an instant. It cannot see a window under
another key name, nor an instant or a scenario name written as a string or a number; a
string pattern was not added, since model names carry dates (`...-2024-08-06`).
"""

import hashlib
import json
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, time
from pathlib import Path
from typing import Any

SUFFIX = ".toml"
NAME_KEY = "name"
ID_HEX_DIGITS = 16
# The keys that would name a replay's window or scenario: the replayer's arguments, never the
# experiment's.
WINDOW_KEYS = frozenset({"scenario", "window", "window_start", "window_end"})


class ExperimentFileError(ValueError):
    """The experiment file cannot define an experiment."""


@dataclass(frozen=True)
class Experiment:
    name: str
    config: dict[str, Any]
    config_json: str  # canonical: the bytes the id is derived from
    experiment_id: str


def canonical_json(config: dict[str, Any]) -> str:
    return json.dumps(
        config,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,  # pragma: no mutate - None is falsy too: the same output
        # NaN and Infinity are not JSON: Postgres jsonb and the services would refuse them.
        allow_nan=False,  # pragma: no mutate - None is falsy too: the same refusal
    )


def load_experiment(path: Path) -> Experiment:
    if path.suffix != SUFFIX:
        raise ExperimentFileError(f"Experiment file {path}: expected a {SUFFIX} file")
    try:
        text = path.read_text(
            encoding="utf-8",  # pragma: no mutate - equal to the default here
        )
        parsed = tomllib.loads(text)
    except FileNotFoundError as error:
        raise ExperimentFileError(f"Experiment file {path} does not exist") from error
    except tomllib.TOMLDecodeError as error:
        raise ExperimentFileError(f"Experiment file {path} is not valid TOML: {error}") from error
    if NAME_KEY in parsed:
        raise ExperimentFileError(
            f"Experiment file {path} sets '{NAME_KEY}': the name is the file name "
            f"('{path.stem}'). Remove the key"
        )
    _require_no_window(path, parsed)
    config = {NAME_KEY: path.stem, **parsed}
    try:
        config_json = canonical_json(config)
    except ValueError as error:  # a nan or an inf; a date was refused above
        raise ExperimentFileError(
            f"Experiment file {path}: {error}. Expected JSON values only "
            "(no nan or inf)"  # pragma: no mutate - error wording
        ) from error
    digest = hashlib.sha256(config_json.encode()).hexdigest()
    return Experiment(path.stem, config, config_json, digest[:ID_HEX_DIGITS])


def _require_no_window(path: Path, parsed: dict[str, Any]) -> None:
    found = list(_window_like(parsed))
    if found:
        raise ExperimentFileError(
            f"Experiment file {path}: {'; '.join(found)}. An experiment holds no window, "
            "scenario or instant: its whole configuration reaches the services in the "
            "start-of-replay message, and a scenario's bounds come from the labels. Give the "
            "window to the replayer "  # pragma: no mutate - error wording
            "(--scenario, or --start and --end)"  # pragma: no mutate - error wording
        )


def _window_like(value: object, at: str = "") -> Iterator[str]:
    """One line per key in `WINDOW_KEYS` and per TOML instant inside `value`, by key path."""
    if isinstance(value, dict):
        for key, item in value.items():
            where = f"{at}.{key}" if at else key
            if key.lower() in WINDOW_KEYS:
                yield f"key '{where}' names a replay window or scenario"
            yield from _window_like(item, where)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _window_like(item, f"{at}[{index}]")
    elif isinstance(value, date | time):  # a datetime is a date
        yield f"'{at}' is a TOML {type(value).__name__} ({value})"
