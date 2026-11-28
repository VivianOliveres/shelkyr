"""An experiment: one configuration under test, a TOML file under `experiments/` in git.

The experiment's name is the file's stem. Its configuration is the parsed file plus that
name, written as canonical JSON (sorted keys, no spaces, UTF-8): the experiment id is the
first 16 hex digits of its SHA-256. A comment or a layout change keeps the id; a changed
value or a renamed file makes a new experiment. The services receive the same JSON in the
start-of-replay message, so any of them can recompute the id.
"""

import hashlib
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SUFFIX = ".toml"
NAME_KEY = "name"
ID_HEX_DIGITS = 16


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
    config = {NAME_KEY: path.stem, **parsed}
    try:
        config_json = canonical_json(config)
    except (TypeError, ValueError) as error:  # a date; a nan or an inf
        raise ExperimentFileError(
            f"Experiment file {path}: {error}. Expected JSON values only "
            "(no TOML date or time, no nan or inf)"  # pragma: no mutate - error wording
        ) from error
    digest = hashlib.sha256(config_json.encode()).hexdigest()
    return Experiment(path.stem, config, config_json, digest[:ID_HEX_DIGITS])
