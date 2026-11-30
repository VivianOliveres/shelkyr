"""The catalogue of replay scenarios: a TOML file in git (`CATALOGUE_FILE`), written by
`just scenarios` (`scoring.build_catalogue`) and read to replay one (`just replay <experiment>
--scenario <name>`).

It holds windows and counts only. This module reads the file, never the labels, so the
replayer's entry point can resolve a scenario without reaching them; an integration test
holds that the committed file equals what the labels give.
"""

import tomllib
from datetime import date, datetime
from pathlib import Path

from scoring.detection import WINDOW_AFTER_T0, WINDOW_BEFORE_T0
from scoring.scenarios import (
    SCENARIO_GAP,
    SCENARIO_LEAD,
    SCENARIO_TAIL,
    Scenario,
    ScenarioKind,
)
from storage.paths import partition_timezone

CATALOGUE_FILE = Path("scenarios") / "bank.toml"  # from the repository root
_FIELDS = (
    "name",
    "kind",
    "day",
    "start",
    "end",
    "expected_incidents",
    "lead_shortened",
)


class CatalogueError(ValueError):
    """The catalogue file is missing, malformed, or has no such scenario."""


def catalogue_path() -> Path:
    """The catalogue in the repository holding this module: the first parent with a
    justfile (the module may run from a copy of `src/`, as the mutation tool makes)."""
    here = Path(__file__).resolve()
    root = next((parent for parent in here.parents if (parent / "justfile").is_file()), None)
    if root is None:
        raise CatalogueError(f"No repository root (a justfile) above {here}")
    return root / CATALOGUE_FILE


def render(scenarios: list[Scenario]) -> str:
    """The catalogue file's text, in the order given. Times at the dataset's UTC+8 wall time."""
    minutes = {
        name: int(value.total_seconds() // 60)
        for name, value in {
            "gap": SCENARIO_GAP,
            "lead": SCENARIO_LEAD,
            "tail": SCENARIO_TAIL,
            "before": WINDOW_BEFORE_T0,
            "after": WINDOW_AFTER_T0,
        }.items()
    }
    header = [
        "# Replay scenarios of the Bank dataset (.claude/decisions/evaluation.md, 2026-11-30).",
        "# Written by `just scenarios` from the labels: do not edit by hand. "  # pragma: no mutate
        "Times are UTC+8.",  # pragma: no mutate - header wording
        f"# Incidents at most {minutes['gap']} min apart share a scenario; lead "
        f"{minutes['lead']} min, tail {minutes['tail']} min; detection window "
        f"[t0 - {minutes['before']} min, t0 + {minutes['after']} min].",
    ]
    return "\n".join(header + [_render_one(scenario) for scenario in scenarios]) + "\n"


def read_catalogue(path: Path) -> dict[str, Scenario]:
    """Every scenario of the file, by name. Raises `CatalogueError` on a malformed file."""
    try:
        # Explicit: the default is the locale encoding, UTF-8 on this machine only.
        text = path.read_text(encoding="utf-8")  # pragma: no mutate - equal to the default here
        document = tomllib.loads(text)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise CatalogueError(f"Cannot read the scenario catalogue {path}: {error}") from error
    scenarios = [_scenario(entry, path) for entry in document.get("scenario", [])]
    names = [scenario.name for scenario in scenarios]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise CatalogueError(f"{path}: scenario name(s) {repeated} repeated. Expected unique names")
    return {scenario.name: scenario for scenario in scenarios}


def find_scenario(name: str, path: Path) -> Scenario:
    """The scenario `name` of the catalogue at `path`."""
    scenarios = read_catalogue(path)
    if name not in scenarios:
        day = name[:10]
        same_day = sorted(known for known in scenarios if known.startswith(day))
        raise CatalogueError(
            f"No scenario '{name}' in {path}. Expected a name such as "
            f"{same_day or sorted(scenarios)[:3]}"
        )
    return scenarios[name]


def _render_one(scenario: Scenario) -> str:
    zone = partition_timezone()
    return "\n".join(
        [
            "",
            "[[scenario]]",
            f'name = "{scenario.name}"',
            f'kind = "{scenario.kind.value}"',
            f"day = {scenario.day.isoformat()}",
            f"start = {scenario.start.astimezone(zone).isoformat()}",
            f"end = {scenario.end.astimezone(zone).isoformat()}",
            f"expected_incidents = {scenario.expected_incidents}",
            f"lead_shortened = {str(scenario.lead_shortened).lower()}",
        ]
    )


def _scenario(entry: dict, path: Path) -> Scenario:
    if sorted(entry) != sorted(_FIELDS):
        raise CatalogueError(
            f"{path}: scenario {entry} has fields {sorted(entry)}, expected {_FIELDS}"
        )
    kinds = {
        "name": str,
        "kind": str,
        "day": date,
        "start": datetime,
        "end": datetime,
        "expected_incidents": int,
        "lead_shortened": bool,
    }
    wrong = [field for field, kind in kinds.items() if type(entry[field]) is not kind]
    naive = [
        field for field in ("start", "end") if field not in wrong and entry[field].tzinfo is None
    ]
    if wrong or naive:
        raise CatalogueError(
            f"{path}: scenario {entry.get('name')}: field(s) {wrong + naive} malformed. "
            "Expected a string name and kind, a date day, "  # pragma: no mutate - error wording
            "offset datetimes start and end, "  # pragma: no mutate - error wording
            "an integer expected_incidents "  # pragma: no mutate - error wording
            "and a boolean lead_shortened"  # pragma: no mutate - error wording
        )
    try:
        kind = ScenarioKind(entry["kind"])
    except ValueError as error:
        raise CatalogueError(
            f"{path}: scenario {entry['name']} has kind '{entry['kind']}', expected one of "
            f"{[k.value for k in ScenarioKind]}"
        ) from error
    return Scenario(
        name=entry["name"],
        kind=kind,
        day=entry["day"],
        start=entry["start"],
        end=entry["end"],
        expected_incidents=entry["expected_incidents"],
        lead_shortened=entry["lead_shortened"],
    )
