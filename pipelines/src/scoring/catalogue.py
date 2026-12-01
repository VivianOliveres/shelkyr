"""The catalogue of replay scenarios: a TOML file in git (`CATALOGUE_FILE`), written by
`just scenarios` (`scoring.build_catalogue`) and read to replay one (`just replay <experiment>
--scenario <name>`).

A list of scenarios (`select_scenarios`) names each one, or says `days` for the day
scenarios. Run as a module, it prints the names a list resolves to, one per line, and exits
2 on a name the catalogue does not hold: `just replay-scenarios` checks its whole list so
before the first replay.

    python -m scoring.catalogue days 2021-03-04-02

It holds windows and counts only. This module reads the file, never the labels, so the
replayer's entry point can resolve a scenario without reaching them; an integration test
holds that the committed file equals what the labels give.
"""

import sys
import tomllib
from collections.abc import Sequence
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
# In a list of scenarios, every day scenario of the catalogue (`select_scenarios`).
DAY_SCENARIOS = "days"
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
        raise CatalogueError(
            f"No scenario '{name}' in {path}. Expected a name such as {_examples(name, scenarios)}"
        )
    return scenarios[name]


def _examples(name: str, scenarios: dict[str, Scenario]) -> list[str]:
    """The scenarios of the day `name` starts with, or the first three of the catalogue."""
    same_day = sorted(known for known in scenarios if known.startswith(name[:10]))
    return same_day or sorted(scenarios)[:3]


def select_scenarios(tokens: Sequence[str], scenarios: dict[str, Scenario]) -> list[Scenario]:
    """The scenarios a list names, in its order: each token a scenario name, or
    `DAY_SCENARIOS` for every day scenario of the catalogue, by day. Raises `CatalogueError`
    for an empty list, an unknown name, or a scenario named twice."""
    if not tokens:
        raise CatalogueError(
            f"No scenario given. Expected scenario names, or '{DAY_SCENARIOS}' for every day "
            "scenario"  # pragma: no mutate - error wording
        )
    selected: list[Scenario] = []
    for token in tokens:
        if token == DAY_SCENARIOS:
            days = [s for s in scenarios.values() if s.kind is ScenarioKind.DAY]
            selected.extend(sorted(days, key=lambda scenario: scenario.day))
        elif token in scenarios:
            selected.append(scenarios[token])
        else:
            raise CatalogueError(
                f"No scenario '{token}' in the catalogue. Expected a name such as "
                f"{_examples(token, scenarios)}, or '{DAY_SCENARIOS}'"
            )
    names = [scenario.name for scenario in selected]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise CatalogueError(f"Scenario(s) {repeated} named twice. Expected each scenario once")
    return selected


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


def main(argv: list[str] | None = None) -> int:
    """Print the names `argv` resolves to (`select_scenarios`), one per line: the command's
    output, read by a recipe. Exit 2, the message on stderr, on a list the catalogue refuses."""
    tokens = sys.argv[1:] if argv is None else argv
    try:
        selected = select_scenarios(tokens, read_catalogue(catalogue_path()))
    except CatalogueError as error:
        sys.stderr.write(f"scoring.catalogue: {error}\n")
        return 2
    sys.stdout.write("".join(f"{scenario.name}\n" for scenario in selected))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
