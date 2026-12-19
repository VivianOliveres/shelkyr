"""Parameter coherence: code that MEASURES production resolves production parameters, never copies.

An audit, a benchmark or an evaluation that restates a threshold, a checkpoint name, a
prompt version or a list of active segments is right the day it is written and wrong, with
no failure, the day production changes. For every registered binding this file asserts:

1. the production symbol exists;
2. each measuring module imports it from the production module (anywhere in the file, so
   an import inside a function counts);
3. a measuring module that exposes the name exposes the SAME object as production;
4. no measuring module assigns that name itself, nor a container literal equal to the
   production value (a copy under another name).

Register every new production parameter and every new measuring module in `REGISTRY`, in
the commit that adds it. Not covered: a value STORED earlier (with a dataset or a report).
That case needs a run-time check in the measuring code, which recomputes from the live
parameter and aborts on disagreement.
"""

import ast
import importlib
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

# Below this size a literal collides with unrelated values, so only names are compared.
_MIN_COPY_SIZE = 2


@dataclass(frozen=True)
class ParameterBinding:
    name: str  # what the parameter is, for the failure message
    production_module: str  # dotted module that OWNS the parameter
    symbol: str  # its name in that module
    measuring_modules: tuple[str, ...]  # dotted modules that must import it


# One ParameterBinding per production parameter.
_WINDOW_READERS = (
    "scoring.labels",
    "scoring.scenarios",
    "scoring.catalogue",
    "scoring.visibility",
    # The exclusion windows of the unlabelled episodes: the same margins around a failure.
    "scoring.episode_cases",
    # The fit of the rule levels: the normal period is outside these windows; it logs them.
    "steps.fit_rule_levels",
)
REGISTRY: tuple[ParameterBinding, ...] = (
    # The detection window: the label reader reads the days it reaches around a replay, the
    # scenarios are checked against it, the catalogue states it in its header, the train-day
    # profile tests a deviation inside it.
    ParameterBinding(
        "detection window before t0", "scoring.detection", "WINDOW_BEFORE_T0", _WINDOW_READERS
    ),
    ParameterBinding(
        "detection window after t0", "scoring.detection", "WINDOW_AFTER_T0", _WINDOW_READERS
    ),
    # NAB's false positive weight: the report of the calibration prints the stored value.
    ParameterBinding(
        "NAB false positive weight", "scoring.detection", "NAB_A_FP", ("scoring.calibrate_nab",)
    ),
    # The explainer's scoring: the command shows top-1 and top-k, and offers the three waits.
    ParameterBinding(
        "root-cause top-k", "scoring.root_cause", "TOP_K", ("scoring.explainer_result",)
    ),
    ParameterBinding(
        "explainer waits", "scoring.supplied_trigger", "WAITS", ("scoring.explainer_result",)
    ),
    # An explanation is checked against the candidates one incident may have, before scoring.
    ParameterBinding(
        "root-cause candidates", "scoring.root_cause", "CANDIDATES", ("scoring.supplied_trigger",)
    ),
    # The end-to-end stage scores the detections of the detector the rules explainer reads.
    ParameterBinding(
        "frozen detector", "explainer.rules", "DETECTOR_EXPERIMENT", ("scoring.explainer_result",)
    ),
    # The scenario parameters: the catalogue states them in its header.
    *(
        ParameterBinding(
            f"scenario {symbol.lower()}", "scoring.scenarios", symbol, ("scoring.catalogue",)
        )
        for symbol in ("SCENARIO_GAP", "SCENARIO_LEAD", "SCENARIO_TAIL")
    ),
)


def _tree(module: str) -> ast.Module:
    spec = importlib.util.find_spec(module)
    assert spec is not None and spec.origin, f"registered module {module} not found"
    return ast.parse(Path(spec.origin).read_text())


def _imports_symbol(tree: ast.Module, binding: ParameterBinding) -> bool:
    parent, _, leaf = binding.production_module.rpartition(".")
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names = {alias.name for alias in node.names}
            if node.module == binding.production_module and binding.symbol in names:
                return True
            # `from package import module` resolves the attribute at call time: also live.
            if parent and node.module == parent and leaf in names:
                return True
        if isinstance(node, ast.Import):
            if binding.production_module in {alias.name for alias in node.names}:
                return True
    return False


def _normalised(value: object) -> object:
    if isinstance(value, dict):
        return ("mapping", sorted(map(repr, value.items())))
    if isinstance(value, list | tuple | set | frozenset):
        return ("collection", sorted(map(repr, value)))
    return ("scalar", repr(value))


def _is_copy(expression: ast.expr | None, production_value: object) -> bool:
    try:
        value = ast.literal_eval(expression) if expression is not None else None
    except (ValueError, SyntaxError, TypeError):
        return False  # a derived expression is the correct pattern
    if not isinstance(value, dict | list | tuple | set | frozenset):
        return False
    return len(value) >= _MIN_COPY_SIZE and _normalised(value) == _normalised(production_value)


def _assignment_offences(tree: ast.Module, binding: ParameterBinding, value: object) -> list[str]:
    offences = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign | ast.AnnAssign):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        names = [target.id for target in targets if isinstance(target, ast.Name)]
        if binding.symbol in names:
            offences.append(f"line {node.lineno} assigns its own {binding.symbol}")
        elif names and _is_copy(node.value, value):
            offences.append(f"line {node.lineno} {names[0]} restates the value")
    return offences


def find_violations(binding: ParameterBinding) -> list[str]:
    """Every way the measuring modules of `binding` fail to resolve the production symbol."""
    production = importlib.import_module(binding.production_module)
    if not hasattr(production, binding.symbol):
        return [f"{binding.production_module}.{binding.symbol} does not exist"]
    value = getattr(production, binding.symbol)
    violations = []
    for module in binding.measuring_modules:
        tree = _tree(module)
        offences = _assignment_offences(tree, binding, value)
        if not _imports_symbol(tree, binding):
            offences.append(f"does not import it from {binding.production_module}")
        exposed = getattr(importlib.import_module(module), binding.symbol, value)
        if exposed is not value:
            offences.append("exposes a different object under that name")
        violations += [f"{module} ({binding.name}): {offence}" for offence in offences]
    return violations


def test_registered_measuring_modules_resolve_production_parameters():
    violations = [violation for binding in REGISTRY for violation in find_violations(binding)]

    assert not violations, "Import the production symbol instead:\n" + "\n".join(violations)


# ------------------------------------------------------------------ the mechanism, on an example

PRODUCTION_SOURCE = 'ACTIVE_SEGMENTS = ("alpha", "beta")\nDECISION_THRESHOLD = 0.5\n'


@pytest.fixture
def write_module(tmp_path, monkeypatch):
    """Write an importable module; the production example is always present."""
    monkeypatch.syspath_prepend(str(tmp_path))
    written = []

    def write(name: str, source: str) -> str:
        (tmp_path / f"{name}.py").write_text(source)
        written.append(name)
        return name

    write("example_production_step", PRODUCTION_SOURCE)
    yield write
    for name in written:
        sys.modules.pop(name, None)


def _binding(symbol: str, measuring_module: str) -> ParameterBinding:
    return ParameterBinding(symbol.lower(), "example_production_step", symbol, (measuring_module,))


def test_find_violations_with_module_importing_the_symbol_returns_none(write_module):
    module = write_module(
        "example_evaluation",
        "from example_production_step import ACTIVE_SEGMENTS\n"
        "def segments():\n    return sorted(ACTIVE_SEGMENTS)\n",
    )

    assert find_violations(_binding("ACTIVE_SEGMENTS", module)) == []


def test_find_violations_with_import_inside_function_returns_none(write_module):
    module = write_module(
        "example_lazy_evaluation",
        "def threshold():\n"
        "    from example_production_step import DECISION_THRESHOLD\n"
        "    return DECISION_THRESHOLD\n",
    )

    assert find_violations(_binding("DECISION_THRESHOLD", module)) == []


def test_find_violations_with_module_import_and_attribute_access_returns_none(write_module):
    module = write_module(
        "example_attribute_evaluation",
        "import example_production_step\n"
        "def threshold():\n    return example_production_step.DECISION_THRESHOLD\n",
    )

    assert find_violations(_binding("DECISION_THRESHOLD", module)) == []


def test_find_violations_with_derived_value_returns_none(write_module):
    module = write_module(
        "example_derived_evaluation",
        "from example_production_step import ACTIVE_SEGMENTS\n"
        "SEGMENT_SET = frozenset(ACTIVE_SEGMENTS)\n",
    )

    assert find_violations(_binding("ACTIVE_SEGMENTS", module)) == []


def test_find_violations_with_planted_copy_under_same_name_reports_it(write_module):
    module = write_module("example_copy_audit", 'ACTIVE_SEGMENTS = ("alpha", "beta")\n')

    violations = find_violations(_binding("ACTIVE_SEGMENTS", module))

    assert any("assigns its own ACTIVE_SEGMENTS" in violation for violation in violations)
    assert any("does not import it" in violation for violation in violations)


def test_find_violations_with_planted_scalar_copy_reports_it(write_module):
    module = write_module("example_scalar_audit", "DECISION_THRESHOLD = 0.5\n")

    violations = find_violations(_binding("DECISION_THRESHOLD", module))

    assert any("assigns its own DECISION_THRESHOLD" in violation for violation in violations)


def test_find_violations_with_copy_under_another_name_reports_it(write_module):
    module = write_module(
        "example_renamed_audit",
        "from example_production_step import ACTIVE_SEGMENTS\n"
        'SEGMENTS_TO_REPORT = ["beta", "alpha"]\n',
    )

    violations = find_violations(_binding("ACTIVE_SEGMENTS", module))

    assert violations == [
        "example_renamed_audit (active_segments): line 2 SEGMENTS_TO_REPORT restates the value"
    ]


def test_find_violations_with_symbol_imported_from_another_module_reports_it(write_module):
    write_module("example_stale_constants", 'ACTIVE_SEGMENTS = ("alpha", "beta")\n')
    module = write_module(
        "example_indirect_audit", "from example_stale_constants import ACTIVE_SEGMENTS\n"
    )

    violations = find_violations(_binding("ACTIVE_SEGMENTS", module))

    assert any("does not import it" in violation for violation in violations)
    assert any("different object" in violation for violation in violations)


def test_find_violations_with_missing_production_symbol_reports_it(write_module):
    module = write_module("example_orphan_audit", "")

    violations = find_violations(_binding("REMOVED_PARAMETER", module))

    assert violations == ["example_production_step.REMOVED_PARAMETER does not exist"]


def test_registry_failure_names_the_module_with_the_copy(write_module, monkeypatch):
    module = write_module("example_registered_audit", 'ACTIVE_SEGMENTS = ("alpha", "beta")\n')
    monkeypatch.setitem(globals(), "REGISTRY", (_binding("ACTIVE_SEGMENTS", module),))

    with pytest.raises(AssertionError, match="example_registered_audit"):
        test_registered_measuring_modules_resolve_production_parameters()
