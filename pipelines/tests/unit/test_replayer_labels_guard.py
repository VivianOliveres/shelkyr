"""Labels never enter the stream (`rca-evaluation`, rule 2): the publishing code never
reaches them.

The import graph of the `replayer` package is walked through every project module it
imports, at any depth. No module of it may name the labels: the labels dataset, the raw
label files, or the step that reads them. The registry modules (`storage.datasets`,
`storage.paths`) are allowed: they declare every dataset and path and read nothing. What
the publisher actually reads is held by `test_window_counts_never_read_the_labels`.

The walk counts an import under `TYPE_CHECKING` as reached: it only over-approximates what
runs. What the publishing code loads at run time is held separately (no scoring module).

The replayer also scores (step 6), which reads the labels. One module of the package may
reach them, the entry point `replayer.__main__`, which binds the scoring into the stack, and
only through the label reader `scoring.labels`: without it, its graph is clean too.

The exclusions of the unlabelled failures (`scenarios/bank-exclusions.toml`) are scoring-side
truth like the labels, held the same way: only through their reader `scoring.exclusions`.

An explainer (the `explainer` package) is held the same way: its graph reaches neither the
labels nor the exclusions, nor the stages that join the triggers back to their incidents, nor
the fit-only abnormal windows. The step that fits the rules explainer's calibration
(`steps.fit_family_calibration`) picks its control times out of the normal period, so it reads
the labels, the exclusions and the abnormal windows, through their readers only.

What a detector reads offline is held the same way: the step that fits a normal state
(`steps.fit_series_spread`) reaches neither the labels nor the exclusions. The step that fits
the rule levels (`steps.fit_rule_levels`) fits them on the normal period, so it reads both,
through their readers only; the rule definitions it shares with the detector's parity fixture
(`ml.rule_features`) reach neither.

The fit-only list of abnormal windows (`scenarios/bank-fit-abnormal.toml`) is the reverse: the
fit of the rule levels reads it, through its reader `ml.abnormal_windows` only, and no module
of the scoring or of the replayer (its entry point included) reaches the reader or names the
file, so a detection inside such a window stays a false positive.
"""

import ast
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src"
REGISTRY_MODULES = frozenset({"storage.datasets", "storage.paths"})
LABEL_MODULES = frozenset({"steps.normalize_bank"})  # reads record.csv into the labels dataset
LABEL_NAMES = frozenset({"LABELS", "RAW_BANK_RECORD"})
LABEL_TEXT = (
    "bronze_labels_bank_incident",
    "labels/Bank",
    "record.csv",
    "query.csv",
    "bank-exclusions",  # the exclusion file, scoring-side like the labels
)
ENTRY_POINT = "replayer.__main__"  # binds the scoring: the one module allowed to reach the reader
LABEL_READER = "scoring.labels"
EXCLUSION_READER = "scoring.exclusions"
READERS = frozenset({LABEL_READER, EXCLUSION_READER})
FIT_ONLY_READER = "ml.abnormal_windows"
FIT_ONLY_TEXT = "bank-fit-abnormal"


def _source(module: str, root: Path) -> Path | None:
    """The file of a project module; None for a third-party or standard one."""
    base = root / Path(*module.split("."))
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.exists():
            return candidate
    return None


def _imported(tree: ast.Module, module: str, is_package: bool) -> set[str]:
    """Modules an import may load: `from a import b` loads `a`, and `a.b` if it is a module."""
    package = module if is_package else module.rpartition(".")[0]
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = importlib.util.resolve_name("." * node.level + (node.module or ""), package)
            names.add(base)
            names |= {f"{base}.{alias.name}" for alias in node.names}
    return names


def project_closure(
    roots: list[str], root: Path = SRC, excluded: frozenset[str] = frozenset()
) -> dict[str, Path]:
    """Every project module reachable by import from `roots` without passing through an
    `excluded` one, with its file."""
    found: dict[str, Path] = {}
    pending = list(roots)
    while pending:
        module = pending.pop()
        path = _source(module, root)
        if module in found or module in excluded or path is None:
            continue
        found[module] = path
        tree = ast.parse(path.read_text(encoding="utf-8"))
        pending += sorted(_imported(tree, module, path.name == "__init__.py"))
    return found


def label_references(modules: dict[str, Path]) -> list[str]:
    problems = [f"{module} is imported" for module in sorted(LABEL_MODULES & modules.keys())]
    for module, path in sorted(modules.items()):
        if module in REGISTRY_MODULES:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            name = node.id if isinstance(node, ast.Name) else getattr(node, "attr", None)
            if isinstance(node, ast.alias):  # the imported name, whatever it is bound to
                name = node.name.rpartition(".")[2]
            if name in LABEL_NAMES:
                problems.append(f"{module}:{node.lineno} names {name}")
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                hits = [text for text in LABEL_TEXT if text in node.value]
                problems += [f"{module}:{node.lineno} names '{text}'" for text in hits]
    return problems


def fit_only_references(modules: dict[str, Path]) -> list[str]:
    """The modules of `modules` that are the abnormal window reader or name its file."""
    problems = [f"{FIT_ONLY_READER} is imported" for _ in {FIT_ONLY_READER} & modules.keys()]
    for module, path in sorted(modules.items()):
        constants = (
            node
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        )
        problems += [
            f"{module}:{node.lineno} names '{FIT_ONLY_TEXT}'"
            for node in constants
            if FIT_ONLY_TEXT in node.value
        ]
    return problems


def package_modules(package: str, root: Path = SRC) -> list[str]:
    return sorted(
        ".".join(path.relative_to(root).with_suffix("").parts).removesuffix(".__init__")
        for path in (root / package).rglob("*.py")
    )


def replayer_modules() -> list[str]:
    return package_modules("replayer")


def publishing_modules() -> list[str]:
    return [module for module in replayer_modules() if module != ENTRY_POINT]


def test_replayer_import_graph_never_reaches_the_labels():
    closure = project_closure(publishing_modules())

    assert {"replayer.publish", "replayer.replay", "storage.s3_client"} <= closure.keys()
    assert "scoring.detection" in closure  # the pure core of the score: it reads nothing
    assert EXCLUSION_READER not in closure
    assert label_references(closure) == []


def test_replayer_replay_loads_no_scoring_module_at_run_time():
    # The graph above counts a type-only import as reached, so it stays conservative; at run
    # time the publishing code loads neither the score nor its numeric dependencies.
    probe = (
        "import sys, replayer.replay; "
        "print(sorted(m for m in sys.modules if m.split('.')[0] in {'scoring', 'sklearn'} "
        "or m == 'ml.evaluation'))"
    )
    loaded = subprocess.run(
        [sys.executable, "-c", probe], cwd=SRC, capture_output=True, text=True, check=True
    )

    assert loaded.stdout.strip() == "[]"


def test_replayer_entry_point_reaches_the_labels_only_through_the_label_reader():
    with_reader = project_closure([ENTRY_POINT])
    without_reader = project_closure([ENTRY_POINT], excluded=READERS)

    # The entry point does reach the labels and the exclusions: the check below is not vacuous.
    references = " ".join(label_references(with_reader))
    assert f"{LABEL_READER}:" in references
    assert f"{EXCLUSION_READER}:" in references
    assert "scoring.replay_run" in without_reader
    # The scenario catalogue is read without the labels: it holds windows and counts only.
    assert "scoring.catalogue" in without_reader
    assert label_references(without_reader) == []


def test_normal_state_fit_import_graph_never_reaches_the_labels():
    closure = project_closure(["steps.fit_series_spread"])

    # The bronze reader and the train-day guard are reached: the walk is not vacuous.
    assert {"storage.s3_client", "scoring.day_roles"} <= closure.keys()
    assert not READERS & closure.keys()
    assert label_references(closure) == []


def test_rule_level_fit_reaches_the_labels_only_through_their_readers():
    with_readers = project_closure(["steps.fit_rule_levels"])
    without_readers = project_closure(["steps.fit_rule_levels"], excluded=READERS)

    references = " ".join(label_references(with_readers))
    assert f"{LABEL_READER}:" in references
    assert f"{EXCLUSION_READER}:" in references
    assert {"ml.rule_features", "storage.s3_client"} <= without_readers.keys()
    assert label_references(without_readers) == []


def test_scoring_and_replayer_never_reach_the_fit_only_abnormal_windows():
    closure = project_closure(package_modules("scoring") + replayer_modules())

    # Every scoring module and the replayer's entry point are walked: the check is not vacuous.
    assert {"scoring.detection", "scoring.exclusions", ENTRY_POINT} <= closure.keys()
    assert fit_only_references(closure) == []


def test_rule_level_fit_reaches_the_abnormal_windows_only_through_their_reader():
    with_reader = project_closure(["steps.fit_rule_levels"])
    without_reader = project_closure(
        ["steps.fit_rule_levels"], excluded=frozenset({FIT_ONLY_READER})
    )

    assert f"{FIT_ONLY_READER} is imported" in fit_only_references(with_reader)
    assert any(f"{FIT_ONLY_READER}:" in found for found in fit_only_references(with_reader))
    assert "ml.rule_features" in without_reader
    assert fit_only_references(without_reader) == []


def test_fit_only_references_with_the_reader_imported_two_levels_down_report_it(planted):
    closure = planted(helper="from ml import abnormal_windows\n")

    assert f"{FIT_ONLY_READER} is imported" in fit_only_references(closure)


def test_fit_only_references_with_the_file_named_report_it(planted):
    closure = planted(helper='PATH = "scenarios/bank-fit-abnormal.toml"\n')

    assert fit_only_references(closure) == ["replayer.helper:1 names 'bank-fit-abnormal'"]


def test_explainer_import_graph_never_reaches_the_labels():
    # An explainer is a component under test: what it is fitted on arrives as values.
    closure = project_closure(package_modules("explainer"))

    # The closed lists, the candidate type and every module of the rules explainer, its
    # evidence reader first, are reached: the walk is not vacuous.
    explainer = {"explainer.rules", "explainer.telemetry", "explainer.families"}
    assert {"explainer.constant", "scoring.root_cause", *explainer} <= closure.keys()
    assert {"explainer.calibration", "ml.rule_features", "storage.s3_client"} <= closure.keys()
    model = {"explainer.evidence", "explainer.llm", "explainer.llm_prompt", "explainer.llm_answer"}
    assert {"llm.client", *model} <= closure.keys()
    assert not READERS & closure.keys()
    # Neither stage that joins a trigger back to its incident: the t0 one nor the detections'.
    assert {"scoring.supplied_trigger", "scoring.end_to_end"}.isdisjoint(closure)
    assert label_references(closure) == []
    assert fit_only_references(closure) == []


def test_family_calibration_fit_reaches_the_labels_and_abnormal_windows_only_through_readers():
    with_readers = project_closure(["steps.fit_family_calibration"])
    without_readers = project_closure(
        ["steps.fit_family_calibration"], excluded=READERS | {FIT_ONLY_READER}
    )

    references = " ".join(label_references(with_readers))
    assert f"{LABEL_READER}:" in references
    assert f"{EXCLUSION_READER}:" in references
    assert f"{FIT_ONLY_READER} is imported" in fit_only_references(with_readers)
    assert {"explainer.families", "explainer.telemetry"} <= without_readers.keys()
    assert label_references(without_readers) == []
    assert fit_only_references(without_readers) == []


def test_rule_features_import_graph_never_reaches_the_labels():
    closure = project_closure(["ml.rule_features"])

    assert "ml.rule_features" in closure
    assert not READERS & closure.keys()
    assert label_references(closure) == []


def test_replayer_modules_found_are_every_file_of_the_package():
    assert "replayer.__main__" in replayer_modules()
    assert "replayer" in replayer_modules()


def test_publishing_modules_are_every_module_of_the_package_but_the_entry_point():
    assert set(replayer_modules()) - set(publishing_modules()) == {ENTRY_POINT}


def test_every_published_dataset_is_under_the_replayed_prefix_and_the_labels_are_not():
    from replayer.contract import SIGNALS
    from storage.datasets import get_spec

    assert all(get_spec(d).root.startswith("Bank/") for d in SIGNALS.values())
    assert not get_spec("bronze_labels_bank_incident").root.startswith("Bank/")


@pytest.fixture
def planted(tmp_path, monkeypatch):
    """A source tree whose `replayer.publish` imports a planted `replayer.helper`."""

    def plant(**modules: str) -> dict[str, Path]:
        package = tmp_path / "replayer"
        package.mkdir()
        (package / "__init__.py").write_text("")
        (package / "publish.py").write_text("from replayer import helper\n")
        for name, source in modules.items():
            (package / f"{name}.py").write_text(source)
        for name in ("ml", "steps", "storage"):
            (tmp_path / name).symlink_to(SRC / name)
        return project_closure(["replayer.publish"], root=tmp_path)

    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    return plant


def test_label_references_with_the_label_step_imported_two_levels_down_reports_it(planted):
    closure = planted(helper="from steps import normalize_bank\n")

    assert "steps.normalize_bank is imported" in label_references(closure)


def test_label_references_with_the_labels_dataset_named_reports_it(planted):
    closure = planted(helper='DATASET = "bronze_labels_bank_incident"\n')

    assert label_references(closure) == ["replayer.helper:1 names 'bronze_labels_bank_incident'"]


def test_label_references_with_the_raw_record_path_imported_under_another_name_reports_it(
    planted,
):
    closure = planted(helper="from storage.paths import RAW_BANK_RECORD as path\n")

    assert label_references(closure) == ["replayer.helper:1 names RAW_BANK_RECORD"]


def test_label_references_with_a_relative_import_follow_it(planted):
    closure = planted(helper="from . import other\n", other='PREFIX = "labels/Bank/incident"\n')

    assert label_references(closure) == ["replayer.other:1 names 'labels/Bank'"]


def test_project_closure_does_not_walk_through_an_excluded_module(planted, tmp_path):
    planted(helper="from . import other\n", other='PREFIX = "labels/Bank/incident"\n')

    closure = project_closure(
        ["replayer.publish"], root=tmp_path, excluded=frozenset({"replayer.helper"})
    )

    assert {"replayer.helper", "replayer.other"}.isdisjoint(closure)
    assert label_references(closure) == []


def test_closure_of_a_module_found_by_importlib_matches_the_file():
    assert importlib.util.find_spec("replayer.publish").origin == str(
        project_closure(["replayer.publish"])["replayer.publish"]
    )
