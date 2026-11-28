"""Labels never enter the stream (`rca-evaluation`, rule 2): the replayer never reaches them.

The import graph of the `replayer` package is walked through every project module it
imports, at any depth. No module of it may name the labels: the labels dataset, the raw
label files, or the step that reads them. The registry modules (`storage.datasets`,
`storage.paths`) are allowed: they declare every dataset and path and read nothing. What
the publisher actually reads is held by `test_window_counts_never_read_the_labels`.
"""

import ast
import importlib.util
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src"
REGISTRY_MODULES = frozenset({"storage.datasets", "storage.paths"})
LABEL_MODULES = frozenset({"steps.normalize_bank"})  # reads record.csv into the labels dataset
LABEL_NAMES = frozenset({"LABELS", "RAW_BANK_RECORD"})
LABEL_TEXT = ("bronze_labels_bank_incident", "labels/Bank", "record.csv", "query.csv")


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


def project_closure(roots: list[str], root: Path = SRC) -> dict[str, Path]:
    """Every project module reachable by import from `roots`, with its file."""
    found: dict[str, Path] = {}
    pending = list(roots)
    while pending:
        module = pending.pop()
        path = _source(module, root)
        if module in found or path is None:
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


def replayer_modules() -> list[str]:
    return sorted(
        ".".join(path.relative_to(SRC).with_suffix("").parts).removesuffix(".__init__")
        for path in (SRC / "replayer").rglob("*.py")
    )


def test_replayer_import_graph_never_reaches_the_labels():
    closure = project_closure(replayer_modules())

    assert {"replayer.publish", "replayer.replay", "storage.s3_client"} <= closure.keys()
    assert label_references(closure) == []


def test_replayer_modules_found_are_every_file_of_the_package():
    assert "replayer.__main__" in replayer_modules()
    assert "replayer" in replayer_modules()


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
        for name in ("steps", "storage"):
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


def test_closure_of_a_module_found_by_importlib_matches_the_file():
    assert importlib.util.find_spec("replayer.publish").origin == str(
        project_closure(["replayer.publish"])["replayer.publish"]
    )
