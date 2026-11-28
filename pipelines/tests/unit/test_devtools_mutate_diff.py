import subprocess
import sys
from pathlib import Path

from devtools import mutate_diff

SOURCE = """def add(a, b):
    return a + b


class Box:
    def double(self, x):
        return x * 2
"""

SHOWN = """# pkg.calc.x_clamp__mutmut_2: survived
--- src/pkg/calc.py
+++ src/pkg/calc.py
@@ -1,5 +1,5 @@
 def clamp(x, low, high):
     if x < low:
         return low
-    if x >= high:
+    if x > high:
         return high
"""


# `mutmut show` of a mutant that deletes a line: its diff has no `+` line.
SHOWN_DELETION = """# pkg.calc.x_build__mutmut_13: timeout
--- src/pkg/calc.py
+++ src/pkg/calc.py
@@ -4,7 +4,6 @@
     \"\"\"A spec.\"\"\"
     schema = make_schema(source)
     return Spec(
-        name=name,
         layer="bronze",
         root=root,
         schema=schema,
"""

# Below the bound, the import of a small module takes well under a second. Above it, the slow
# fixtures end on their own, so no test leaves a process behind even if the bound is lost.
IMPORT_TIMEOUT_S = 2
SLOW_IMPORT_S = 3 * IMPORT_TIMEOUT_S

# The shape of mutmut's copy of a module: every function goes through mutmut's own trampoline,
# which runs the mutant named by MUTANT_UNDER_TEST. `LIMIT` calls it while the module imports.
# Mutant 1 crashes the import, mutant 2 crashes it only after the bound, mutant 3 imports.
MUTATED_MODULE = f"""
import time
from mutmut.mutation.trampoline import wrap_in_trampoline as _mutmut_mutated, MutantDict
mutants_x_limit__mutmut: MutantDict = {{}}  # type: ignore
@_mutmut_mutated(mutants_x_limit__mutmut)
def limit(n: int) -> int:
    return n + 1
def x_limit__mutmut_orig(n: int) -> int:
    return n + 1
def x_limit__mutmut_1(n: int) -> int:
    return None + 1
def x_limit__mutmut_2(n: int) -> int:
    time.sleep({SLOW_IMPORT_S})
    return None + 1
def x_limit__mutmut_3(n: int) -> int:
    return n + 2

mutants_x_limit__mutmut['_mutmut_orig'] = x_limit__mutmut_orig # type: ignore # mutmut generated
mutants_x_limit__mutmut['x_limit__mutmut_1'] = x_limit__mutmut_1 # type: ignore # mutmut generated
mutants_x_limit__mutmut['x_limit__mutmut_2'] = x_limit__mutmut_2 # type: ignore # mutmut generated
mutants_x_limit__mutmut['x_limit__mutmut_3'] = x_limit__mutmut_3 # type: ignore # mutmut generated


LIMIT = limit(1)
"""

# The same copy, where the original code is the slow one.
SLOW_ORIGINAL_MODULE = (
    f"import os, time\nif not os.environ['MUTANT_UNDER_TEST']:\n    time.sleep({SLOW_IMPORT_S})\n"
    + MUTATED_MODULE
)


def _write_mutants_copy(tmp_path, monkeypatch, code: str = MUTATED_MODULE) -> None:
    (tmp_path / "mutants" / "src" / "pkg").mkdir(parents=True)
    (tmp_path / "mutants" / "src" / "pkg" / "calc.py").write_text(code)
    monkeypatch.chdir(tmp_path)


def _write_module(tmp_path, monkeypatch):
    (tmp_path / "src" / "pkg").mkdir(parents=True)
    (tmp_path / "src" / "pkg" / "calc.py").write_text(SOURCE)
    monkeypatch.chdir(tmp_path)


def test_functions_of_with_function_and_method_gives_mutmut_prefixes(tmp_path, monkeypatch):
    _write_module(tmp_path, monkeypatch)

    found = mutate_diff.functions_of("src/pkg/calc.py")

    assert [(f.mutmut_prefix, f.first_line, f.last_line) for f in found] == [
        ("pkg.calc.x_add", 1, 2),
        ("pkg.calc.xǁBoxǁdouble", 6, 7),
    ]


def test_touched_functions_with_one_changed_line_selects_only_its_function(tmp_path, monkeypatch):
    _write_module(tmp_path, monkeypatch)

    touched = mutate_diff.touched_functions({"src/pkg/calc.py": {7}})

    assert [f.mutmut_prefix for f in touched] == ["pkg.calc.xǁBoxǁdouble"]


def test_touched_functions_with_change_outside_any_function_selects_nothing(tmp_path, monkeypatch):
    _write_module(tmp_path, monkeypatch)

    assert mutate_diff.touched_functions({"src/pkg/calc.py": {4}}) == []


def test_locate_mutation_with_replaced_line_gives_absolute_line_and_mutant_text():
    # The function starts at line 5 of its file and the mutated line is its 4th.
    assert mutate_diff.locate_mutation(SHOWN, first_line=5) == (8, "if x > high:")


def test_locate_mutation_with_unreadable_output_falls_back_to_first_line():
    assert mutate_diff.locate_mutation("no diff here", first_line=12) == (
        12,
        "(could not locate the mutated line)",
    )


def test_locate_mutation_with_pure_deletion_gives_removed_line_marked_deleted():
    # The function starts at line 58 and the removed line is its 7th.
    assert mutate_diff.locate_mutation(SHOWN_DELETION, first_line=58) == (
        64,
        "deleted: name=name,",
    )


def test_module_of_source_path_gives_dotted_module():
    assert mutate_diff.module_of("src/storage/datasets.py") == "storage.datasets"


def test_crashes_at_import_with_mutant_raising_on_import_is_true_and_silent(
    tmp_path, monkeypatch, capfd
):
    _write_mutants_copy(tmp_path, monkeypatch)

    assert mutate_diff.crashes_at_import(
        "pkg.calc.x_limit__mutmut_1", "pkg.calc", timeout_s=IMPORT_TIMEOUT_S
    )
    # The traceback of each import stays out of the report.
    assert capfd.readouterr() == ("", "")


def test_crashes_at_import_with_mutant_importing_cleanly_is_false(tmp_path, monkeypatch):
    # A real survivor: its module imports, the mutant only differs once a test runs it.
    _write_mutants_copy(tmp_path, monkeypatch)

    assert not mutate_diff.crashes_at_import(
        "pkg.calc.x_limit__mutmut_3", "pkg.calc", timeout_s=IMPORT_TIMEOUT_S
    )


def test_crashes_at_import_with_mutant_slower_than_the_bound_is_false(tmp_path, monkeypatch):
    # A real timeout stays a timeout, even one that would crash later. The same bound is
    # enough for the crashing mutant above, so it is the slowness that runs out of time here.
    _write_mutants_copy(tmp_path, monkeypatch)

    assert not mutate_diff.crashes_at_import(
        "pkg.calc.x_limit__mutmut_2", "pkg.calc", timeout_s=IMPORT_TIMEOUT_S
    )


def test_crashes_at_import_when_module_fails_without_any_mutant_is_false(tmp_path, monkeypatch):
    # A broken copy says nothing about the mutant: every mutant of it would look killed.
    _write_mutants_copy(tmp_path, monkeypatch, MUTATED_MODULE + "raise ImportError('broken')\n")

    assert not mutate_diff.crashes_at_import(
        "pkg.calc.x_limit__mutmut_1", "pkg.calc", timeout_s=IMPORT_TIMEOUT_S
    )


def test_crashes_at_import_when_original_is_slower_than_the_bound_is_false(tmp_path, monkeypatch):
    # An unbounded check of the original would wait, then see the mutant crash.
    _write_mutants_copy(tmp_path, monkeypatch, SLOW_ORIGINAL_MODULE)

    assert not mutate_diff.crashes_at_import(
        "pkg.calc.x_limit__mutmut_1", "pkg.calc", timeout_s=IMPORT_TIMEOUT_S
    )


def test_crashes_at_import_with_mutant_of_another_module_is_false(tmp_path, monkeypatch):
    # The trampoline runs a mutant only inside its own module: naming the wrong module
    # imports the original code.
    _write_mutants_copy(tmp_path, monkeypatch)

    assert not mutate_diff.crashes_at_import(
        "other.mod.x_limit__mutmut_1", "pkg.calc", timeout_s=IMPORT_TIMEOUT_S
    )


# `git diff --unified=0` of SOURCE: one line changed in `add`, one in `Box.double`.
GIT_DIFF = """diff --git a/src/pkg/calc.py b/src/pkg/calc.py
index 1111111..2222222 100644
--- a/src/pkg/calc.py
+++ b/src/pkg/calc.py
@@ -2 +2 @@ def add(a, b):
-    return a - b
+    return a + b
@@ -7 +7 @@ class Box:
-        return x + 2
+        return x * 2
"""


def _shown(name: str, status: str, mutated: str) -> str:
    """`mutmut show` of a mutant of `add`, the way mutmut prints it."""
    return (
        f"# {name}: {status}\n--- src/pkg/calc.py\n+++ src/pkg/calc.py\n@@ -1,2 +1,2 @@\n"
        f" def add(a, b):\n-    return a + b\n+    {mutated}\n"
    )


class FakeCommands:
    """git and mutmut as the driver calls them: canned output per exact command line."""

    def __init__(self, statuses: dict[str, str], mutmut_run_code: int = 0) -> None:
        listing = "".join(f"    {name}: {status}\n" for name, status in statuses.items())
        self.outputs = {
            ("git", "diff", "--unified=0", "--relative", "base-ref", "--", "src"): (0, GIT_DIFF),
            ("git", "ls-files", "--others", "--exclude-standard", "--", "src"): (0, ""),
            (
                "mutmut",
                "run",
                "pkg.calc.x_add__mutmut_*",
                "pkg.calc.xǁBoxǁdouble__mutmut_*",
            ): (mutmut_run_code, ""),
            ("mutmut", "results", "--all", "true"): (0, listing),
        }
        for name, status in statuses.items():
            self.outputs[("mutmut", "show", name)] = (0, _shown(name, status, "return a - b"))

        # Whether mutmut's copy existed when `mutmut run` started, once per run.
        self.copy_at_run: list[bool] = []

    def run(self, args: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        code, stdout = self.outputs[tuple(args)]  # an unexpected command fails the test here
        if args[:2] == ["mutmut", "run"]:
            self.copy_at_run.append(Path("mutants").exists())
        return subprocess.CompletedProcess(args, code, stdout=stdout)


def _run_main(tmp_path, monkeypatch, commands: FakeCommands, crashing: set[str]) -> int:
    _write_module(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["mutate_diff.py", "base-ref"])
    monkeypatch.setattr(mutate_diff, "subprocess", commands)
    monkeypatch.setattr(
        mutate_diff,
        "crashes_at_import",
        lambda name, module: module == "pkg.calc" and name in crashing,
    )
    return mutate_diff.main()


def test_main_with_timeout_crashing_at_import_counts_it_killed_and_exits_0(
    tmp_path, monkeypatch, capsys
):
    crashing = {"pkg.calc.x_add__mutmut_2", "pkg.calc.x_add__mutmut_4"}
    commands = FakeCommands(
        {"pkg.calc.x_add__mutmut_1": "killed"} | dict.fromkeys(crashing, "timeout")
    )

    code = _run_main(tmp_path, monkeypatch, commands, crashing=crashing)

    assert code == 0
    assert capsys.readouterr().out == (
        "mutate-diff (python): 2 changed function(s) since base-ref\n"
        "\nmutants: 3  killed: 1  killed at import: 2  not killed: 0\n"
        "killed at import (mutmut said timeout; the module raises with the mutant active):\n"
        "  pkg.calc.x_add__mutmut_2\n"
        "  pkg.calc.x_add__mutmut_4\n"
    )


def test_main_with_timeout_importing_cleanly_reports_it_not_killed_and_exits_1(
    tmp_path, monkeypatch, capsys
):
    commands = FakeCommands({"pkg.calc.x_add__mutmut_2": "timeout"})

    code = _run_main(tmp_path, monkeypatch, commands, crashing=set())

    assert code == 1
    assert capsys.readouterr().out == (
        "mutate-diff (python): 2 changed function(s) since base-ref\n"
        "\nmutants: 1  killed: 0  killed at import: 0  not killed: 1\n"
        "NOT KILLED ON A CHANGED LINE: add a test, or justify in one line:\n"
        "  src/pkg/calc.py:2  timeout  pkg.calc.x_add__mutmut_2\n"
        "      mutant: return a - b\n"
    )


def test_main_with_survivor_never_checks_its_import(tmp_path, monkeypatch, capsys):
    # Only a timeout can be an import crash in disguise: a survivor ran its tests and passed.
    commands = FakeCommands({"pkg.calc.x_add__mutmut_3": "survived"})

    code = _run_main(tmp_path, monkeypatch, commands, crashing={"pkg.calc.x_add__mutmut_3"})

    assert code == 1
    assert "killed at import: 0  not killed: 1" in capsys.readouterr().out


def test_main_when_mutmut_fails_exits_2(tmp_path, monkeypatch):
    commands = FakeCommands({}, mutmut_run_code=1)

    assert _run_main(tmp_path, monkeypatch, commands, crashing=set()) == 2


def _write_previous_copy(tmp_path) -> None:
    """mutmut's copy as a previous run left it: its stats, a verdict, an orphaned test."""
    (tmp_path / "mutants" / "src" / "pkg").mkdir(parents=True)
    (tmp_path / "mutants" / "tests").mkdir()
    # mutmut 3.8 re-collects these only for test names it has never seen.
    (tmp_path / "mutants" / "mutmut-stats.json").write_text(
        '{"tests_by_mangled_function_name": {"pkg.calc.x_add": ["tests/test_old.py::test_add"]}}'
    )
    (tmp_path / "mutants" / "src" / "pkg" / "calc.py.meta").write_text("{}")
    (tmp_path / "mutants" / "tests" / "test_deleted_since.py").write_text("")


def test_main_runs_mutmut_without_the_copy_a_previous_run_left(tmp_path, monkeypatch):
    # A test that starts calling a function is never run against its mutants otherwise.
    _write_previous_copy(tmp_path)
    commands = FakeCommands({"pkg.calc.x_add__mutmut_1": "killed"})

    assert _run_main(tmp_path, monkeypatch, commands, crashing=set()) == 0

    assert commands.copy_at_run == [False]
    assert (tmp_path / "src" / "pkg" / "calc.py").read_text() == SOURCE


def test_main_without_a_previous_copy_runs_mutmut(tmp_path, monkeypatch):
    commands = FakeCommands({"pkg.calc.x_add__mutmut_1": "killed"})

    assert _run_main(tmp_path, monkeypatch, commands, crashing=set()) == 0

    assert commands.copy_at_run == [False]


def test_remove_mutants_copy_keeps_a_mutants_directory_without_mutmut_stats(tmp_path, monkeypatch):
    # Not known to be mutmut's: never deleted. Its stats being absent, mutmut collects them anew.
    (tmp_path / "mutants").mkdir()
    (tmp_path / "mutants" / "notes.txt").write_text("someone else's")
    monkeypatch.chdir(tmp_path)

    mutate_diff.remove_mutants_copy()

    assert (tmp_path / "mutants" / "notes.txt").read_text() == "someone else's"


def test_remove_mutants_copy_with_mutmut_stats_removes_the_whole_copy(tmp_path, monkeypatch):
    _write_previous_copy(tmp_path)
    (tmp_path / "kept.txt").write_text("")
    monkeypatch.chdir(tmp_path)

    mutate_diff.remove_mutants_copy()

    assert sorted(p.name for p in tmp_path.iterdir()) == ["kept.txt"]
