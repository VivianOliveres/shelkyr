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


# The two lines of `add` in SOURCE: GIT_DIFF changed line 2, not line 1.
ADD_LINES = ("def add(a, b):", "    return a + b")
MUTATED = {1: "def add(a, b=None):", 2: "    return a - b"}


def _shown(name: str, status: str, line: int) -> str:
    """`mutmut show` of a mutant of `add` on `line`, the way mutmut prints it."""
    body = "".join(
        f"-{text}\n+{MUTATED[number]}\n" if number == line else f" {text}\n"
        for number, text in enumerate(ADD_LINES, 1)
    )
    return f"# {name}: {status}\n--- src/pkg/calc.py\n+++ src/pkg/calc.py\n@@ -1,2 +1,2 @@\n{body}"


class FakeCommands:
    """git and mutmut as the driver calls them: canned output per exact command line."""

    def __init__(
        self,
        statuses: dict[str, str],
        on_unchanged_line: frozenset[str] = frozenset(),
        mutmut_run_code: int = 0,
    ) -> None:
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
            line = 1 if name in on_unchanged_line else 2
            self.outputs[("mutmut", "show", name)] = (0, _shown(name, status, line))

        # Whether mutmut's copy existed when `mutmut run` started, once per run.
        self.copy_at_run: list[bool] = []

    def run(self, args: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        code, stdout = self.outputs[tuple(args)]  # an unexpected command fails the test here
        if args[:2] == ["mutmut", "run"]:
            self.copy_at_run.append(Path("mutants").exists())
        return subprocess.CompletedProcess(args, code, stdout=stdout)


def _run_main(tmp_path, monkeypatch, commands: FakeCommands) -> int:
    _write_module(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["mutate_diff.py", "base-ref"])
    monkeypatch.setattr(mutate_diff, "subprocess", commands)
    return mutate_diff.main()


def test_main_with_mutants_not_killed_reports_them_by_line_and_exits_0(
    tmp_path, monkeypatch, capsys
):
    # mutmut 3.9 reports a mutant that breaks its module's import as suspicious.
    commands = FakeCommands(
        {
            "pkg.calc.x_add__mutmut_1": "killed",
            "pkg.calc.x_add__mutmut_2": "survived",
            "pkg.calc.x_add__mutmut_3": "suspicious",
            "pkg.calc.x_add__mutmut_4": "timeout",
            "pkg.calc.x_add__mutmut_5": "no tests",
            "pkg.calc.x_add__mutmut_6": "survived",
        },
        on_unchanged_line=frozenset({"pkg.calc.x_add__mutmut_3", "pkg.calc.x_add__mutmut_6"}),
    )

    code = _run_main(tmp_path, monkeypatch, commands)

    assert code == 0
    assert capsys.readouterr().out == (
        "mutate-diff (python): 2 changed function(s) since base-ref\n"
        "\nmutants: 6  killed: 1  not killed: 5\n"
        "not killed, on a changed line:\n"
        "  src/pkg/calc.py:2  survived  pkg.calc.x_add__mutmut_2\n"
        "      mutant: return a - b\n"
        "  src/pkg/calc.py:2  timeout  pkg.calc.x_add__mutmut_4\n"
        "      mutant: return a - b\n"
        "  src/pkg/calc.py:2  no tests  pkg.calc.x_add__mutmut_5\n"
        "      mutant: return a - b\n"
        "not killed, on an unchanged line of a changed function:\n"
        "  src/pkg/calc.py:1  suspicious  pkg.calc.x_add__mutmut_3\n"
        "      mutant: def add(a, b=None):\n"
        "  src/pkg/calc.py:1  survived  pkg.calc.x_add__mutmut_6\n"
        "      mutant: def add(a, b=None):\n"
    )


def test_main_with_no_changed_function_runs_nothing_and_exits_0(tmp_path, monkeypatch, capsys):
    commands = FakeCommands({})
    # A diff outside every function: line 4 of SOURCE is a blank line between `add` and `Box`.
    diff = "--- a/src/pkg/calc.py\n+++ b/src/pkg/calc.py\n@@ -4 +4 @@\n-\n+\n"
    commands.outputs[("git", "diff", "--unified=0", "--relative", "base-ref", "--", "src")] = (
        0,
        diff,
    )

    code = _run_main(tmp_path, monkeypatch, commands)

    assert code == 0
    assert capsys.readouterr().out == (
        "mutate-diff (python): no function changed since base-ref, nothing to mutate\n"
    )
    assert commands.copy_at_run == []


def test_main_with_every_mutant_killed_prints_the_counts_and_exits_0(tmp_path, monkeypatch, capsys):
    commands = FakeCommands({"pkg.calc.x_add__mutmut_1": "killed"})

    code = _run_main(tmp_path, monkeypatch, commands)

    assert code == 0
    assert capsys.readouterr().out == (
        "mutate-diff (python): 2 changed function(s) since base-ref\n"
        "\nmutants: 1  killed: 1  not killed: 0\n"
    )


def test_main_when_mutmut_fails_exits_2(tmp_path, monkeypatch):
    commands = FakeCommands({}, mutmut_run_code=1)

    assert _run_main(tmp_path, monkeypatch, commands) == 2


def _write_previous_copy(tmp_path) -> None:
    """mutmut's copy as a previous run left it: its stats, a verdict, an orphaned test."""
    (tmp_path / "mutants" / "src" / "pkg").mkdir(parents=True)
    (tmp_path / "mutants" / "tests").mkdir()
    # Stats of a previous run: mutmut re-collects them only for new or edited test files.
    (tmp_path / "mutants" / "mutmut-stats.json").write_text(
        '{"tests_by_mangled_function_name": {"pkg.calc.x_add": ["tests/test_old.py::test_add"]}}'
    )
    (tmp_path / "mutants" / "src" / "pkg" / "calc.py.meta").write_text("{}")
    (tmp_path / "mutants" / "tests" / "test_deleted_since.py").write_text("")


def test_main_runs_mutmut_without_the_copy_a_previous_run_left(tmp_path, monkeypatch):
    # A function an unedited test reaches only after a source change stays "no tests" otherwise.
    _write_previous_copy(tmp_path)
    commands = FakeCommands({"pkg.calc.x_add__mutmut_1": "killed"})

    assert _run_main(tmp_path, monkeypatch, commands) == 0

    assert commands.copy_at_run == [False]
    assert (tmp_path / "src" / "pkg" / "calc.py").read_text() == SOURCE


def test_main_without_a_previous_copy_runs_mutmut(tmp_path, monkeypatch):
    commands = FakeCommands({"pkg.calc.x_add__mutmut_1": "killed"})

    assert _run_main(tmp_path, monkeypatch, commands) == 0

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
