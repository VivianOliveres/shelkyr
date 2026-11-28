"""Mutation testing restricted to the Python lines changed since a git ref.

mutmut has no diff option: this wrapper maps the changed lines to the functions that hold
them, runs only those functions' mutants, then reports the survivors that sit on a changed
line. mutmut works in its own `mutants/` copy, so the source files are never modified.

A mutant that breaks the import of its own module is reported by mutmut as a "timeout"
(pytest cannot collect the selected tests and exits 4, mutmut's worker turns that into exit
code 255, which mutmut's table names "timeout"). It is killed: no test of that module can
pass. This wrapper re-checks each "timeout" by importing the module with the mutant active
and counts it as "killed at import" when that import raises; see `crashes_at_import`.

Every run starts without the copy a previous run left; see `remove_mutants_copy`.

Run from the Python project directory:  python -m devtools.mutate_diff [<base-ref>]
Exit code: 0 no survivor on a changed line, 1 at least one, 2 the run itself failed.
"""

import ast
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

SOURCE_ROOT = "src"
MUTANTS_DIR = "mutants"  # mutmut's copy of the project, where it runs the tests
STATS_FILE = "mutmut-stats.json"  # in MUTANTS_DIR: which tests reach which function
# One module imports in well under a second, polars included; a mutant looping at import
# runs into this bound and stays a timeout.
IMPORT_TIMEOUT_S = 10.0
# A MUTANT_UNDER_TEST that names no mutant of the module: mutmut's trampoline runs the original.
NO_MUTANT = ""
NOT_KILLED = {"survived", "no tests", "timeout", "suspicious"}
_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
_SHOW_HUNK = re.compile(r"^@@ -(\d+)")


@dataclass(frozen=True)
class Function:
    path: str
    mutmut_prefix: str  # e.g. "storage.paths.x_day_prefix" or "pkg.mod.xǁBoxǁdouble"
    first_line: int
    last_line: int


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def changed_lines(base: str) -> dict[str, set[int]]:
    """Changed or added line numbers per source file, tracked and untracked."""
    changed: dict[str, set[int]] = {}
    path = ""
    for line in _git("diff", "--unified=0", "--relative", base, "--", SOURCE_ROOT).splitlines():
        if line.startswith("+++ "):
            path = line[6:] if line.startswith("+++ b/") else ""
        elif path.endswith(".py") and (hunk := _HUNK.match(line)):
            start, count = int(hunk[1]), int(hunk[2] or "1")
            # A pure deletion (count 0) still changes the function around `start`.
            changed.setdefault(path, set()).update(range(start, start + max(count, 1)))
    for path in _git("ls-files", "--others", "--exclude-standard", "--", SOURCE_ROOT).splitlines():
        if path.endswith(".py"):
            changed[path] = set(range(1, len(Path(path).read_text().splitlines()) + 1))
    return changed


def _defs(body: list[ast.stmt]) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    return [node for node in body if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)]


def module_of(path: str) -> str:
    """The dotted module of a source file, as mutmut names it: `src/a/b.py` is `a.b`."""
    return ".".join(Path(path).relative_to(SOURCE_ROOT).with_suffix("").parts)


def functions_of(path: str) -> list[Function]:
    """Top-level functions and class methods: the units mutmut names."""
    module = module_of(path)
    body = ast.parse(Path(path).read_text()).body
    named = [(f"x_{node.name}", node) for node in _defs(body)]
    for cls in (node for node in body if isinstance(node, ast.ClassDef)):
        named += [(f"xǁ{cls.name}ǁ{node.name}", node) for node in _defs(cls.body)]
    return [
        Function(path, f"{module}.{name}", node.lineno, node.end_lineno or node.lineno)
        for name, node in named
    ]


def touched_functions(changed: dict[str, set[int]]) -> list[Function]:
    return [
        function
        for path, lines in sorted(changed.items())
        for function in functions_of(path)
        if any(function.first_line <= line <= function.last_line for line in lines)
    ]


def locate_mutation(shown: str, first_line: int) -> tuple[int, str]:
    """Absolute line and mutated text, from the output of `mutmut show` (a diff of one function).

    A mutant that only deletes (an argument removed) has no `+` line: it is placed on the
    first removed line, its text marked `deleted: `.
    """
    old_line = removed_at = deleted = None
    for line in shown.splitlines():
        if hunk := _SHOW_HUNK.match(line):
            old_line = int(hunk[1])
        elif old_line is None or line.startswith(("---", "+++")):
            continue
        elif line.startswith("+"):
            return first_line + (removed_at or old_line) - 1, line[1:].strip()
        else:
            if line.startswith("-"):
                removed_at = old_line
                text = line.removeprefix("-").strip()
                deleted = deleted or (first_line + old_line - 1, f"deleted: {text}")
            old_line += 1
    return deleted or (first_line, "(could not locate the mutated line)")


def _imports(module: str, mutant: str, timeout_s: float) -> bool | None:
    """Whether `module` imports in mutmut's copy with `mutant` active; None: not in time."""
    # mutmut's trampoline runs the mutant named by MUTANT_UNDER_TEST.
    env = os.environ | {"MUTANT_UNDER_TEST": mutant, "PYTHONPATH": SOURCE_ROOT}
    command = [sys.executable, "-c", "import importlib, sys; importlib.import_module(sys.argv[1])"]
    try:
        run = subprocess.run(
            [*command, module], cwd=MUTANTS_DIR, env=env, capture_output=True, timeout=timeout_s
        )
    except subprocess.TimeoutExpired:
        return None
    return run.returncode == 0


def crashes_at_import(name: str, module: str, timeout_s: float = IMPORT_TIMEOUT_S) -> bool:
    """Whether mutant `name` makes `module` raise on import, in mutmut's copy.

    Both imports must end within `timeout_s`: a mutant looping at import is a real timeout.
    The module must import without any mutant first, or a broken copy would make every
    mutant of it look killed. A mutant whose crash only shows when another module imports
    this one is not detected, and stays a timeout.
    """
    original = _imports(module, NO_MUTANT, timeout_s)
    return original is True and _imports(module, name, timeout_s) is False


def remove_mutants_copy() -> None:
    """Delete mutmut's copy so that the run rebuilds it, its stats included.

    mutmut 3.8 keeps which tests reach which function in its stats file and collects them
    again only for test names it has never seen (`collect_or_load_stats`): an existing test
    that starts calling a function is never run against that function's mutants, which then
    survive. The copy also keeps every file deleted from the tree since it was made. mutmut
    has no option to recollect; deleting the directory is its documented way to a full run,
    and rebuilding the mutants takes about a second. A `mutants/` without the stats file is
    not known to be mutmut's and is kept: mutmut then collects its stats anew anyway.
    """
    if (Path(MUTANTS_DIR) / STATS_FILE).is_file():
        shutil.rmtree(MUTANTS_DIR)


def run_mutmut(patterns: list[str]) -> int:
    """`mutmut run` of the mutants matching `patterns`, on a fresh copy; its exit code."""
    remove_mutants_copy()
    return subprocess.run(["mutmut", "run", *patterns]).returncode


def mutant_line(name: str, function: Function) -> tuple[int, str]:
    shown = subprocess.run(["mutmut", "show", name], capture_output=True, text=True).stdout
    return locate_mutation(shown, function.first_line)


def results_for(functions: list[Function]) -> dict[str, tuple[str, Function]]:
    shown = subprocess.run(
        ["mutmut", "results", "--all", "true"], capture_output=True, text=True
    ).stdout
    results = {}
    for line in shown.splitlines():
        name, _, status = line.strip().rpartition(": ")
        for function in functions:
            if name.startswith(function.mutmut_prefix + "__mutmut_"):
                results[name] = (status, function)
    return results


def main() -> int:
    base = sys.argv[1] if len(sys.argv) > 1 else "HEAD"
    changed = changed_lines(base)
    functions = touched_functions(changed)
    if not functions:
        print(f"mutate-diff (python): no function changed since {base}, nothing to mutate")
        return 0
    patterns = [function.mutmut_prefix + "__mutmut_*" for function in functions]
    print(f"mutate-diff (python): {len(functions)} changed function(s) since {base}")
    if run_mutmut(patterns) != 0:
        print("mutate-diff (python): mutmut failed (are the tests green before mutation?)")
        return 2
    results = results_for(functions)
    killed = sum(status == "killed" for status, _ in results.values())
    at_import, on_changed, elsewhere = [], [], []
    for name, (status, function) in sorted(results.items()):
        if status == "timeout" and crashes_at_import(name, module_of(function.path)):
            at_import.append(f"  {name}")
        elif status in NOT_KILLED:
            line, text = mutant_line(name, function)
            target = on_changed if line in changed[function.path] else elsewhere
            target.append(f"  {function.path}:{line}  {status}  {name}\n      mutant: {text}")
    survivors = len(on_changed) + len(elsewhere)
    print(
        f"\nmutants: {len(results)}  killed: {killed}  killed at import: {len(at_import)}"
        f"  not killed: {survivors}"
    )
    if at_import:
        print("killed at import (mutmut said timeout; the module raises with the mutant active):")
        print("\n".join(at_import))
    if elsewhere:
        print("not killed, on unchanged lines of a changed function (report only):")
        print("\n".join(elsewhere))
    if on_changed:
        print("NOT KILLED ON A CHANGED LINE: add a test, or justify in one line:")
        print("\n".join(on_changed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
