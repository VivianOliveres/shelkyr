"""Mutation testing restricted to the Python lines changed since a git ref.

mutmut has no diff option: this wrapper maps the changed lines to the functions that hold
them, runs only those functions' mutants, then reports the mutants not killed, those on a
changed line first. mutmut works in its own `mutants/` copy, so the source files are never
modified. Every run starts without the copy a previous run left; see `remove_mutants_copy`.

The run is a report, not a gate (.claude/decisions/testing.md).

Run from the Python project directory:  python -m devtools.mutate_diff [<base-ref>]
Exit code: 0 mutmut ran, whatever survived; 2 mutmut itself failed.
"""

import ast
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

SOURCE_ROOT = "src"
MUTANTS_DIR = "mutants"  # mutmut's copy of the project, where it runs the tests
STATS_FILE = "mutmut-stats.json"  # in MUTANTS_DIR: which tests reach which function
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


def remove_mutants_copy() -> None:
    """Delete mutmut's copy so that the run rebuilds it, its stats included.

    mutmut 3.9 keeps which tests reach which function in its stats file, and collects them
    again only for the tests of a new or edited test file. A source change that makes an
    unedited test reach a function (a caller that starts calling it) is not seen: that
    function's mutants stay "no tests". The copy also keeps every file deleted from the tree
    since it was made, deleted tests included, which still run. mutmut has no option to
    recollect; deleting the directory is its documented way to a full run, and rebuilding the
    mutants takes about a second. A `mutants/` without the stats file is not known to be
    mutmut's and is kept: mutmut then collects its stats anew anyway.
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
    on_changed, elsewhere = [], []
    for name, (status, function) in sorted(results.items()):
        if status in NOT_KILLED:
            line, text = mutant_line(name, function)
            target = on_changed if line in changed[function.path] else elsewhere
            target.append(f"  {function.path}:{line}  {status}  {name}\n      mutant: {text}")
    print(
        f"\nmutants: {len(results)}  killed: {killed}"
        f"  not killed: {len(on_changed) + len(elsewhere)}"
    )
    if on_changed:
        print("not killed, on a changed line:")
        print("\n".join(on_changed))
    if elsewhere:
        print("not killed, on an unchanged line of a changed function:")
        print("\n".join(elsewhere))
    return 0


if __name__ == "__main__":
    sys.exit(main())
