#!/usr/bin/env python3
"""dataset-io lint: parquet IO takes the single door, joins declare their cardinality.

Findings (AST-based, so comments and docstrings cannot trip it):

  direct-read    `pl.read_parquet` / `pl.scan_parquet` outside the storage package.
                 A read of a LOCAL work-dir artifact is allowed with a reasoned marker on
                 the call line or the line above:  # dataset-io: local-artifact - <what it is>
  direct-write   `.write_parquet(...)` with `storage_options=` or an `s3://` literal outside
                 the storage package. No escape: every object-store write takes the door.
  join-validate  a frame `.join(...)` without `validate=`.
  per-row        `.map_elements(...)` / `.map_rows(...)`: a Python call per row.

`join-validate` and `per-row` are silenced by  # dataset-io: allow - <reason>  on the call
line or the line above. A marker without a reason silences nothing.

Local scratch writes (`df.write_parquet(tmp_path)`) are deliberately not policed.

Run:  python pipelines/src/devtools/dataset_io_lint.py                # the whole pipelines/src tree
      python pipelines/src/devtools/dataset_io_lint.py a.py b.py      # these files (pre-commit)
Exit 1 on any finding.
"""

import ast
import re
import sys
from pathlib import Path

# Relative to this file, so the lint finds its tree from any copy of the project.
DEFAULT_TREE = Path(__file__).resolve().parents[1]
DOOR_PACKAGE = ("src", "storage")

LOCAL_ARTIFACT = re.compile(r"#\s*dataset-io:\s*local-artifact\s*-\s*\S")
ALLOW = re.compile(r"#\s*dataset-io:\s*allow\s*-\s*\S")

POLARS_ALIASES = {"pl", "polars"}
READ_CALLS = {"read_parquet", "scan_parquet"}
PER_ROW_CALLS = {"map_elements", "map_rows"}
# Keywords only a frame join takes: `str.join`, `os.path.join`, `Thread.join` take none of them.
FRAME_JOIN_KEYWORDS = {"on", "how", "left_on", "right_on", "suffix", "coalesce", "nulls_equal"}


def _has_marker(marker: re.Pattern[str], lines: list[str], lineno: int) -> bool:
    candidates = lines[max(lineno - 2, 0) : lineno]  # the line above, and the call line
    return any(marker.search(line) for line in candidates)


def _is_direct_read(call: ast.Call) -> bool:
    func = call.func
    return (
        isinstance(func, ast.Attribute)
        and func.attr in READ_CALLS
        and isinstance(func.value, ast.Name)
        and func.value.id in POLARS_ALIASES
    )


def _is_direct_write(call: ast.Call) -> bool:
    if not (isinstance(call.func, ast.Attribute) and call.func.attr == "write_parquet"):
        return False
    if any(keyword.arg == "storage_options" for keyword in call.keywords):
        return True
    literals = (n.value for n in ast.walk(call) if isinstance(n, ast.Constant))
    return any(isinstance(value, str) and "s3://" in value for value in literals)


def _is_path_module(receiver: ast.expr) -> bool:
    name = receiver.attr if isinstance(receiver, ast.Attribute) else getattr(receiver, "id", "")
    return name in {"path", "posixpath", "ntpath"}


def _is_unvalidated_frame_join(call: ast.Call) -> bool:
    if not (isinstance(call.func, ast.Attribute) and call.func.attr == "join"):
        return False
    keywords = {keyword.arg: keyword.value for keyword in call.keywords}
    # `frame.join(other, "id")` has no keyword; the only other two-argument `.join` is a path join.
    is_positional_frame_join = len(call.args) >= 2 and not _is_path_module(call.func.value)
    if not (FRAME_JOIN_KEYWORDS & keywords.keys() or is_positional_frame_join):
        return False
    if "validate" in keywords:
        return False
    how = keywords.get("how")
    # A cross join has no key, hence no cardinality to declare.
    return not (isinstance(how, ast.Constant) and how.value == "cross")


def _is_per_row(call: ast.Call) -> bool:
    return isinstance(call.func, ast.Attribute) and call.func.attr in PER_ROW_CALLS


def _in_door_package(path: Path) -> bool:
    parts = path.resolve().parts
    return any(parts[i : i + 2] == DOOR_PACKAGE for i in range(len(parts) - 1))


def _call_findings(call: ast.Call, lines: list[str], is_door: bool) -> list[str]:
    func = call.func
    name = func.attr if isinstance(func, ast.Attribute) else ""
    allowed = _has_marker(ALLOW, lines, call.lineno)
    found = []
    if (
        not is_door
        and _is_direct_read(call)
        and not _has_marker(LOCAL_ARTIFACT, lines, call.lineno)
    ):
        found.append(
            f"[direct-read] pl.{name}: use S3Client.{name}, or mark a local work-dir "
            "artifact with '# dataset-io: local-artifact - <what it is>'"
        )
    if not is_door and _is_direct_write(call):
        found.append("[direct-write] object-store write: use S3Client.write_parquet")
    if _is_unvalidated_frame_join(call) and not allowed:
        found.append(
            "[join-validate] join without validate=: use storage.frames.checked_join, "
            "or '# dataset-io: allow - <reason>'"
        )
    if _is_per_row(call) and not allowed:
        found.append(
            f"[per-row] .{name}() runs Python once per row: use expressions, "
            "or '# dataset-io: allow - <reason>'"
        )
    return found


def check_source(source: str, path: Path) -> list[str]:
    """Findings for one file, as `path:line: [check] message`."""
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return [f"{path}:{error.lineno}: [syntax] unparseable ({error.msg})"]
    lines = source.splitlines()
    is_door = _in_door_package(path)
    calls = sorted(
        (node for node in ast.walk(tree) if isinstance(node, ast.Call)), key=lambda c: c.lineno
    )
    return [
        f"{path}:{call.lineno}: {message}"
        for call in calls
        for message in _call_findings(call, lines, is_door)
    ]


def check_paths(paths: list[Path]) -> list[str]:
    files = [f for path in paths for f in (sorted(path.rglob("*.py")) if path.is_dir() else [path])]
    return [finding for f in files for finding in check_source(f.read_text(encoding="utf-8"), f)]


def main(argv: list[str]) -> int:
    findings = check_paths([Path(arg) for arg in argv] or [DEFAULT_TREE])
    for finding in findings:
        print(f"BLOCKER {finding}")
    if findings:
        print(f"\ndataset-io: {len(findings)} finding(s)")
        return 1
    print("dataset-io: clean")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
