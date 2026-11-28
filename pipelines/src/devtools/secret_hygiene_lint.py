#!/usr/bin/env python3
"""secret-hygiene lint: a secret that is stored correctly must not leak at OUTPUT.

It flags an expression that resolves a secret (a config attribute, a variable or an
environment lookup named like a credential) reaching an output sink:

  argparse-help          interpolated into an argparse `help=` string
  argparse-default-echo  `default=<secret>` on an argument whose help says `%(default)s`
  log                    interpolated into, or passed as an argument to, a logger call / print
  raise                  interpolated into, or passed to, an exception message
  assert                 read by an `assert` (pytest prints every value of a failed one)
  suppression            a `# secret-hygiene: allow` comment that gives no reason

Deliberately NOT flagged: passing the value to a client constructor, a request header, a
connection string, a comparison. A linter that cries on legitimate uses gets disabled.

A false positive is silenced with  # secret-hygiene: allow - <reason>  on the reported line.

Run:  python pipelines/src/devtools/secret_hygiene_lint.py             # the whole repository
      python pipelines/src/devtools/secret_hygiene_lint.py a.py b.py   # these files (pre-commit)
Exit 1 on any finding. Stdlib only.
"""

import ast
import io
import re
import sys
import tokenize
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
REPO = SRC.parents[1]
# `mutants` is mutmut's generated copy of the project.
SKIPPED_DIRS = {".venv", ".git", "node_modules", "target", "__pycache__", "mutants"}

# Identifiers are user-chosen: a bare `token` or `key` is usually innocent (a design token,
# a partition key), so only compound, unambiguous names match.
SECRET_IDENT = re.compile(
    r"(?:^|_)(?:password|passwd|pwd|secret|secrets|secret_key|api_key|apikey|access_key|"
    r"access_key_id|private_key|client_secret|credential|credentials|auth_token|api_token|"
    r"access_token|refresh_token|session_token|bearer_token|signing_secret|webhook_secret|"
    r"service_key|passphrase|database_url|dsn|conninfo|connection_string)$"
)
# Environment variable names are conventional: there, *_TOKEN and *_KEY are credentials.
SECRET_ENV = re.compile(
    r"(?:^|_)(?:PASSWORD|PASSWD|SECRET|TOKEN|KEY|KEY_ID|CREDENTIAL|CREDENTIALS|PASSPHRASE|"
    r"DSN|DATABASE_URL|CONNECTION_STRING)$"
)

ENV_READERS = {"getenv", "environ"}
LOG_METHODS = {"debug", "info", "warning", "error", "exception", "critical"}
LOG_OBJECTS = {"logger", "log", "logging"}
SUPPRESSION = re.compile(r"#\s*secret-hygiene:\s*allow\b(?P<reason>\s*-\s*\S)?")


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    check: str
    symbol: str

    def render(self) -> str:
        if self.check == "suppression":
            return f"{self.path}:{self.line}: [suppression] 'secret-hygiene: allow' needs a reason"
        return (
            f"{self.path}:{self.line}: [{self.check}] resolved secret `{self.symbol}` "
            "reaches an output sink"
        )


def _string(node: ast.AST | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _is_secret_ident(name: str | None) -> bool:
    return name is not None and SECRET_IDENT.search(name.lower()) is not None


def _env_name(node: ast.AST) -> str | None:
    """`os.getenv("X")` / `os.environ["X"]` / `os.environ.get("X")` -> "X"."""
    if isinstance(node, ast.Subscript):
        is_environ = isinstance(node.value, ast.Attribute) and node.value.attr == "environ"
        return _string(node.slice) if is_environ else None
    if not (isinstance(node, ast.Call) and node.args and isinstance(node.func, ast.Attribute)):
        return None
    func = node.func
    is_environ_get = (
        func.attr == "get"
        and isinstance(func.value, ast.Attribute)
        and func.value.attr == "environ"
    )
    return _string(node.args[0]) if func.attr in ENV_READERS or is_environ_get else None


def secret_symbol(node: ast.AST) -> str | None:
    """A label when `node` evaluates to a resolved secret value, else None."""
    env_name = _env_name(node)
    if env_name is not None:
        return env_name if SECRET_ENV.search(env_name.upper()) else None
    candidates: list[str | None] = []
    if isinstance(node, ast.Attribute):
        candidates.append(node.attr)
    elif isinstance(node, ast.Name):
        candidates.append(node.id)
    elif isinstance(node, ast.Subscript):
        candidates.append(_string(node.slice))
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        # `config.password()`, `row.get("api_key")`
        candidates.append(node.func.attr)
        if node.func.attr == "get" and node.args:
            candidates.append(_string(node.args[0]))
    return next((name for name in candidates if _is_secret_ident(name)), None)


def _secrets_in(nodes: list[ast.expr]) -> list[str]:
    return [symbol for node in nodes if (symbol := secret_symbol(node))]


def interpolated_secrets(node: ast.AST | None) -> list[str]:
    """Secrets flowing into a string BUILT at this expression (f-string, %, +, .format)."""
    if isinstance(node, ast.JoinedStr):
        parts = [p.value for p in node.values if isinstance(p, ast.FormattedValue)]
        return [s for part in parts for sub in ast.walk(part) if (s := secret_symbol(sub))]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod | ast.Add):
        found: list[str] = []
        for side in (node.left, node.right):
            elements = side.elts if isinstance(side, ast.Tuple) else [side]  # "%s" % (a, b)
            found += interpolated_secrets(side) + _secrets_in(elements)
        return found
    is_format = (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "format"
    )
    if is_format and isinstance(node, ast.Call):
        return _secrets_in(node.args + [keyword.value for keyword in node.keywords])
    return []


def _reaching(call: ast.Call) -> list[str]:
    """Secrets among a call's arguments, bare or interpolated."""
    args = call.args + [keyword.value for keyword in call.keywords]
    return [s for arg in args for s in interpolated_secrets(arg)] + _secrets_in(args)


def _is_log_call(call: ast.Call) -> bool:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id == "print"
    if not (isinstance(func, ast.Attribute) and func.attr in LOG_METHODS):
        return False
    target = func.value
    if isinstance(target, ast.Call):  # get_logger(__name__).info(...)
        target = target.func
    name = target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", "")
    return name.lower().lstrip("_") in LOG_OBJECTS or "logger" in name.lower()


def _keyword(call: ast.Call, name: str) -> ast.expr | None:
    return next((keyword.value for keyword in call.keywords if keyword.arg == name), None)


def _call_leaks(call: ast.Call) -> Iterator[tuple[str, str]]:
    help_value = _keyword(call, "help")
    for symbol in interpolated_secrets(help_value):
        yield "argparse-help", symbol
    # argparse prints the default itself: the same leak with no interpolation in sight.
    default = _keyword(call, "default")
    if default is not None and "%(default)" in (_string(help_value) or ""):
        symbol = secret_symbol(default)
        if symbol:
            yield "argparse-default-echo", symbol
    if _is_log_call(call):
        for symbol in _reaching(call):
            yield "log", symbol


def _node_leaks(node: ast.AST) -> Iterator[tuple[int, str, str]]:
    if isinstance(node, ast.Call):
        for check, symbol in _call_leaks(node):
            yield node.lineno, check, symbol
    if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
        for symbol in _reaching(node.exc):
            yield node.exc.lineno, "raise", symbol
    if isinstance(node, ast.Assert):
        # The condition and the message, whole: pytest shows the value of each part.
        parts = [part for part in (node.test, node.msg) if part is not None]
        for symbol in [s for part in parts for sub in ast.walk(part) if (s := secret_symbol(sub))]:
            yield node.lineno, "assert", symbol


def _suppressions(source: str) -> dict[int, bool]:
    """Line -> whether its suppression comment gives a reason. Real comments only."""
    comments = (
        token
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type == tokenize.COMMENT
    )
    matches = ((token.start[0], SUPPRESSION.search(token.string)) for token in comments)
    return {line: bool(match["reason"]) for line, match in matches if match}


def scan_source(source: str, path: str) -> list[Finding]:
    """Findings for one Python source, suppressions applied."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    suppressions = _suppressions(source)
    leaks = {leak for node in ast.walk(tree) for leak in _node_leaks(node)}
    findings = [
        Finding(path, line, check, symbol)
        for line, check, symbol in leaks
        if not suppressions.get(line, False)
    ]
    findings += [
        Finding(path, line, "suppression", "")
        for line, has_reason in suppressions.items()
        if not has_reason
    ]
    return sorted(findings, key=lambda f: (f.line, f.check, f.symbol))


def python_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    return sorted(p for p in root.rglob("*.py") if not SKIPPED_DIRS & set(p.parts))


def scan_paths(paths: list[Path]) -> list[Finding]:
    files = [f for path in paths for f in python_files(path)]
    return [
        finding
        for f in files
        for finding in scan_source(f.read_text(encoding="utf-8", errors="replace"), str(f))
    ]


def main(argv: list[str]) -> int:
    findings = scan_paths([Path(arg) for arg in argv] or [REPO])
    if not findings:
        print("secret-hygiene: clean")
        return 0
    for finding in findings:
        print(finding.render())
    print(
        f"\nsecret-hygiene: {len(findings)} finding(s). Print the SOURCE of a secret "
        "('from DATABASE_URL / config'), never its value."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
