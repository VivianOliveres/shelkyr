#!/usr/bin/env python3
"""Test bench for pretooluse_guard.py. Usage, from any directory: bash .claude/hooks/test-guard.sh

It only FEEDS hook-input JSON to the guard, started exactly as settings.json wires it, and reads
the verdict (exit code + stdout). No command of the tables is ever executed. One line per
mismatch, non-zero exit on any mismatch.

A new rule in the guard gets its rows here first: at least one input that must be stopped and
one harmless look-alike that must pass. A rule with no look-alike is a substring match waiting
to happen. Rules held only by settings.json cannot be observed through the hook: they get a
static check at the end of this file.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SETTINGS = json.loads((HERE.parent / "settings.json").read_text())
PERMISSIONS = SETTINGS["permissions"]
ENTRIES = [e for e in SETTINGS["hooks"]["PreToolUse"] if "Bash" in e["matcher"].split("|")]
HANDLER = ENTRIES[0]["hooks"][0]
ARGV = [HANDLER["command"]] + [
    a.replace("${CLAUDE_PROJECT_DIR}", str(HERE.parent.parent)) for a in HANDLER["args"]
]
# The developer's own git config (a global core.hooksPath, say) must not change the verdicts.
ENV = os.environ | {"GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null"}
HOME = os.environ["HOME"]
HEREDOC_NOTE = "cat <<'EOF' > notes.md\ngit push --force\nrm -rf /\nEOF"
HEREDOC_COMMIT = (
    "git commit -m \"$(cat <<'EOF'\nfix: don't pass -n (or --no-verify)\n\n"
    "SKIP=pytest git commit was the bug; git push --force too.\nEOF\n)\""
)

# expected verdict -> Bash commands, judged in a repository where committing is legitimate
BASH: dict[str, list[str]] = {"block": [], "ask": [], "allow": []}

# ---- force push: every form, every way to reach git ---------------------------------------------
BASH["block"] += [
    "git push --force", "git push origin main --force", "git push --force-with-lease",
    "git push --force-with-lease=main:abc123 origin main", "git push --force-if-includes origin",
    "git push -f origin main", "git push -uf origin main", "git push -fu origin main",
    "git push origin +main", "git push origin +HEAD:main", 'git push origin "+main"',
    "git push origin $(git branch --show-current) --force",
    "git -C . push --force", "git -c push.default=current push -f", "/usr/bin/git push --force",
    "cd repo && git push --force", "make test || git push -f", "make test | tee log; git push -f &",
    "make test\ngit push --force", "git push \\\n  --force origin main",
    "ls # don't stop reading here\ngit push --force",
    "FOO=bar git push --force", "sudo -u deploy git push --force", "command git push --force",
    "env GIT_TRACE=1 git push --force", "time git push --force", "timeout 30 git push --force",
    "nohup nice -n 5 git push --force", "echo origin | xargs git push --force",
    "echo $(git push --force)", 'echo "$(git push --force)"', "echo `git push --force`",
    'bash -c "git push --force"', "bash -lc 'git push -f origin main'", 'eval "git push --force"',
    "sh -c 'cd x && git push origin +main'", "(git push --force)", "{ git push --force; }",
    "if true; then git push --force; fi", 'for r in a b; do git push --force "$r"; done',
]
BASH["ask"] += [  # any other push: the owner decides
    "git push", "git push origin main", "git push -u origin main", "git push --tags",
    "git push -o ci.skip origin main", "git push --push-option +x origin main",
    "git push origin feature-f", "git push origin fix/--force-handling", "git -C . push",
    "make lint && git push", 'git commit -m "wip" && git push',
]
BASH["allow"] += [
    "grep -r force .", 'echo "git push --force" > notes.md', "git pull --force",
    "echo 'git push origin +main' >> notes.md", 'printf "%s\\n" "never run git push -f"',
    'git log --grep="git push --force"', 'git commit -m "ban git push --force; use revert"',
    'grep -rn "push --force" docs/ # git push --force', "# git push --force\nls", HEREDOC_NOTE,
    "git fetch -f origin", "git config push.default current", "ssh-keygen -f key",
]

# ---- commit that skips the hooks ----------------------------------------------------------------
BASH["block"] += [
    "git commit --no-verify", 'git commit -m "wip" --no-verify', "git commit -n",
    'git commit -nm "wip"', 'git commit -anm "wip"', 'git commit -an -m "wip"',
    'git commit -m "wip" -n', "git commit --amend -n", "git -C . commit -nm x",
    "git add -u && git commit --no-verify -m x", 'git commit -m "$(cat msg.txt)" --no-verify',
    "git -c core.hooksPath=/dev/null commit -m x",
    'SKIP=pytest git commit -m "wip"', "SKIP=ruff,pytest FOO=1 git commit -m x",
    "env SKIP=pytest git commit -m x", 'SKIP=pytest bash -c "git commit -m x"',
    "export SKIP=pytest; git commit -m x", "export SKIP=pytest && git add -u && git commit -m x",
]
BASH["allow"] += [  # the text after -m is a message, not flags
    'git commit -m "fix -n flag handling"', 'git commit -m "document --no-verify ban"',
    'git commit -m "-n"', "git commit -m -n", "git commit -mn", 'git commit -am "nothing new"',
    'git commit --message "--no-verify is banned"', 'git commit --message="--no-verify is banned"',
    "git commit -F msg.txt", "git commit -uno -m x", "git commit --amend --no-edit",
    "git commit -m x -- -n", "git add -u && git commit -m wip", HEREDOC_COMMIT,
    "SKIP=pytest pre-commit run --all-files", "SKIP=pytest git status", "git log --oneline -n 5",
    "head -n 5 file && git commit -m x", "git status", "git stash", "git diff --no-index a b",
]

# ---- recursive rm of / or home ------------------------------------------------------------------
BASH["block"] += [
    "rm -rf /", "rm -fr /", "rm -r -f /", "rm -R /", "rm --recursive --force /", "rm -rf /*",
    "rm -rf --no-preserve-root /", "rm -rf ~", "rm -rf ~/", "rm -rf ~/*", "rm -rf $HOME",
    'rm -rf "$HOME"', "rm -rf ${HOME}", 'rm -rf "${HOME}/"', "rm -rf $HOME/*", f"rm -rf {HOME}",
    "rm -rf -- /", "rm -rf ./build /", "rm / -rf", "rm -vrf /", "sudo rm -rf /", "/bin/rm -rf /",
    "bash -c 'rm -rf ~'",
]
BASH["allow"] += [
    "rm -rf ./build", "rm -rf build/", "rm -rf /home/user/project/target", "rm notes.md",
    'rm -rf "$HOME/project/target"', "rm -rf ~/project/node_modules", "rm -f /tmp/x.log",
    'echo "rm -rf /"', "ls -R /", "grep -rf patterns.txt /etc/hosts",
]

# ---- docker volumes -----------------------------------------------------------------------------
BASH["block"] += [
    "docker compose down -v", "docker compose down --volumes", "docker compose down -vt 5",
    "docker compose down --remove-orphans -v", "docker compose -p stack down --volumes",
    "docker compose -f infra/docker-compose.yml down -v", "docker-compose down -v",
    "docker-compose -f a.yml down --volumes", "cd infra && docker compose down -v",
    "sudo docker compose down -v", "docker volume rm -f x y", "docker volume prune",
    "docker --context prod volume rm x", "docker system prune --volumes",
    "docker system prune -af --volumes",
]
BASH["allow"] += [
    "docker compose down service-vault", "docker compose down", "docker compose down -t 5",
    "docker compose down --remove-orphans", "docker compose down --volumes=false",
    "docker compose up -d", "docker compose -f docker-compose.dev.yml up -d service-v",
    "docker compose logs -f --tail 50 service-vault", 'docker run -v "$PWD":/app image down',
    "docker compose exec db psql -v ON_ERROR_STOP=1", "docker system prune -f",
    "docker system df --volumes", "docker volume ls", "docker volume inspect x",
    "docker volume create x", 'echo "docker compose down -v"',
]

# ---- .env files: no write, no read; the templates stay free -------------------------------------
BASH["block"] += [  # writes
    "echo K=v > .env", "echo K=v >.env", "echo K=v>.env", "echo K=v >> .env", "echo K=v >| .env",
    "echo K=v &> .env", "echo K=v 2> .env.local", "echo K=v > infra-local/.env", "> .env",
    'echo K=v > "$PWD/.env"', "cat a b > .env.production", "echo K=v | tee -a .env",
    "echo K=v | sudo tee -a infra-local/.env >/dev/null", "cp .env.example .env",
    "cp secrets/.env .", "mv /tmp/x .env", "mv .env .env.bak", "sed -i 's/a/b/' .env",
    "sed -Ei 's/a/b/' infra-local/.env", "perl -pi -e 's/a/b/' .env", "truncate -s 0 .env",
    "dd if=/dev/zero of=.env bs=1 count=1", "rm -f infra-local/.env.local", "touch .envrc",
    "make env && echo K=v >> .env", "bash -c 'echo K=v > .env'", "cat > .env <<EOF\nK=v\nEOF",
    'echo "$(date)" | tee logs/run.log .env.local',
]
BASH["block"] += [  # reads
    "cat .env", "cat infra-local/.env", "less .env.local", "head -n 3 .env", "tail .env.production",
    "grep KEY .env", "grep -n -e KEY infra-local/.env", "sed -n '1p' .env", "source .env",
    ". ./.env", "set -a; source infra-local/.env; set +a", "cat .envrc", "wc -l < .env",
    'echo "$(cat .env)"', "cp .env /tmp/env-backup", "diff .env .env.example",
    "timeout 30 cat .env", "sudo -u deploy cat .env", "sudo cp .env /srv/git", "xargs cat .env",
]
BASH["allow"] += [
    "cat .env.example", "head .env.sample", "grep KEY infra-local/.env.example",
    "source .env.template", "echo A=b > .env.example", "echo A=b >> infra-local/.env.example",
    "echo A=b | tee -a .env.sample", "cp .env.example .env.template", "rm .env.local.example",
    "sed -i 's/a/b/' .env.example", 'echo ".env" >> .gitignore', "grep -rn .env docs/",
    "git check-ignore -v .env", 'echo "write > .env by hand"', "echo x > env.txt",
    "echo x > src/config.env.ts", "cat src/env.py docs/dotenv.md", "ls -la .env 2>/dev/null",
    "test -f .env && echo present", "[ -f .env ] || echo missing", "sudo chmod 600 .env",
    # --env-file hands the file to the program without printing it: legitimate use
    "docker compose --env-file .env config", "uv run --env-file=.env pytest",
    "docker compose --env-file infra-local/.env.example up -d",
    "echo done >&2", "make build > build.log 2>&1",
]
FILE_TOOLS = ("Read", "Write", "Edit", "MultiEdit", "NotebookEdit")
FILES = {
    "block": ["/repo/.env", "/repo/.env.local", "/repo/infra/.env.production", "/repo/.envrc"],
    "allow": [
        "/repo/.env.example", "/repo/.env.sample", "/repo/infra-local/.env.template",
        "/repo/.env.local.example", "/repo/src/env.py", "/repo/.environment/readme.md",
    ],
}

# ---- branch, worktree, hard reset: ask the owner ------------------------------------------------
BASH["ask"] += [
    "git checkout -b x", "git checkout -B x origin/main", "git checkout -qb x",
    "git checkout --orphan x", "git switch -c x", "git switch -C x", "git switch --create x",
    "git switch --force-create x", "git branch x", "git branch x origin/main",
    "git branch -f x HEAD~1", "git branch --track x origin/x", "git branch -c old new",
    "git branch -D x",  # force-delete can drop unmerged commits
    "git branch -M old main",  # forced rename can overwrite a branch
    "git worktree add ../x", "git worktree add -b x ../x main", "git -C . worktree add ../x",
    "git reset --hard", "git reset HEAD~1 --hard", "git stash && git checkout -b x",
    "bash -c 'git switch -c x'",
]
BASH["block"] += ["git checkout -b x && git push --force"]  # block wins over ask
BASH["allow"] += [
    "git branch", "git branch -a", "git branch -r", "git branch -vv", "git branch --show-current",
    'git branch --list "feat/*"', "git branch --contains HEAD", "git branch --merged main",
    "git branch -d x",  # safe delete: git refuses when x holds unmerged commits
    "git branch -m old new", "git checkout main", "git checkout -- src/main.rs",
    "git checkout HEAD~1 -- file-b.txt", "git switch main", "git switch -", "git worktree list",
    "git worktree prune", "git reset", "git reset --soft HEAD~1", "git reset HEAD file.txt",
    "git stash pop", "git diff main...HEAD", "git show HEAD:README.md", 'echo "git reset --hard"',
]

# ---- parser robustness --------------------------------------------------------------------------
BASH["allow"] += [
    "", "ls", 'echo "unterminated', "echo $((1 + 2)) ${HOME:-x} $(date +%s)", "command -v git",
    "diff <(sort a) <(sort b) > out.txt", 'uv run pytest -k "not force" -n 4',
    "python3 - <<'PY'\nprint(\"rm -rf /\", \"git push --force\")\nPY",
    "cargo test -- --nocapture 2>&1 | tail -n 20",
]

# ---- commit without the pre-commit git hook: (expected, command, cwd under the scratch dir) -----
REPOS = {  # name -> (state of the pre-commit hook, core.hooksPath or "")
    "installed": ("exec", ""), "missing": ("none", ""), "not-executable": ("noexec", ""),
    "hookspath-installed": ("exec", ".githooks"), "hookspath-missing": ("none", ".githooks"),
}
IN_REPO = [
    ("block", "git commit -m x", "missing"), ("block", "git commit -m x", "missing/sub"),
    ("block", "git add -u && git commit -m x", "missing"),
    ("block", "git commit -m x", "not-executable"),
    ("block", "git commit -m x", "hookspath-missing"),
    ("block", "git -C {tmp}/missing commit -m x", "installed"),
    ("block", "cd {tmp}/missing && git commit -m x", "installed"),
    ("allow", "git commit -m x", "installed"), ("allow", "git commit -m x", "installed/sub"),
    ("allow", "git commit -m x", "hookspath-installed"),
    ("allow", "git -C {tmp}/installed commit -m x", "missing"),
    ("allow", "git status", "missing"), ("allow", "git log -n 3", "missing"),
    ("allow", "pre-commit install", "missing"),
    ("allow", "git commit -m x", "/"),  # not a repository: git refuses by itself
]


# The prefix copies settings.json keeps of the Bash rules (see the header of the guard).
ASK_RULES = (
    "git push * | git reset --hard* | git checkout -b * | git checkout -B * | git switch -c * | "
    "git switch -C * | git switch --create * | git worktree add *"
)
DENY_RULES = (
    "git push --force* | git push -f * | git commit --no-verify* | git commit -n * | "
    "docker compose down -v * | docker compose down --volumes* | docker volume rm * | "
    "docker volume prune * | docker system prune --volumes*"
)


def make_repo(tmp: Path, name: str, hook: str, hooks_path: str) -> None:
    repo = tmp / name
    subprocess.run(["git", "init", "-q", str(repo)], check=True, env=ENV)
    hooks = repo / (hooks_path or ".git/hooks")
    if hooks_path:
        subprocess.run(["git", "-C", str(repo), "config", "core.hooksPath", hooks_path], check=True)
    (repo / "sub").mkdir()
    hooks.mkdir(parents=True, exist_ok=True)
    if hook != "none":
        (hooks / "pre-commit").write_text("#!/bin/sh\n")
        (hooks / "pre-commit").chmod(0o755 if hook == "exec" else 0o644)


def verdict(payload: str, argv: list[str]) -> str:
    """Run the guard on one hook input: allow | block | ask | error(..)."""
    run = subprocess.run(argv, input=payload, capture_output=True, text=True, env=ENV)
    if run.returncode == 2:
        return "block" if run.stderr.strip() else "error(block without a reason)"
    if run.returncode != 0:
        return f"error(exit {run.returncode})"
    if not run.stdout:
        return "allow"
    try:
        out = json.loads(run.stdout)["hookSpecificOutput"]
        asked = out["hookEventName"] == "PreToolUse" and out["permissionDecision"] == "ask"
        return "ask" if asked and out["permissionDecisionReason"] else f"error({run.stdout})"
    except (ValueError, KeyError, TypeError):
        return f"error(unexpected stdout: {run.stdout})"


def hook_cases(tmp: Path) -> list[tuple[str, str, str, list[str]]]:
    """Every case as (expected, label, hook input, argv)."""

    def bash(command: object, cwd: str = "installed") -> str:
        call = {"tool_name": "Bash", "cwd": str(tmp / cwd), "tool_input": {"command": command}}
        return json.dumps(call)

    cases = [(want, f"Bash: {c!r}", bash(c), ARGV) for want, cmds in BASH.items() for c in cmds]
    for want, command, cwd in IN_REPO:
        command = command.replace("{tmp}", str(tmp))
        cases.append((want, f"Bash: {command!r} [cwd {cwd}]", bash(command, cwd), ARGV))
    for tool in FILE_TOOLS:
        key = "notebook_path" if tool == "NotebookEdit" else "file_path"
        for want, paths in FILES.items():
            # Edit sees every path; one blocked and one free path prove the other tools.
            for path in paths if tool == "Edit" else paths[:1]:
                payload = json.dumps({"tool_name": tool, "cwd": "/", "tool_input": {key: path}})
                cases.append((want, f"{tool}: {path}", payload, ARGV))
    grep = '{"tool_name": "Grep", "tool_input": {"pattern": ".env"}}'
    return cases + [  # the guard fails closed
        ("block", "hook input is not JSON", "not json", ARGV),
        ("block", "hook input has no tool_name", "{}", ARGV),
        ("block", "Bash command is not a string (the guard crashes)", bash(42), ARGV),
        ("block", "the guard script is missing", bash("ls"), ARGV[:-1] + [str(tmp / "gone.py")]),
        ("allow", "a tool the guard does not judge", grep, ARGV),
    ]


def settings_checks() -> dict[str, bool]:
    """Static checks: the bench cannot run Claude Code's own rule matcher."""
    deny, asked = PERMISSIONS["deny"], PERMISSIONS["ask"]
    matcher = ENTRIES[0]["matcher"].split("|")
    checks = {
        "the guard is the only PreToolUse handler for Bash": len(ENTRIES) == 1
        and len(ENTRIES[0]["hooks"]) == 1
        and Path(ARGV[-1]) == HERE / "pretooluse_guard.py",
        "the handler sets onFailure: block": HANDLER.get("onFailure") == "block",
        "the matcher covers Bash and every file tool": {"Bash", *FILE_TOOLS} <= set(matcher),
        "no permission-mode or bypass setting": not any(
            word in json.dumps(SETTINGS).lower()
            for word in ("permissionmode", "defaultmode", "bypass", "dangerously")
        ),
        "attribution is empty (no co-author trailer)": SETTINGS["attribution"]
        == {"commit": "", "pr": "", "sessionUrl": False},
    }
    for kind, rules, listed in (("ask", ASK_RULES, asked), ("deny", DENY_RULES, deny)):
        for rule in rules.split(" | "):
            checks[f"{kind} rule Bash({rule})"] = f"Bash({rule})" in listed
    for tool in ("Read", "Edit"):  # Read: file tools, Grep, Glob; Edit: NotebookEdit, redirections
        rules = [f"{tool}({pattern})" for pattern in (".env", ".env.*", ".envrc")]
        bases = [deny.index(rule) if rule in deny else -1 for rule in rules]
        carved = [r for r in deny if r.startswith(f"{tool}(!")]
        checks[f"deny {tool} on .env, .env.*, .envrc"] = min(bases) >= 0
        checks[f"{tool} carve-outs are exactly the three template patterns"] = sorted(carved) == [
            f"{tool}(!.env*.{kind})" for kind in ("example", "sample", "template")
        ]
        # A `!` rule only carves out of the rules listed BEFORE it.
        checks[f"{tool} carve-outs come after the rules they carve"] = all(
            deny.index(rule) > max(bases) for rule in carved
        )
    return checks


def main() -> int:
    # Scratch space next to the script, not in the system temp dir: the bench then behaves the
    # same on machines that forbid or wipe it.
    tmp = Path(tempfile.mkdtemp(prefix=".test-guard.", dir=HERE))
    try:
        for name, (hook, hooks_path) in REPOS.items():
            make_repo(tmp, name, hook, hooks_path)
        cases = hook_cases(tmp)
        with ThreadPoolExecutor(8) as pool:
            got = list(pool.map(lambda case: verdict(case[2], case[3]), cases))
    finally:
        shutil.rmtree(tmp)
    checks = settings_checks()
    failures = [
        f"expected {want:5} got {have:5}  {label}"
        for (want, label, _, _), have in zip(cases, got, strict=True)
        if want != have
    ] + [f"settings.json: {label}" for label, passed in checks.items() if not passed]
    for failure in failures:
        print(f"MISMATCH  {failure}")
    total = len(cases) + len(checks)
    outcome = f"{len(failures)} MISMATCH(ES) out of" if failures else "all"
    print(f"test-guard: {outcome} {total} cases{'' if failures else ' match'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
