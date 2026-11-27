#!/usr/bin/env python3
"""PreToolUse guard, wired from .claude/settings.json. Proof: bash .claude/hooks/test-guard.sh

It stops an agent that takes a shortcut or makes a mistake; it is no defence against an
adversary. Accepted gaps: commands built at run time (`g=git; $g push -f`), script files, a
rewritten `.git/hooks/pre-commit`.

Who holds what
  THIS HOOK         rules whose trigger can sit anywhere in a command line (a flag, a +refspec,
                    a SKIP= prefix, a redirection, a nested `bash -c`) or that depend on the
                    state of the repository:
                      block  force push; commit that skips the hooks, or without the pre-commit
                             git hook installed; recursive rm of / or home; docker commands that
                             destroy volumes; anything that reads or changes a .env file
                      ask    branch / worktree creation, `git reset --hard`, any other push
  PERMISSION RULES  (settings.json) what a file path or a command PREFIX is enough for: the
                    allow list; Read/Edit deny rules on .env files, which also reach Grep, Glob
                    and @-mentions that never come here; a prefix copy of the simplest Bash
                    rules for a Claude Code too old for `onFailure: block`.

Protocol: exit 2 + stderr blocks; exit 0 + `permissionDecision: "ask"` JSON prompts the owner.
Any other exit code lets the call through without `onFailure`, so a crash here exits 2 too.
Decisions are taken on the WORDS of each command segment, never on substrings: a command quoted
as an argument (`echo "git push --force" > notes.md`) is data.
"""

import json
import os
import re
import sys


class Block(Exception):
    """The call must not run; the message tells the agent what to do instead."""


class Op(str):
    """An unquoted shell operator. A quoted ";" stays a plain word."""


class State:
    ask = ""  # first reason to prompt the owner; a block raises at once, so it always wins
    skip_exported = False  # `export SKIP=..` seen: it applies to the commands that follow
    start = cwd = ""  # cwd of the tool call, and after the literal `cd` segments seen so far


def ask(reason: str) -> None:
    State.ask = State.ask or reason


# --- lexer: shell source -> words and operators ------------------------------------------------

OPERATOR = re.compile(r"\n|;;?|&&|\|\||\|&?|&?>>?[&|]?|<<<|<[&>]?|[()&]")
# Heredoc bodies are data (a commit message, a Python script): drop them, keep the rest of the
# line that opens them, where a redirection may sit (`cat > .env <<EOF`).
HEREDOC = re.compile(
    r"(?<!<)<<-?[ \t]*(['\"]?)(\w+)\1([^\n]*)\n(?:.*?\n)?[ \t]*\2[ \t]*$", re.S | re.M
)


def closing(src: str, i: int) -> int:
    """Index of the ` or ) that closes the command substitution opened at src[i]."""
    if src[i] == "`":
        return src.find("`", i + 1) % (len(src) + 1)  # unterminated: up to the end
    depth = 0
    for end in range(i + 1, len(src)):
        depth += (src[end] == "(") - (src[end] == ")")
        if depth == 0:
            return end
    return len(src)


def lex(src: str) -> tuple[list[str], list[str]]:
    """Return (words and Op tokens, sources of the command substitutions met on the way)."""
    tokens, subs, word, quoted, i = [], [], None, False, 0
    while i < len(src):
        c = src[i]
        operator = None if quoted else OPERATOR.match(src, i)
        if c == "\\":
            kept = src[i + 1 : i + 2]
            if kept != "\n":  # backslash-newline joins two lines
                word = (word or "") + (c + kept if quoted and kept not in '"\\$`' else kept)
            i += 2
        elif c == '"':
            quoted, word, i = not quoted, word or "", i + 1
        elif c == "`" or src.startswith("$(", i):  # also inside double quotes
            end = closing(src, i)
            subs.append(src[i + 1 + (c == "$") : end])
            word, i = (word or "") + "$()", end + 1
        elif not quoted and c == "'":
            end = src.find("'", i + 1) % (len(src) + 1)
            word, i = (word or "") + src[i + 1 : end], end + 1
        elif not quoted and c == "#" and word is None:  # comment: an apostrophe in it is text
            i = src.find("\n", i) % (len(src) + 1)
        elif operator or (not quoted and c in " \t"):
            # The 2 of `2>` is a file descriptor, not a word.
            if word is not None and not (operator and word.isdigit() and operator[0][0] in "<>"):
                tokens.append(word)
            word = None
            if operator:
                tokens.append(Op(operator[0]))
            i = operator.end() if operator else i + 1
        else:
            word, i = (word or "") + c, i + 1
    return tokens + ([] if word is None else [word]), subs


def segments(tokens: list[str]):
    """Yield (words, redirection targets) for each simple command."""
    words, targets, redirect = [], [], None
    for tok in tokens:
        if isinstance(tok, Op) and ("<" in tok or ">" in tok):
            redirect = tok
        elif isinstance(tok, Op):
            yield words, targets
            words, targets, redirect = [], [], None
        elif redirect is None:
            words.append(tok)
        else:
            if not (redirect.endswith("&") and (tok.isdigit() or tok == "-")):  # `>&2`: no file
                targets.append(tok)
            redirect = None
    yield words, targets


# --- .env files --------------------------------------------------------------------------------

ENV_FILE = re.compile(r"\.env(\..*)?|\.envrc")
TEMPLATES = (".example", ".sample", ".template")  # .env.example, .env.local.example: free
# Commands that use the name or the metadata of a file, never its content.
NAME_ONLY = {"ls", "test", "[", "[[", "stat", "find", "echo", "printf", "export", "git", "chmod"}
PATTERN_FIRST = {"grep", "egrep", "fgrep", "rg", "sed", "awk", "perl"}  # 1st word: not a file


def is_env_file(path: str) -> bool:
    base = path.rstrip("/").rsplit("/", 1)[-1]
    return bool(ENV_FILE.fullmatch(base)) and not base.endswith(TEMPLATES)


def env_block(path: str, actor: str) -> Block:
    how = "Work from .env.example, or ask the owner to handle the real file by hand."
    return Block(f"'{path}' is a secrets file and '{actor}' would read or change it. {how}")


def check_env_args(name: str, args: list[str]) -> None:
    """A command that names a secrets file reads or writes it, unless it is name-only."""
    if name in NAME_ONLY:
        return
    is_pattern = name in PATTERN_FIRST
    for previous, arg in zip([""] + args, args, strict=False):
        # `--env-file` hands the file to a program without printing it: legitimate use.
        if previous == "--env-file" or arg.startswith("--env-file="):
            continue
        if is_pattern and not arg.startswith("-"):
            is_pattern = False  # `grep -r .env docs/`: here .env is the pattern
        elif is_env_file(arg) or is_env_file(arg.rpartition("=")[2]):  # also `dd of=.env`
            raise env_block(arg, name)


# --- rm, docker --------------------------------------------------------------------------------

DOCKER_VALUED = "-H --host -c --context --config -l --log-level".split()
COMPOSE_VALUED = "-f --file -p --project-name --profile --env-file --project-directory".split()


def drop_options(args: list[str], valued: list[str]) -> list[str]:
    """Skip the leading options, and the value of those listed in `valued`."""
    i = 0
    while i < len(args) and args[i].startswith("-") and args[i] != "-":
        i += 2 if args[i] in valued else 1
    return args[i:]


def check_rm(args: list[str]) -> None:
    recursive = any(a == "--recursive" or re.match(r"-[^-]*[rR]", a) for a in args)
    home = os.environ.get("HOME", "").rstrip("/")
    for target in args:
        path = re.sub(r"(/\.?\*|/\.|/)+$", "", re.sub(r"/+", "/", target))  # ~/ and ~/* are ~
        if recursive and target and path in ("", "~", "$HOME", "${HOME}", home):
            how = "Name the exact project directory to delete."
            raise Block(f"recursive rm of '{target}' would wipe the system or your home. {how}")


def check_docker(name: str, args: list[str]) -> None:
    sub = "compose"
    if name == "docker":
        args = drop_options(args, DOCKER_VALUED)
        sub, args = "".join(args[:1]), args[1:]
    if sub == "compose":
        args = drop_options(args, COMPOSE_VALUED)
    action = "".join([a for a in args if not a.startswith("-")][:1])
    volumes = any(a.startswith("--volumes") and a != "--volumes=false" for a in args)
    if sub == "compose" and args[:1] == ["down"]:
        volumes = volumes or any(re.match(r"-[^-t]*v", a) for a in args)  # -t takes a value
    destroys = (sub, action) in (("compose", "down"), ("system", "prune")) and volumes
    if destroys or (sub == "volume" and action in ("rm", "remove", "prune")):
        how = "Run it without the volumes; the owner removes volumes by hand."
        raise Block(f"'docker {sub} {action}' here deletes volumes, database data included. {how}")


# --- git ---------------------------------------------------------------------------------------

GIT_VALUED = "-C -c --git-dir --work-tree --namespace --config-env".split()
PUSH_VALUED = "-o --push-option --repo --receive-pack --exec".split()
COMMIT_VALUED = "--message --file --author --date --fixup --squash --cleanup --trailer".split()
CREATE_LONG = ("--orphan", "--create", "--force-create")
# Listing, safe delete (-d refuses unmerged work), rename, upstream settings: no prompt.
# -D, -M, -f, -c are absent on purpose: they drop, overwrite or copy a branch.
BRANCH_SAFE = tuple(
    "-l --list -a --all -r --remotes --show-current -v --verbose --contains --no-contains "
    "--merged --no-merged --points-at -d --delete -m --move -u --set-upstream-to "
    "--unset-upstream -h --help".split()
)
OWNER = "work stays on the current branch unless the owner asks otherwise."


def check_push(args: list[str]) -> None:
    for previous, arg in zip([""] + args, args, strict=False):
        # --force, --force-with-lease[=..], --force-if-includes; f in a cluster; a +refspec.
        # The value of an option (`-o +x`) is not a refspec.
        forced = arg.startswith(("+", "--force")) or re.match(r"-[^-o]*f", arg)
        if forced and previous not in PUSH_VALUED:
            how = "Push a new commit instead (git revert), or ask the owner."
            raise Block(f"force push ('{arg}') rewrites published history. {how}")
    ask("git push publishes commits: the owner approves every push.")


def require_precommit_hook(repo: str) -> None:
    import subprocess  # imported here: only a commit pays for it

    repo = repo if os.path.isdir(repo) else State.start
    # --git-path resolves worktrees, submodules and core.hooksPath, relative to `repo`.
    cmd = ["git", "-C", repo, "rev-parse", "--show-toplevel", "--git-path", "hooks/pre-commit"]
    try:
        found = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    except FileNotFoundError:
        return  # no git: the commit cannot run either
    if found.returncode != 0:
        return  # not a repository: git refuses the commit by itself
    top, hook = found.stdout.splitlines()
    hook = os.path.join(repo, hook)
    if not (os.path.isfile(hook) and os.access(hook, os.X_OK)):
        how = "Run 'pre-commit install', then commit again."
        raise Block(f"no executable pre-commit git hook in {top}: this commit skips it. {how}")


def check_commit(options: list[str], repo: str, bypass: str) -> None:
    takes_value = False
    for arg in options:
        if takes_value:  # the message of -m may itself be "-n"
            takes_value = False
        elif arg.startswith("--"):
            bypass = bypass or (arg if arg == "--no-verify" else "")
            takes_value = arg in COMMIT_VALUED
        elif arg.startswith("-"):
            # flags, then a letter taking a value (S and u take it glued), then that value
            flags, letter, glued = re.match(r"-([^mFCctSu]*)([mFCct]?)(.*)", arg, re.S).groups()
            bypass = bypass or (f"{arg} (-n is --no-verify)" if "n" in flags else "")
            takes_value = bool(letter) and not glued
    if bypass:
        how = "Fix what the hooks report and commit without it."
        raise Block(f"git commit with {bypass} skips the pre-commit hooks. {how}")
    require_precommit_hook(repo)


def check_git(args: list[str], skip: bool) -> None:
    repo, bypass = State.cwd, "SKIP=" if skip else ""
    while args and args[0].startswith("-"):
        if args[0] == "-C":
            repo = os.path.join(repo, "".join(args[1:2]))
        if args[0] == "-c" and "".join(args[1:2]).lower().startswith("core.hookspath="):
            bypass = "-c core.hooksPath"
        args = args[2 if args[0] in GIT_VALUED else 1 :]
    sub, args = "".join(args[:1]), args[1:]
    options = args[: args.index("--")] if "--" in args else args
    positional = [a for a in args if not a.startswith("-")]
    if sub == "push":
        check_push(args)
    elif sub == "commit":
        check_commit(options, repo, bypass)
    elif sub in ("checkout", "switch"):
        short = "-[^-]*[bB]" if sub == "checkout" else "-[^-]*[cC]"
        if any(a in CREATE_LONG or re.match(short, a) for a in options):
            ask(f"git {sub} creates a branch here: {OWNER}")
    elif sub == "branch":
        if positional and not any(a.startswith(BRANCH_SAFE) for a in args):
            ask(f"git branch creates, overwrites or force-deletes a branch here: {OWNER}")
    elif sub == "worktree" and positional[:1] == ["add"]:
        ask(f"git worktree add creates a worktree: {OWNER}")
    elif sub == "reset" and "--hard" in options:
        ask("git reset --hard discards uncommitted work for good: the owner confirms it.")


# --- one command segment -----------------------------------------------------------------------

KEYWORDS = {"{", "}", "!", "if", "then", "else", "elif", "do", "while", "until"}
WRAPPERS = set("sudo env command builtin exec nohup time nice timeout xargs".split())
SHELLS = {"bash", "sh", "zsh", "dash", "ksh"}
JUDGED = {"git", "rm", "docker", "docker-compose", "eval", "export", "cd"} | SHELLS
ASSIGNMENT = re.compile(r"[A-Za-z_]\w*\+?=")


def check_command(words: list[str], skip: bool) -> None:
    while words:  # peel what hides the command: keywords, VAR=value prefixes, wrappers
        assignment = ASSIGNMENT.match(words[0])
        head = "" if assignment else words[0].rsplit("/", 1)[-1]
        if not (assignment or head in WRAPPERS or head in KEYWORDS):
            break
        skip = skip or words[0].startswith("SKIP=")
        words = words[1:]
        if head in WRAPPERS:
            # Its options may take values (`sudo -u deploy`, `timeout 30`): resume at the first
            # command this guard judges, else at the first word that is not an option.
            known = [i for i, w in enumerate(words) if w in JUDGED]
            cut = known[0] if known else len(words) - len(drop_options(words, []))
            skip = skip or any(w.startswith("SKIP=") for w in words[:cut])
            check_env_args(head, words[:cut])  # what is skipped may still name a secrets file
            words = words[cut:]
    if not words:
        return
    name, args = words[0].rsplit("/", 1)[-1], words[1:]
    skip = skip or State.skip_exported
    if name == "git":
        check_git(args, skip)
    elif name == "rm":
        check_rm(args)
    elif name in ("docker", "docker-compose"):
        check_docker(name, args)
    elif name == "eval":
        analyze(" ".join(args), skip)
    elif name in SHELLS:
        scripts = [b for a, b in zip(args, args[1:], strict=False) if re.fullmatch("-[a-z]*c", a)]
        analyze("\n".join(scripts[:1]), skip)  # bash -c '..', bash -lc '..'
    elif name == "export":
        State.skip_exported |= any(a.split("=")[0] == "SKIP" for a in args)
    elif name == "cd" and args:  # so that `cd repo && git commit` checks the right repository
        State.cwd = os.path.join(State.cwd, os.path.expanduser(args[-1]))
    check_env_args(name, args)


def analyze(src: str, skip: bool = False) -> None:
    """Judge shell source. Nesting too deep to follow ends in RecursionError: fail closed."""
    tokens, subs = lex(HEREDOC.sub(r"\3", src))
    for sub in subs:
        analyze(sub, skip)
    for words, targets in segments(tokens):
        for target in filter(is_env_file, targets):
            raise env_block(target, "a redirection")
        check_command(words, skip)


def main() -> None:
    call = json.load(sys.stdin)
    tool, tool_input = call["tool_name"], call.get("tool_input") or {}
    if tool == "Bash":
        State.start = State.cwd = call.get("cwd") or os.getcwd()
        analyze(tool_input.get("command") or "")
    else:  # Read, Write, Edit, MultiEdit, NotebookEdit
        path = tool_input.get("file_path") or tool_input.get("notebook_path") or ""
        if is_env_file(path):
            raise env_block(path, tool)
    if State.ask:
        decision = {"permissionDecision": "ask", "permissionDecisionReason": State.ask}
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse"} | decision}))


if __name__ == "__main__":
    try:
        main()
    except Exception as failure:  # fail closed: a call the guard cannot judge does not run
        reason = failure if isinstance(failure, Block) else f"the guard failed on it ({failure!r})"
        print(f"BLOCKED: {reason}", file=sys.stderr)
        sys.exit(2)
