#!/usr/bin/env bash
# Mutation testing on the lines changed since a git ref (default: HEAD, i.e. uncommitted work).
# Usage: scripts/mutate-diff.sh [<base-ref>]
# Python: mutmut through pipelines/src/devtools/mutate_diff.py. Rust: cargo-mutants --in-diff,
# once per cargo workspace. Proof for the Rust half: scripts/test-mutate-diff.sh
# Both tools mutate a copy; the fingerprint check below proves the working tree is untouched.
# Rust: the copy is of the whole repository (tracked and untracked files, not the ignored
# ones), and cargo-mutants runs --in-place inside it. Its own copy holds the workspace alone,
# and a crate may compile in a file from outside it (service-anomaly-detector reads the
# replayer's schema).
# A report, not a gate (.claude/decisions/testing.md): the mutants not killed are listed.
# Exit code: 0 the tools ran, whatever survived; 2 a tool failed or the working tree changed.
set -uo pipefail

base=${1:-HEAD}
root=$(git rev-parse --show-toplevel) || exit 2
cd "$root" || exit 2
git rev-parse --verify --quiet "$base^{commit}" >/dev/null || { echo "unknown ref: $base" >&2; exit 2; }

fingerprint() { { git status --porcelain; git diff; git diff --cached; } | sha256sum; }
before=$(fingerprint)
status=0

changed() { { git diff --name-only "$base" -- "$@"; git ls-files --others --exclude-standard -- "$@"; } | sort -u; }

if [[ -n "$(changed 'pipelines/src/*.py')" ]]; then
  (cd pipelines && uv run python src/devtools/mutate_diff.py "$base") || status=2
else
  echo "mutate-diff (python): no change under pipelines/src since $base"
fi

# cargo-mutants matches diff paths against the cargo workspace it runs in, so each workspace
# gets its own diff with paths relative to its root. Untracked files are appended as
# "new file" diffs through `git diff --no-index`, which does not touch the index.
workspace_diff() {
  git diff --relative "$base" -- '*.rs'
  git ls-files --others --exclude-standard -- '*.rs' | while IFS= read -r file; do
    git diff --no-index -- /dev/null "$file" || true   # exit 1 only means "they differ"
  done
}

workspace_of() {
  local dir manifest
  dir=$(dirname "$1")
  while [[ "$dir" != "." && ! -f "$dir/Cargo.toml" ]]; do dir=$(dirname "$dir"); done
  [[ -f "$dir/Cargo.toml" ]] || return 0
  manifest=$(cd "$dir" && cargo locate-project --workspace --message-format plain) || return 0
  dirname "$manifest"
}

# The files git would show, as they are now: what the build reads, without target/ or .venv/.
copy_repository() {
  local into=$1
  mkdir -p "$into" || return 1
  git ls-files -z --cached --others --exclude-standard --deduplicate |
    while IFS= read -r -d '' file; do
      [[ -e "$file" || -L "$file" ]] && printf '%s\0' "$file"   # skip a deleted tracked file
    done |
    xargs -0 -r cp -a --parents -t "$into"
}

# One `cargo test` at a time on this host: every Rust crate's database tests share the test
# Postgres cluster, where sqlx names each test database after the test, so two runs at once
# drop each other's databases (and a mutant looks killed by mistake). Waits, saying so. The
# lock is released when the script exits; cargo is run with the descriptor closed, so no
# process it leaves behind keeps it. Its twin is in the other script that runs cargo tests
# (scripts/cargo-each.sh, scripts/mutate-diff.sh); tests/contract.rs of service-anomaly-detector
# holds the two equal.
take_rust_test_lock() {
  local dir=${SHELKYR_PIPELINE_LOCK_DIR:-$HOME/.local/state/shelkyr/locks}
  command -v flock >/dev/null || { echo "flock is missing (util-linux)" >&2; return 1; }
  mkdir -p "$dir" || return 1
  exec {rust_test_lock_fd}>"$dir/rust-test-database.lock" || return 1
  if ! flock -n "$rust_test_lock_fd"; then
    echo "waiting for $dir/rust-test-database.lock: another cargo test or mutation run holds it" >&2
    flock "$rust_test_lock_fd" || return 1
  fi
}

# A heading and the lines of a cargo-mutants list file, when it has any.
list() { [[ -s "$2" ]] || return 0; echo "$1"; sed 's/^/  /' "$2"; }

rust_files=$(changed '*.rs')
if [[ -z "$rust_files" ]]; then
  echo "mutate-diff (rust): no .rs change since $base"
elif ! cargo mutants --version >/dev/null 2>&1; then
  echo "mutate-diff (rust): cargo-mutants is missing: cargo install --locked cargo-mutants" >&2
  status=2
else
  # Scratch lives under Shelkyr's state directory, never /tmp or /var/tmp (CLAUDE.md). A run
  # killed by SIGKILL leaves its copy behind (about 1 GB once built): each run removes the
  # copies more than a day old first.
  scratch_root="$HOME/.local/state/shelkyr/mutate-diff"
  mkdir -p "$scratch_root" || exit 2
  find "$scratch_root" -mindepth 1 -maxdepth 1 -name 'run.*' -mmin +1440 -exec rm -rf {} +
  scratch=$(mktemp -d "$scratch_root/run.XXXXXX") || exit 2
  trap 'rm -rf "$scratch"' EXIT
  workspaces=$(while IFS= read -r file; do workspace_of "$file"; done <<<"$rust_files" | sort -u)
  copy_repository "$scratch/tree" || status=2
  take_rust_test_lock || exit 2
  while IFS= read -r workspace; do
    [[ -n "$workspace" ]] || continue
    echo "mutate-diff (rust): $workspace"
    (cd "$workspace" && workspace_diff) >"$scratch/changes.diff"
    # mutants.out goes outside the workspace so the working tree stays as it was.
    rm -rf "$scratch/out"
    copied="$scratch/tree/${workspace#"$root"}"
    (cd "$copied" && cargo mutants --in-place --in-diff "$scratch/changes.diff" --output "$scratch/out" {rust_test_lock_fd}>&-)
    # Exit codes, from the cargo-mutants documentation: 0 all caught, 2 mutants missed,
    # 3 timeouts, 1 usage, 4 baseline tests failing, 5 and 6 unusable diff, 70 internal.
    case $? in
      0) ;;
      2|3)
        list "not killed, on a changed line (missed):" "$scratch/out/mutants.out/missed.txt"
        list "not killed, on a changed line (timeout):" "$scratch/out/mutants.out/timeout.txt" ;;
      *) echo "mutate-diff (rust): cargo-mutants failed in $workspace" >&2; status=2 ;;
    esac
  done <<<"$workspaces"
fi

if [[ "$(fingerprint)" != "$before" ]]; then
  echo "mutate-diff: THE WORKING TREE CHANGED during the run; inspect 'git status' and 'git diff'" >&2
  exit 2
fi
exit "$status"
