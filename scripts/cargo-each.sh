#!/usr/bin/env bash
# Run cargo subcommands once per crate that owns one of the given files.
# Usage: cargo-each.sh "<cmd1>;<cmd2>" <file>...   e.g. "fmt --check;clippy --all-targets -- -D warnings"
# pre-commit passes changed files; a crate is the nearest directory holding a Cargo.toml.
set -euo pipefail

commands=$1
shift

crate_of() {
  local dir
  dir=$(dirname "$1")
  while [[ "$dir" != "." && "$dir" != "/" ]]; do
    if [[ -f "$dir/Cargo.toml" ]]; then
      printf '%s\n' "$dir"
      return
    fi
    dir=$(dirname "$dir")
  done
  if [[ -f "Cargo.toml" ]]; then printf '.\n'; fi
}

crates=$(for file in "$@"; do crate_of "$file"; done | sort -u)
[[ -z "$crates" ]] && exit 0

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

IFS=';' read -r -a steps <<<"$commands"
rust_test_lock_fd=
for step in "${steps[@]}"; do
  if [[ "${step%% *}" == test && -z "$rust_test_lock_fd" ]]; then
    take_rust_test_lock
  fi
done
while IFS= read -r crate; do
  for step in "${steps[@]}"; do
    echo "== $crate: cargo $step"
    # Word splitting of $step is intended: it is a cargo argument list.
    # shellcheck disable=SC2086
    if [[ -n "$rust_test_lock_fd" ]]; then
      (cd "$crate" && cargo $step {rust_test_lock_fd}>&-)
    else
      (cd "$crate" && cargo $step)
    fi
  done
done <<<"$crates"
