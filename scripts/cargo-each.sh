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

IFS=';' read -r -a steps <<<"$commands"
while IFS= read -r crate; do
  for step in "${steps[@]}"; do
    echo "== $crate: cargo $step"
    # Word splitting of $step is intended: it is a cargo argument list.
    # shellcheck disable=SC2086
    (cd "$crate" && cargo $step)
  done
done <<<"$crates"
