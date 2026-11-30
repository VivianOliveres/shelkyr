#!/usr/bin/env bash
# Test of the Rust half of scripts/mutate-diff.sh, on a throwaway crate in a throwaway git
# repository. Slow (it compiles), so it is not a pre-commit hook for every commit: it runs
# when mutate-diff.sh changes, and through `just test-mutate`.
# Needs cargo and cargo-mutants. Exit code: 0 all cases as expected, 1 a mismatch, 2 cannot run.
set -uo pipefail

here=$(cd "$(dirname "$0")" && pwd)
cargo mutants --version >/dev/null 2>&1 || { echo "cannot run: cargo-mutants is missing" >&2; exit 2; }

# Scratch under Shelkyr's state directory, never /tmp or /var/tmp (CLAUDE.md).
mkdir -p "$HOME/.local/state/shelkyr/test-mutate-diff" || exit 2
repo=$(mktemp -d "$HOME/.local/state/shelkyr/test-mutate-diff/run.XXXXXX") || exit 2
trap 'rm -rf "$repo"' EXIT
cd "$repo" || exit 2
git init -q -b main .
commit() { git add -A && git -c user.name=test -c user.email=test@example.invalid commit -qm "$1"; }

# The crate sits in a subdirectory: a diff taken from the repository root has paths that
# cargo-mutants cannot match, and the run would pass with nothing tested.
mkdir -p scripts service-demo/src
cp "$here/mutate-diff.sh" scripts/
printf 'target/\nmutants.out*/\n.env\n' >.gitignore
printf '[package]\nname = "service-demo"\nversion = "0.1.0"\nedition = "2021"\n' >service-demo/Cargo.toml
cat >service-demo/src/lib.rs <<'RS'
pub fn add(a: i32, b: i32) -> i32 {
    a + b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_sums() {
        assert_eq!(add(2, 3), 5);
    }
}
RS
commit init

failures=0
expect() { # name, expected exit code, texts the output must contain
  local name=$1 want=$2 out rc needle missing=""
  shift 2
  out=$(scripts/mutate-diff.sh 2>&1)
  rc=$?
  for needle in "$@"; do [[ "$out" == *"$needle"* ]] || missing+=" '$needle'"; done
  if [[ $rc -eq $want && -z "$missing" ]]; then
    echo "ok: $name"
  else
    echo "MISMATCH: $name: exit $rc (want $want), output lacks:${missing:- nothing}"
    printf '%s\n' "$out" | tail -15 | sed 's/^/    /'
    failures=$((failures + 1))
  fi
}

# A report, not a gate: a mutant not killed is listed and the exit code stays 0.
missed="not killed, on a changed line (missed):"

sed -i '3a\\npub fn double(a: i32) -> i32 {\n    a * 2\n}' service-demo/src/lib.rs
expect "untested function in a tracked file is reported" 0 "$missed" "double"
commit "add double"

printf 'pub fn triple(a: i32) -> i32 {\n    a * 3\n}\n' >service-demo/src/extra.rs
sed -i '1i pub mod extra;' service-demo/src/lib.rs
expect "untested function in an untracked file is reported" 0 "$missed" "triple"
commit "add triple"

sed -i 's/assert_eq!(add(2, 3), 5);/assert_eq!(add(2, 3), 5);\n        assert_eq!(add(-2, 3), 1);/' service-demo/src/lib.rs
expect "a change with nothing to mutate passes" 0 "mutate-diff (rust)"

sed -i 's/    a + b/    b + a/' service-demo/src/lib.rs
expect "a changed line covered by a test passes" 0 "mutate-diff (rust)"

# A crate that compiles in a file from outside its directory, as service-anomaly-detector
# does with the replayer's schema: the copy must hold that file, or nothing builds. The
# function is left untested so that its survivor proves it was mutated.
mkdir -p shared
printf '42\n' >shared/answer.txt
cat >>service-demo/src/lib.rs <<'RS'

pub fn answer_len() -> usize {
    include_str!("../../shared/answer.txt").trim().len()
}
RS
expect "a crate reading a file outside its directory is mutated" 0 "$missed" "answer_len"
commit "add answer_len"

# A gitignored file (the env file holds secrets) never reaches the copy: the demo's own test,
# run by cargo-mutants inside the copy only, fails the baseline if it is there. The change
# carries a tested function: with no mutant on a changed line, no baseline would run.
printf 'SHELKYR_DEMO_SECRET=not-a-real-one\n' >.env
cat >>service-demo/src/lib.rs <<'RS'

pub fn twice(a: i32) -> i32 {
    a * 2
}

#[cfg(test)]
mod copy_tests {
    #[test]
    fn twice_doubles() {
        assert_eq!(super::twice(4), 8);
    }

    #[test]
    fn the_ignored_env_file_is_not_in_the_copy() {
        let env = concat!(env!("CARGO_MANIFEST_DIR"), "/../.env");
        assert!(!std::path::Path::new(env).exists(), "{env} was copied");
    }
}
RS
expect "a gitignored .env is absent from the copy" 0 "caught"
commit "add twice"

# Any other exit of cargo-mutants is a tool failure: here its baseline, the unmutated tests,
# fails (exit 4).
cat >>service-demo/src/lib.rs <<'RS'

pub fn halve(a: i32) -> i32 {
    a / 2
}

#[cfg(test)]
mod failing_tests {
    #[test]
    fn halve_is_wrong() {
        assert_eq!(super::halve(4), 3);
    }
}
RS
expect "a failing baseline is a tool failure" 2 "cargo-mutants failed"

if (( failures )); then echo "test-mutate-diff: $failures mismatch(es)"; exit 1; fi
echo "test-mutate-diff: all cases as expected"
