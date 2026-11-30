//! Records the git commit the binary is built from, for its status endpoint: the replayer
//! logs it with each run, since the same experiment on changed code is a different result.
//!
//! And refuses to build when sqlx's `DATABASE_URL` is set to a database that is not
//! Shelkyr's. sqlx reads that unprefixed name twice: its query macros at compile time (unless
//! `SQLX_OFFLINE`), and `#[sqlx::test]`'s harness when the tests run, which `cargo test` does
//! with the environment of the build. The shell of this machine exports another project's
//! `DATABASE_URL`, and the crate's `.cargo/config.toml` only replaces it for cargo run from
//! the crate's directory: from elsewhere (`--manifest-path`), this check is what stops it.
//! It refuses even with `SQLX_OFFLINE`, since the tests would still connect.

use std::process::Command;

/// The rule of the service itself, compiled here too: one definition.
#[allow(dead_code)]
#[path = "src/isolation.rs"]
mod isolation;

fn require_shelkyr_database() {
    println!("cargo:rerun-if-env-changed=DATABASE_URL");
    println!("cargo:rerun-if-env-changed=SQLX_OFFLINE");
    let Ok(url) = std::env::var("DATABASE_URL") else {
        // Unset: the macros read .sqlx/, and the database tests refuse to start.
        return;
    };
    if let Some(problem) = isolation::database_url_problem(&url) {
        eprintln!(
            "service-anomaly-detector: refusing to build with DATABASE_URL set to a database \
             that is not Shelkyr's: {problem}. sqlx would connect to it at compile or test \
             time. Run cargo from service-anomaly-detector/ (its .cargo/config.toml sets the \
             test cluster), or through `just test-rust`."
        );
        std::process::exit(1);
    }
}

/// The files the binary is built from, relative to the crate: a change to one marks the
/// build dirty.
const SOURCES: [&str; 2] = [".", "../pipelines/src/replayer/replay_message.avsc"];

fn git(args: &[&str]) -> Option<String> {
    let output = Command::new("git").args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8(output.stdout)
        .ok()
        .map(|text| text.trim().to_owned())
}

fn main() {
    require_shelkyr_database();
    let commit = git(&["rev-parse", "--short=12", "HEAD"]);
    // --no-optional-locks: `git status` must not rewrite the index, or every build would
    // trigger the next one through the index watched below.
    let mut status_args = vec!["--no-optional-locks", "status", "--porcelain", "--"];
    status_args.extend(SOURCES);
    let dirty = git(&status_args).is_some_and(|changes| !changes.is_empty());
    let version = match commit {
        Some(commit) if dirty => format!("{commit}.dirty"),
        Some(commit) => commit,
        None => "unknown".to_owned(),
    };
    println!("cargo:rustc-env=SHELKYR_BUILD_GIT_COMMIT={version}");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=Cargo.toml");
    println!("cargo:rerun-if-changed=Cargo.lock");
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=tests");
    println!("cargo:rerun-if-changed={}", SOURCES[1]);
    // The database tests embed the migrations (`#[sqlx::test(migrations = ...)]`).
    println!("cargo:rerun-if-changed=../infra-local/migrations");
    for watched in ["HEAD", "index"] {
        if let Some(path) = git(&["rev-parse", "--git-path", watched]) {
            println!("cargo:rerun-if-changed={path}");
        }
    }
    if let Some(reference) = git(&["symbolic-ref", "-q", "HEAD"]) {
        if let Some(path) = git(&["rev-parse", "--git-path", &reference]) {
            println!("cargo:rerun-if-changed={path}");
        }
    }
}
