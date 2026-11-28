//! Records the git commit the binary is built from, for its status endpoint: the replayer
//! logs it with each run, since the same experiment on changed code is a different result.

use std::process::Command;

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
