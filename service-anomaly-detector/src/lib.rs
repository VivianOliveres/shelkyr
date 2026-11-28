//! `service-anomaly-detector`, a skeleton: it consumes the replay topic, follows the replay
//! protocol (start, rows, end) and reports what it received on its status endpoint. It
//! detects nothing yet and writes nothing to Postgres
//! (`.claude/decisions/architecture.md`, 2026-11-27, delivery C).

pub mod api;
pub mod config;
pub mod consumer;
pub mod message;
pub mod tracker;

/// Crate version and the git commit it was built from (`build.rs`): `0.1.0+<commit>`, with
/// `.dirty` when the crate or the schema had uncommitted changes.
pub const BUILD_VERSION: &str = concat!(
    env!("CARGO_PKG_VERSION"),
    "+",
    env!("SHELKYR_BUILD_GIT_COMMIT")
);
