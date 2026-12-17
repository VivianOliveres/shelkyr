//! `service-anomaly-detector`: it consumes the replay topic, follows the replay protocol
//! (start, rows, end), runs the detector the experiment selects and writes its detections to
//! Postgres, and reports the run on its status endpoint. Its detectors are the skeleton,
//! which detects nothing (`.claude/decisions/architecture.md`, 2026-11-27, delivery C), the
//! fixed-rate detector, a clock that reads no telemetry (`docs/scoring.md`), and a static
//! threshold on the business KPIs (`static_threshold.rs`) and a robust z-score on the
//! resource KPIs of each component (`robust_z.rs`, with its rise rules in `rise.rs`, its
//! minimum deviation in `min_deviation.rs`, whose spreads are a normal state read from
//! Postgres, and its three network rules: on the trace spans, the gap of a call in
//! `edge_gap.rs` and the share of a tier in `tier_share.rs`; on the log lines, the drop of a
//! component's line count in `log_count_drop.rs`), grouped into one detection per episode
//! (`grouping.rs`).

pub mod api;
pub mod config;
pub mod consumer;
pub mod detector;
pub mod edge_gap;
pub mod grouping;
pub mod isolation;
pub mod log_count_drop;
pub mod log_share_drop;
pub mod message;
pub mod min_deviation;
pub mod restart_silence;
pub mod rise;
pub mod robust_z;
pub mod rule_levels;
pub mod rule_readings;
pub mod static_threshold;
pub mod store;
pub mod tier_share;
pub mod tracker;

/// Crate version and the git commit it was built from (`build.rs`): `0.1.0+<commit>`, with
/// `.dirty` when the crate or the schema had uncommitted changes.
pub const BUILD_VERSION: &str = concat!(
    env!("CARGO_PKG_VERSION"),
    "+",
    env!("SHELKYR_BUILD_GIT_COMMIT")
);
