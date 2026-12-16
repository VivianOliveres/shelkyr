//! The replay protocol (the `replay` skill): which run is current, what it has received,
//! whether it is done, and what its detector decided.
//!
//! The tracker is a pure function of the messages it is given, in their order, of the outcome
//! of the writes it is told about and of the normal state it is handed: no clock, no I/O. The service's clock is the latest
//! `available_time` of the current run; the run's detector sees it after each telemetry row.
//!
//! The topic holds one replay run at a time: the replayer's reset deletes its records, and a
//! run's start message is the first one after it (`pipelines/src/replayer/broker.py`). Only
//! the messages of the run whose start message was processed last count. Any other message
//! is ignored and counted: one of another run (its start message did not decode, or it was
//! read before any start) and one of the current run after its end marker. Neither happens in
//! a correct replay, so the replayer's wait step fails a run whose `ignored` is not 0.
//!
//! A run is in error when its experiment configures no detector this service knows, when the
//! normal state its detector needs was not read before its first row, or when a write of its
//! detections failed. Its detector then stops, and it is never reported done: its rows are not
//! all committed, or it detected nothing because it could not.

use serde::Serialize;
use serde_json::Value as Json;

use crate::detector::{Detector, parse_config};
use crate::message::{
    Payload, ReplayEnd, ReplayMessage, ReplayStart, SCHEMA_SHA256, Signal, SignalCounts,
};
use crate::min_deviation::{NormalStateRequest, SeriesSpreads};
use crate::rule_levels::{LevelTable, RuleLevelsRequest};

/// One row of the `detection` table (`infra-local/migrations/000003_detection.up.sql`).
#[derive(Clone, Debug, PartialEq)]
pub struct Detection {
    pub replay_run_id: String,
    pub experiment_id: String,
    /// Order of emission within the run, from 0.
    pub sequence: i64,
    pub stage: &'static str,
    /// The replay clock when the detector decided: epoch ms UTC.
    pub detected_at_ms: i64,
    /// None for a system-level detection.
    pub component: Option<String>,
    pub score: Option<f64>,
    pub evidence: Json,
}

/// The current replay run: the last start message processed.
#[derive(Clone, Debug, PartialEq)]
pub struct Run {
    pub experiment_id: String,
    pub experiment_name: String,
    pub replay_run_id: String,
    /// The offset of its start message on the replay topic.
    pub start_offset: i64,
    pub window_start_ms: i64,
    pub counts: SignalCounts,
    pub latest_available_time_ms: i64,
    /// The counts of the end marker, once it has been processed.
    pub expected: Option<SignalCounts>,
    pub detector: Detector,
    /// The sequence of the next detection.
    next_sequence: i64,
    /// Detections the store reported committed.
    pub detections: u64,
    /// The first error of the run: a configuration refused or a write failed.
    pub error: Option<String>,
    /// Closed to writes in the database (`scoring`, `done` or `failed`) at its start:
    /// followed, never written.
    pub read_only: bool,
}

impl Run {
    fn new(offset: i64, message: &ReplayMessage, start: &ReplayStart) -> Self {
        let config = parse_config(&start.experiment_config);
        let error = config
            .as_ref()
            .err()
            .map(|error| format!("configuration: {error}"));
        let config = config.ok().flatten();
        Self {
            experiment_id: message.experiment_id.clone(),
            experiment_name: start.experiment_name.clone(),
            replay_run_id: message.replay_run_id.clone(),
            start_offset: offset,
            window_start_ms: start.window_start_ms,
            counts: SignalCounts::default(),
            latest_available_time_ms: message.available_time_ms,
            expected: None,
            detector: Detector::new(config.as_ref(), start.window_start_ms),
            next_sequence: 0,
            detections: 0,
            error,
            read_only: false,
        }
    }

    /// The end marker and every message before it are processed.
    pub fn done(&self) -> bool {
        self.expected.is_some()
    }

    fn see(&mut self, message: &ReplayMessage) {
        // The stream never goes back in available time; the clock does not either.
        self.latest_available_time_ms =
            self.latest_available_time_ms.max(message.available_time_ms);
    }

    /// The version of the normal state the detector still waits for, if any.
    fn normal_state_missing(&self) -> Option<String> {
        let spreads = self
            .detector
            .normal_state_needed()
            .map(|needed| needed.version);
        spreads.or_else(|| {
            self.detector
                .rule_levels_needed()
                .map(|needed| needed.version)
        })
    }

    /// The detector's decisions on the telemetry row `message`, at the current clock, in their
    /// order; none once the run is in error, nor for a run read without writing. A detector
    /// still waiting for its normal state puts the run in error: it would decide without it.
    fn detect(&mut self, message: &ReplayMessage) -> Vec<Detection> {
        if self.error.is_some() || self.read_only {
            return Vec::new();
        }
        if let Some(version) = self.normal_state_missing() {
            self.error = Some(format!(
                "normal state {version} was not handed to the detector before the first row of \
                 the run"
            ));
            return Vec::new();
        }
        let fired = self
            .detector
            .observe(self.latest_available_time_ms, message);
        fired
            .into_iter()
            .map(|fired| {
                let sequence = self.next_sequence;
                self.next_sequence += 1;
                Detection {
                    replay_run_id: self.replay_run_id.clone(),
                    experiment_id: self.experiment_id.clone(),
                    sequence,
                    stage: self.detector.stage(),
                    detected_at_ms: fired.detected_at_ms,
                    component: fired.component,
                    score: None,
                    evidence: fired.evidence,
                }
            })
            .collect()
    }
}

/// A signal whose received count differs from the end marker's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mismatch {
    pub signal: Signal,
    pub received: u64,
    pub expected: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IgnoreReason {
    /// Of another run than the current one, or before any start message.
    OtherRun,
    /// Of the current run, after its end marker: the protocol publishes nothing there.
    AfterEnd,
}

/// What a start message replaced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Started {
    /// The run that was current and had not received its end marker.
    pub superseded: Option<String>,
    /// Counted since the previous start (or the process start), then reset.
    pub decode_errors_before: u64,
    pub ignored_before: u64,
}

/// What processing one message did, for the caller to log and act on.
#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    Started(Started),
    Counted {
        signal: Signal,
        /// Rows of the current run so far, every signal.
        total: u64,
        /// To write, in this order, before the next message is processed.
        detections: Vec<Detection>,
    },
    Ended {
        mismatches: Vec<Mismatch>,
    },
    Ignored(IgnoreReason),
}

/// The state of the service under replay, in memory only.
#[derive(Debug, Default)]
pub struct Tracker {
    run: Option<Run>,
    /// Since the current run started, or since the process started before any run.
    decode_errors: u64,
    ignored: u64,
}

impl Tracker {
    /// `offset` is the message's offset on the replay topic.
    pub fn apply(&mut self, offset: i64, message: &ReplayMessage) -> Outcome {
        match &message.payload {
            Payload::Start(start) => self.start(offset, message, start),
            Payload::Row(row) => self.on_current_run(message, |run| {
                run.counts.increment(row.signal());
                Outcome::Counted {
                    signal: row.signal(),
                    total: run.counts.total(),
                    detections: run.detect(message),
                }
            }),
            Payload::End(end) => self.on_current_run(message, |run| Outcome::Ended {
                mismatches: close(run, end),
            }),
        }
    }

    /// A detection of run `replay_run_id` is committed.
    pub fn record_committed(&mut self, replay_run_id: &str) {
        if let Some(run) = self.current_mut(replay_run_id) {
            run.detections += 1;
        }
    }

    /// Run `replay_run_id` was closed to writes in the database at its start:
    /// its rows stay as they are, and its detector writes nothing.
    pub fn record_read_only(&mut self, replay_run_id: &str) {
        if let Some(run) = self.current_mut(replay_run_id) {
            run.read_only = true;
        }
    }

    /// The normal state the detector of run `replay_run_id` must be handed before its first
    /// row, while it is the current run and has not been handed it.
    pub fn normal_state_needed(&self, replay_run_id: &str) -> Option<NormalStateRequest> {
        self.run
            .as_ref()
            .filter(|run| run.replay_run_id == replay_run_id)
            .and_then(|run| run.detector.normal_state_needed())
    }

    /// The normal state of run `replay_run_id` was read: its detector holds it from now.
    pub fn record_normal_state(&mut self, replay_run_id: &str, spreads: SeriesSpreads) {
        if let Some(run) = self.current_mut(replay_run_id) {
            run.detector.load_normal_state(spreads);
        }
    }

    /// The levels the detector of run `replay_run_id` must be handed before its first row,
    /// while it is the current run and has not been handed them.
    pub fn rule_levels_needed(&self, replay_run_id: &str) -> Option<RuleLevelsRequest> {
        self.run
            .as_ref()
            .filter(|run| run.replay_run_id == replay_run_id)
            .and_then(|run| run.detector.rule_levels_needed())
    }

    /// The levels of run `replay_run_id` were read: its detector holds them from now.
    pub fn record_rule_levels(&mut self, replay_run_id: &str, levels: LevelTable) {
        if let Some(run) = self.current_mut(replay_run_id) {
            run.detector.load_rule_levels(levels);
        }
    }

    /// A write for run `replay_run_id` failed: the run is in error. The first error is kept.
    pub fn record_failure(&mut self, replay_run_id: &str, error: String) {
        if let Some(run) = self.current_mut(replay_run_id) {
            run.error.get_or_insert(error);
        }
    }

    fn current_mut(&mut self, replay_run_id: &str) -> Option<&mut Run> {
        self.run
            .as_mut()
            .filter(|run| run.replay_run_id == replay_run_id)
    }

    /// An undecodable message. Returns the count since the current run started.
    pub fn record_decode_error(&mut self) -> u64 {
        self.decode_errors += 1;
        self.decode_errors
    }

    pub fn run(&self) -> Option<&Run> {
        self.run.as_ref()
    }

    pub fn ignored(&self) -> u64 {
        self.ignored
    }

    pub fn decode_errors(&self) -> u64 {
        self.decode_errors
    }

    pub fn status(&self, build_version: &'static str) -> Status {
        let run = self.run.as_ref();
        Status {
            build_version,
            experiment_id: run.map(|run| run.experiment_id.clone()),
            replay_run_id: run.map(|run| run.replay_run_id.clone()),
            done: run.is_some_and(|run| run.done() && run.error.is_none()),
            latest_available_time_ms: run.map(|run| run.latest_available_time_ms),
            start_offset: run.map(|run| run.start_offset),
            schema_sha256: SCHEMA_SHA256.as_str(),
            counts: run.map(|run| run.counts).unwrap_or_default(),
            expected_counts: run.and_then(|run| run.expected),
            counts_match: run.and_then(|run| run.expected.map(|expected| expected == run.counts)),
            decode_errors: self.decode_errors,
            ignored: self.ignored,
            detections: run.map_or(0, |run| run.detections),
            error: run.and_then(|run| run.error.clone()),
        }
    }

    fn start(&mut self, offset: i64, message: &ReplayMessage, start: &ReplayStart) -> Outcome {
        let superseded = self
            .run
            .take()
            .filter(|run| !run.done())
            .map(|run| run.replay_run_id);
        let outcome = Outcome::Started(Started {
            superseded,
            decode_errors_before: std::mem::take(&mut self.decode_errors),
            ignored_before: std::mem::take(&mut self.ignored),
        });
        self.run = Some(Run::new(offset, message, start));
        outcome
    }

    fn on_current_run(
        &mut self,
        message: &ReplayMessage,
        process: impl FnOnce(&mut Run) -> Outcome,
    ) -> Outcome {
        let current = self
            .run
            .as_mut()
            .filter(|run| run.replay_run_id == message.replay_run_id);
        let reason = match current {
            Some(run) if !run.done() => {
                run.see(message);
                return process(run);
            }
            Some(_) => IgnoreReason::AfterEnd,
            None => IgnoreReason::OtherRun,
        };
        self.ignored += 1;
        Outcome::Ignored(reason)
    }
}

fn close(run: &mut Run, end: &ReplayEnd) -> Vec<Mismatch> {
    run.expected = Some(end.counts);
    Signal::ALL
        .into_iter()
        .map(|signal| Mismatch {
            signal,
            received: run.counts.get(signal),
            expected: end.counts.get(signal),
        })
        .filter(|mismatch| mismatch.received != mismatch.expected)
        .collect()
}

/// The body of `GET /status`: what the replayer's wait step reads.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Status {
    /// Crate version and git commit: `0.1.0+<commit>[.dirty]`.
    pub build_version: &'static str,
    /// Null until the first start message.
    pub experiment_id: Option<String>,
    pub replay_run_id: Option<String>,
    /// True once the end marker of this run and every message before it are processed, and
    /// every detection of the run is committed. Never true while `error` is set.
    pub done: bool,
    /// The service's clock: epoch milliseconds, UTC.
    pub latest_available_time_ms: Option<i64>,
    /// The offset of this run's start message on the replay topic: the replayer compares it
    /// with the offset its reset returned, which proves the run was read from its first
    /// message. Null until the first start message.
    pub start_offset: Option<i64>,
    /// `message::SCHEMA_SHA256`: the schema this build decodes with.
    pub schema_sha256: &'static str,
    pub counts: SignalCounts,
    /// The end marker's counts: null until it is processed.
    pub expected_counts: Option<SignalCounts>,
    /// Null until the end marker; false is an error of the run.
    pub counts_match: Option<bool>,
    pub decode_errors: u64,
    pub ignored: u64,
    /// `detection` rows of this run committed so far; 0 before the first start message.
    pub detections: u64,
    /// Null while the run is well; else what went wrong, for a human: its configuration was
    /// refused or a write failed. Set once and kept until the next start message.
    pub error: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::{MetricContainer, Row, TraceSpan};
    use crate::min_deviation::SeriesSpreads;

    const WINDOW_START: i64 = 1_614_823_200_000;
    const WINDOW_END: i64 = WINDOW_START + 300_000;

    fn envelope(run: &str, available_ms: i64, payload: Payload) -> ReplayMessage {
        ReplayMessage {
            experiment_id: "8704edb991a5ef24".into(),
            replay_run_id: run.into(),
            event_time_ms: available_ms,
            available_time_ms: available_ms,
            payload,
        }
    }

    fn start(run: &str) -> ReplayMessage {
        let start = ReplayStart {
            experiment_name: "skeleton".into(),
            experiment_config: r#"{"detector":{"algorithm":"skeleton"},"name":"skeleton"}"#.into(),
            window_start_ms: WINDOW_START,
        };
        envelope(run, WINDOW_START, Payload::Start(start))
    }

    fn metric(run: &str, available_ms: i64) -> ReplayMessage {
        let row = MetricContainer {
            timestamp: available_ms / 1000,
            cmdb_id: "Tomcat01".into(),
            kpi_name: "OSLinux-CPU_CPU_CPUCpuUtil".into(),
            value: 37.5,
        };
        envelope(run, available_ms, Payload::Row(Row::MetricContainer(row)))
    }

    fn span(run: &str, available_ms: i64) -> ReplayMessage {
        let row = TraceSpan {
            timestamp: available_ms,
            cmdb_id: "IG01".into(),
            parent_id: "f2c1b0e7a9d84c3b".into(),
            span_id: "1a2b3c4d5e6f7081".into(),
            trace_id: "9e8d7c6b5a493827".into(),
            duration: 250,
        };
        envelope(run, available_ms, Payload::Row(Row::TraceSpan(row)))
    }

    fn end(run: &str, metric_container: u64, trace_span: u64) -> ReplayMessage {
        let counts = SignalCounts {
            metric_container,
            trace_span,
            ..SignalCounts::default()
        };
        envelope(run, WINDOW_END, Payload::End(ReplayEnd { counts }))
    }

    fn started() -> Outcome {
        Outcome::Started(Started {
            superseded: None,
            decode_errors_before: 0,
            ignored_before: 0,
        })
    }

    #[test]
    fn status_before_any_start_has_no_run() {
        let status = Tracker::default().status("0.1.0+test");
        assert_eq!(
            status,
            Status {
                build_version: "0.1.0+test",
                experiment_id: None,
                replay_run_id: None,
                done: false,
                latest_available_time_ms: None,
                start_offset: None,
                schema_sha256: SCHEMA_SHA256.as_str(),
                counts: SignalCounts::default(),
                expected_counts: None,
                counts_match: None,
                decode_errors: 0,
                ignored: 0,
                detections: 0,
                error: None,
            }
        );
    }

    #[test]
    fn start_sets_the_ids_and_the_clock() {
        let mut tracker = Tracker::default();
        assert_eq!(tracker.apply(0, &start("run-a")), started());
        let status = tracker.status("v");
        assert_eq!(status.experiment_id.as_deref(), Some("8704edb991a5ef24"));
        assert_eq!(status.replay_run_id.as_deref(), Some("run-a"));
        assert_eq!(status.latest_available_time_ms, Some(WINDOW_START));
        assert!(!status.done);
        let run = tracker.run().unwrap();
        assert_eq!(run.experiment_name, "skeleton");
        assert_eq!(run.window_start_ms, WINDOW_START);
    }

    #[test]
    fn start_offset_is_the_offset_of_the_current_run_s_start() {
        let mut tracker = Tracker::default();
        tracker.apply(1_661_054, &start("run-a"));
        tracker.apply(1_661_055, &span("run-a", WINDOW_START + 1));
        assert_eq!(tracker.status("v").start_offset, Some(1_661_054));
        tracker.apply(1_735_301, &start("run-b"));
        assert_eq!(tracker.status("v").start_offset, Some(1_735_301));
    }

    #[test]
    fn rows_are_counted_per_signal_and_move_the_clock() {
        let mut tracker = Tracker::default();
        tracker.apply(0, &start("run-a"));
        let first = tracker.apply(0, &metric("run-a", WINDOW_START + 1_000));
        assert_eq!(
            first,
            Outcome::Counted {
                signal: Signal::MetricContainer,
                total: 1,
                detections: vec![],
            }
        );
        tracker.apply(0, &span("run-a", WINDOW_START + 2_000));
        let last = tracker.apply(0, &span("run-a", WINDOW_START + 3_000));
        assert_eq!(
            last,
            Outcome::Counted {
                signal: Signal::TraceSpan,
                total: 3,
                detections: vec![],
            }
        );
        let status = tracker.status("v");
        assert_eq!(status.counts.metric_container, 1);
        assert_eq!(status.counts.trace_span, 2);
        assert_eq!(status.latest_available_time_ms, Some(WINDOW_START + 3_000));
        assert!(!status.done);
    }

    #[test]
    fn clock_never_goes_back() {
        let mut tracker = Tracker::default();
        tracker.apply(0, &start("run-a"));
        tracker.apply(0, &metric("run-a", WINDOW_START + 5_000));
        tracker.apply(0, &metric("run-a", WINDOW_START + 4_000));
        let status = tracker.status("v");
        assert_eq!(status.latest_available_time_ms, Some(WINDOW_START + 5_000));
    }

    #[test]
    fn end_with_matching_counts_closes_the_run() {
        let mut tracker = Tracker::default();
        tracker.apply(0, &start("run-a"));
        tracker.apply(0, &metric("run-a", WINDOW_START + 1_000));
        tracker.apply(0, &span("run-a", WINDOW_START + 2_000));
        let outcome = tracker.apply(0, &end("run-a", 1, 1));
        assert_eq!(outcome, Outcome::Ended { mismatches: vec![] });
        let status = tracker.status("v");
        assert!(status.done);
        assert_eq!(status.counts_match, Some(true));
        assert_eq!(status.expected_counts, Some(status.counts));
        assert_eq!(status.latest_available_time_ms, Some(WINDOW_END));
    }

    #[test]
    fn end_with_a_count_mismatch_is_done_and_reports_it() {
        let mut tracker = Tracker::default();
        tracker.apply(0, &start("run-a"));
        tracker.apply(0, &span("run-a", WINDOW_START + 2_000));
        let outcome = tracker.apply(0, &end("run-a", 0, 3));
        assert_eq!(
            outcome,
            Outcome::Ended {
                mismatches: vec![Mismatch {
                    signal: Signal::TraceSpan,
                    received: 1,
                    expected: 3
                }]
            }
        );
        let status = tracker.status("v");
        assert!(status.done);
        assert_eq!(status.counts_match, Some(false));
        assert_eq!(status.expected_counts.unwrap().trace_span, 3);
        assert_eq!(status.counts.trace_span, 1);
    }

    #[test]
    fn message_after_the_end_is_ignored_and_counted() {
        let mut tracker = Tracker::default();
        tracker.apply(0, &start("run-a"));
        tracker.apply(0, &end("run-a", 0, 0));
        let outcome = tracker.apply(0, &span("run-a", WINDOW_END));
        assert_eq!(outcome, Outcome::Ignored(IgnoreReason::AfterEnd));
        let second_end = tracker.apply(0, &end("run-a", 0, 1));
        assert_eq!(second_end, Outcome::Ignored(IgnoreReason::AfterEnd));
        let status = tracker.status("v");
        assert_eq!(status.ignored, 2);
        assert_eq!(status.counts.trace_span, 0);
        assert_eq!(status.counts_match, Some(true));
    }

    #[test]
    fn message_of_another_run_is_ignored_and_counted() {
        let mut tracker = Tracker::default();
        tracker.apply(0, &start("run-a"));
        tracker.apply(0, &span("run-a", WINDOW_START + 1));
        assert_eq!(
            tracker.apply(0, &span("run-b", WINDOW_START)),
            Outcome::Ignored(IgnoreReason::OtherRun)
        );
        assert_eq!(
            tracker.apply(0, &end("run-b", 0, 1)),
            Outcome::Ignored(IgnoreReason::OtherRun)
        );
        let status = tracker.status("v");
        assert_eq!(status.ignored, 2);
        assert_eq!(status.replay_run_id.as_deref(), Some("run-a"));
        assert_eq!(status.counts.trace_span, 1);
        assert!(!status.done, "the end marker of another run closes nothing");
    }

    #[test]
    fn message_before_any_start_is_ignored_and_counted() {
        let mut tracker = Tracker::default();
        assert_eq!(
            tracker.apply(0, &metric("run-a", WINDOW_START)),
            Outcome::Ignored(IgnoreReason::OtherRun)
        );
        let status = tracker.status("v");
        assert_eq!(status.ignored, 1);
        assert_eq!(status.replay_run_id, None);
    }

    #[test]
    fn start_after_ignored_messages_switches_to_the_new_run() {
        let mut tracker = Tracker::default();
        tracker.apply(0, &start("run-a"));
        tracker.apply(0, &end("run-a", 0, 0));
        tracker.apply(0, &metric("run-b", WINDOW_START));
        tracker.apply(0, &start("run-b"));
        tracker.apply(0, &metric("run-b", WINDOW_START));
        assert_eq!(
            tracker.apply(0, &end("run-b", 1, 0)),
            Outcome::Ended { mismatches: vec![] }
        );
        let status = tracker.status("v");
        assert_eq!(status.replay_run_id.as_deref(), Some("run-b"));
        assert_eq!(status.counts.metric_container, 1);
        assert_eq!(status.ignored, 0, "a start resets the problem counts");
        assert!(status.done);
    }

    #[test]
    fn second_start_supersedes_an_open_run_and_resets_the_state() {
        let mut tracker = Tracker::default();
        tracker.apply(0, &start("run-a"));
        tracker.apply(0, &span("run-a", WINDOW_START + 1_000));
        tracker.record_decode_error();
        let outcome = tracker.apply(0, &start("run-b"));
        assert_eq!(
            outcome,
            Outcome::Started(Started {
                superseded: Some("run-a".into()),
                decode_errors_before: 1,
                ignored_before: 0,
            })
        );
        let status = tracker.status("v");
        assert_eq!(status.replay_run_id.as_deref(), Some("run-b"));
        assert_eq!(status.counts, SignalCounts::default());
        assert_eq!(status.decode_errors, 0);
        assert_eq!(status.latest_available_time_ms, Some(WINDOW_START));
    }

    #[test]
    fn start_after_a_closed_run_supersedes_nothing() {
        let mut tracker = Tracker::default();
        tracker.apply(0, &start("run-a"));
        tracker.apply(0, &end("run-a", 0, 0));
        tracker.apply(0, &span("run-a", WINDOW_END));
        let outcome = tracker.apply(0, &start("run-b"));
        assert_eq!(
            outcome,
            Outcome::Started(Started {
                superseded: None,
                decode_errors_before: 0,
                ignored_before: 1,
            })
        );
        assert_eq!(tracker.status("v").ignored, 0);
    }

    #[test]
    fn ignored_and_decode_errors_are_read_back() {
        let mut tracker = Tracker::default();
        tracker.apply(0, &start("run-a"));
        tracker.apply(0, &end("run-a", 0, 0));
        tracker.apply(0, &span("run-a", WINDOW_END));
        tracker.apply(0, &span("run-a", WINDOW_END));
        tracker.record_decode_error();
        tracker.record_decode_error();
        tracker.record_decode_error();
        assert_eq!((tracker.ignored(), tracker.decode_errors()), (2, 3));
    }

    #[test]
    fn decode_errors_are_counted_in_the_status() {
        let mut tracker = Tracker::default();
        tracker.apply(0, &start("run-a"));
        assert_eq!(tracker.record_decode_error(), 1);
        assert_eq!(tracker.record_decode_error(), 2);
        tracker.apply(0, &span("run-a", WINDOW_START));
        let status = tracker.status("v");
        assert_eq!(status.decode_errors, 2);
        assert_eq!(status.counts.trace_span, 1);
    }

    #[test]
    fn status_serialises_to_the_documented_shape() {
        let mut tracker = Tracker::default();
        tracker.apply(0, &start("run-a"));
        tracker.apply(0, &span("run-a", WINDOW_START + 1));
        tracker.apply(0, &end("run-a", 0, 1));
        let json = serde_json::to_value(tracker.status("0.1.0+abc")).unwrap();
        let counts = serde_json::json!({
            "metric_app": 0, "metric_container": 0, "log_service": 0, "trace_span": 1
        });
        assert_eq!(
            json,
            serde_json::json!({
                "build_version": "0.1.0+abc",
                "experiment_id": "8704edb991a5ef24",
                "replay_run_id": "run-a",
                "done": true,
                "latest_available_time_ms": WINDOW_END,
                "start_offset": 0,
                "schema_sha256": SCHEMA_SHA256.as_str(),
                "counts": counts,
                "expected_counts": counts,
                "counts_match": true,
                "decode_errors": 0,
                "ignored": 0,
                "detections": 0,
                "error": null,
            })
        );
    }

    const EVERY_MINUTE: &str =
        r#"{"detector":{"algorithm":"fixed_rate","anchor":"epoch","period_s":60},"name":"x"}"#;

    fn start_with(run: &str, experiment_config: &str) -> ReplayMessage {
        let start = ReplayStart {
            experiment_name: "x".into(),
            experiment_config: experiment_config.into(),
            window_start_ms: WINDOW_START,
        };
        envelope(run, WINDOW_START, Payload::Start(start))
    }

    /// The one detection of `outcome`, None when it has none.
    fn detection_of(outcome: Outcome) -> Option<Detection> {
        match outcome {
            Outcome::Counted { mut detections, .. } => {
                assert!(detections.len() <= 1, "{detections:?}");
                detections.pop()
            }
            other => panic!("expected Counted, got {other:?}"),
        }
    }

    #[test]
    fn fixed_rate_run_detects_with_the_run_s_ids_in_sequence() {
        let mut tracker = Tracker::default();
        tracker.apply(0, &start_with("run-a", EVERY_MINUTE));
        assert_eq!(
            detection_of(tracker.apply(1, &span("run-a", WINDOW_START + 59_999))),
            None
        );
        let first = detection_of(tracker.apply(2, &span("run-a", WINDOW_START + 60_000))).unwrap();
        assert_eq!(
            first,
            Detection {
                replay_run_id: "run-a".into(),
                experiment_id: "8704edb991a5ef24".into(),
                sequence: 0,
                stage: "fixed_rate",
                detected_at_ms: WINDOW_START + 60_000,
                component: None,
                score: None,
                evidence: serde_json::json!({
                    "tick": "2021-03-04T02:01:00.000Z", "period_s": 60, "anchor": "epoch"
                }),
            }
        );
        let second = detection_of(tracker.apply(3, &metric("run-a", WINDOW_START + 200_000)));
        let second = second.unwrap();
        assert_eq!(
            (second.sequence, second.detected_at_ms),
            (1, WINDOW_START + 200_000)
        );
    }

    #[test]
    fn detector_sees_the_replay_clock_not_a_late_message_s_time() {
        let mut tracker = Tracker::default();
        tracker.apply(0, &start_with("run-a", EVERY_MINUTE));
        tracker.apply(1, &span("run-a", WINDOW_START + 30_000));
        // Out of order: the clock stays at its maximum, and that is when it fires.
        tracker.apply(2, &span("run-a", WINDOW_START + 70_000));
        let late = tracker.apply(3, &span("run-a", WINDOW_START + 20_000));
        assert_eq!(detection_of(late), None);
    }

    #[test]
    fn detection_is_never_emitted_on_the_start_or_the_end_marker() {
        let mut tracker = Tracker::default();
        // The window starts on a tick, the end marker is five ticks later.
        assert_eq!(
            tracker.apply(0, &start_with("run-a", EVERY_MINUTE)),
            started()
        );
        let ended = tracker.apply(1, &end("run-a", 0, 0));
        assert_eq!(ended, Outcome::Ended { mismatches: vec![] });
        assert_eq!(tracker.status("v").detections, 0);
    }

    /// A run of the edge gap rule that has read a minute of slow calls into Tomcat01 on two
    /// edges, the minute from the window's start, detecting nothing yet.
    fn slow_minute_read() -> Tracker {
        use crate::edge_gap::tests::{EDGE_GAP_EXPERIMENT, IG01, IG02, calls, in_order};
        let mut tracker = Tracker::default();
        tracker.apply(0, &start_with("run-a", EDGE_GAP_EXPERIMENT));
        let mut spans = calls((IG01, "Tomcat01"), WINDOW_START, (0, 10), 600);
        spans.extend(calls((IG02, "Tomcat01"), WINDOW_START, (100, 10), 600));
        for (offset, message) in (1..).zip(in_order(spans)) {
            assert_eq!(detection_of(tracker.apply(offset, &message)), None);
        }
        tracker
    }

    #[test]
    fn the_end_marker_never_judges_the_minute_still_open() {
        let minute_end = WINDOW_START + 60_000;
        let mut tracker = slow_minute_read();
        let counts = SignalCounts {
            trace_span: 40,
            ..SignalCounts::default()
        };
        let marker = envelope("run-a", minute_end, Payload::End(ReplayEnd { counts }));
        let ended = tracker.apply(100, &marker);
        assert_eq!(ended, Outcome::Ended { mismatches: vec![] });
        assert!(tracker.status("v").done);
        // A row at the same instant would have closed the minute and named Tomcat01.
        let mut tracker = slow_minute_read();
        let row = detection_of(tracker.apply(100, &metric("run-a", minute_end))).unwrap();
        assert_eq!(
            (row.detected_at_ms, row.component.as_deref(), row.sequence),
            (minute_end, Some("Tomcat01"), 0)
        );
    }

    /// A tracker of a log count drop run that has read two lines of apache01 in its first
    /// minute and closed it: the second minute, open, has no line.
    fn lines_then_silence() -> Tracker {
        use crate::log_count_drop::tests::LOG_COUNT_DROP_EXPERIMENT;
        lines_then_silence_of(LOG_COUNT_DROP_EXPERIMENT)
    }

    /// `lines_then_silence` with the experiment `config`.
    fn lines_then_silence_of(config: &str) -> Tracker {
        use crate::log_count_drop::tests::{APACHE01, written};
        let mut tracker = Tracker::default();
        tracker.apply(0, &start_with("run-a", config));
        let mut messages = written(WINDOW_START, 0, &[(APACHE01, 2)]);
        messages.push(metric("run-a", WINDOW_START + 60_000));
        for (offset, message) in (1..).zip(messages) {
            assert_eq!(detection_of(tracker.apply(offset, &message)), None);
        }
        tracker
    }

    #[test]
    fn the_end_marker_never_judges_a_minute_of_the_log_count_drop() {
        let minute_end = WINDOW_START + 120_000;
        let mut tracker = lines_then_silence();
        let counts = SignalCounts {
            metric_container: 1,
            log_service: 2,
            ..SignalCounts::default()
        };
        let marker = envelope("run-a", minute_end, Payload::End(ReplayEnd { counts }));
        let ended = tracker.apply(100, &marker);
        assert_eq!(ended, Outcome::Ended { mismatches: vec![] });
        assert!(tracker.status("v").done);
        // A row at the same instant would have closed the silent minute and named apache01.
        let mut tracker = lines_then_silence();
        let row = detection_of(tracker.apply(100, &metric("run-a", minute_end))).unwrap();
        assert_eq!(
            (row.detected_at_ms, row.component.as_deref(), row.sequence),
            (minute_end, Some("apache01"), 0)
        );
    }

    #[test]
    fn the_end_marker_never_judges_a_minute_of_the_gated_log_count_drop() {
        use crate::log_count_drop::tests::LOG_COUNT_DROP_EXPERIMENT;
        let mut config: serde_json::Value =
            serde_json::from_str(LOG_COUNT_DROP_EXPERIMENT).unwrap();
        config["detector"]["log_count_drop"]["gate"] = serde_json::json!({
            "components": ["Tomcat01"], "log_name": "localhost_access_log", "ratio": 0.5});
        let config = config.to_string();
        let minute_end = WINDOW_START + 120_000;
        let mut tracker = lines_then_silence_of(&config);
        let counts = SignalCounts {
            metric_container: 1,
            log_service: 2,
            ..SignalCounts::default()
        };
        let marker = envelope("run-a", minute_end, Payload::End(ReplayEnd { counts }));
        let ended = tracker.apply(100, &marker);
        assert_eq!(ended, Outcome::Ended { mismatches: vec![] });
        assert!(tracker.status("v").done);
        assert_eq!(tracker.status("v").detections, 0);
        // A row at the same instant would have closed the silent minute and named apache01,
        // with the gate in its evidence.
        let mut tracker = lines_then_silence_of(&config);
        let row = detection_of(tracker.apply(100, &metric("run-a", minute_end))).unwrap();
        assert_eq!(
            (row.detected_at_ms, row.component.as_deref(), row.sequence),
            (minute_end, Some("apache01"), 0)
        );
        assert_eq!(row.evidence["gate_ratio"], serde_json::json!(0.5));
    }

    #[test]
    fn several_detections_of_one_row_take_consecutive_sequences_in_their_order() {
        use crate::edge_gap::tests::{IG01, IG02};
        use crate::tier_share::tests::served;
        let config = r#"{"detector":{"agreeing_series":2,"agreement_minutes":3,"algorithm":"robust_z","episode_key":"component_family","families":{"cpu":["_JVM_CPULoad"]},"min_history_minutes":30,"min_points":10,"quiet_minutes":15,"tier_share":{"family":"network","min_points":2,"min_tier_spans":2,"tiers":{"ig":["IG01","IG02"],"tomcat":["Tomcat01","Tomcat02"]},"window_minutes":2,"z_min":1.0},"window_minutes":60,"z_min":10.0},"name":"x"}"#;
        let mut tracker = Tracker::default();
        tracker.apply(0, &start_with("run-a", config));
        // Server spans per minute: shares of 1/2 then of 2/3 and 1/3, then IG02 and Tomcat01
        // serve nothing.
        let minutes: [[(&str, u32); 4]; 3] = [
            [(IG01, 1), (IG02, 1), ("Tomcat01", 1), ("Tomcat02", 1)],
            [(IG01, 1), (IG02, 2), ("Tomcat01", 2), ("Tomcat02", 1)],
            [(IG01, 3), (IG02, 0), ("Tomcat01", 0), ("Tomcat02", 3)],
        ];
        let spans = (0..3).zip(minutes).flat_map(|(minute, counts)| {
            let start = WINDOW_START + i64::from(minute) * 60_000;
            served(start, usize::try_from(minute).unwrap() * 100, &counts)
        });
        for (offset, message) in (1..).zip(spans) {
            assert_eq!(detection_of(tracker.apply(offset, &message)), None);
        }
        let closing = tracker.apply(100, &metric("run-a", WINDOW_START + 180_000));
        let Outcome::Counted { detections, .. } = closing else {
            panic!("expected Counted, got {closing:?}");
        };
        let written: Vec<(i64, Option<&str>)> = detections
            .iter()
            .map(|detection| (detection.sequence, detection.component.as_deref()))
            .collect();
        assert_eq!(written, [(0, Some(IG02)), (1, Some("Tomcat01"))]);
    }

    #[test]
    fn a_new_start_resets_the_sequence_and_the_schedule() {
        let mut tracker = Tracker::default();
        tracker.apply(0, &start_with("run-a", EVERY_MINUTE));
        tracker.apply(1, &span("run-a", WINDOW_START + 60_000));
        tracker.record_committed("run-a");
        tracker.apply(2, &start_with("run-a", EVERY_MINUTE));
        assert_eq!(tracker.status("v").detections, 0);
        let again = detection_of(tracker.apply(3, &span("run-a", WINDOW_START + 60_000)));
        assert_eq!(again.map(|detection| detection.sequence), Some(0));
    }

    #[test]
    fn committed_detections_are_counted_in_the_status_of_their_run_only() {
        let mut tracker = Tracker::default();
        tracker.apply(0, &start_with("run-a", EVERY_MINUTE));
        tracker.record_committed("run-a");
        tracker.record_committed("run-a");
        tracker.record_committed("run-old");
        assert_eq!(tracker.status("v").detections, 2);
    }

    #[test]
    fn unknown_algorithm_puts_the_run_in_error_and_never_done() {
        let mut tracker = Tracker::default();
        let config = r#"{"detector":{"algorithm":"fixed_rte"},"name":"x"}"#;
        tracker.apply(0, &start_with("run-a", config));
        let detection = detection_of(tracker.apply(1, &span("run-a", WINDOW_START + 600_000)));
        assert_eq!(detection, None);
        tracker.apply(2, &end("run-a", 0, 1));
        let status = tracker.status("v");
        let error = status.error.unwrap();
        assert!(error.starts_with("configuration: "), "{error}");
        assert!(error.contains("unknown variant `fixed_rte`"), "{error}");
        assert!(!status.done, "a run in error is never done");
        assert_eq!(
            status.counts_match,
            Some(true),
            "the counts are still reported as they are"
        );
    }

    #[test]
    fn experiment_without_a_detector_section_is_not_an_error() {
        let mut tracker = Tracker::default();
        tracker.apply(0, &start_with("run-a", r#"{"name":"publish-only"}"#));
        tracker.apply(1, &span("run-a", WINDOW_START + 600_000));
        tracker.apply(2, &end("run-a", 0, 1));
        let status = tracker.status("v");
        assert_eq!(status.error, None);
        assert!(status.done);
    }

    #[test]
    fn failed_write_puts_the_run_in_error_stops_its_detector_and_keeps_the_first_error() {
        let mut tracker = Tracker::default();
        tracker.apply(0, &start_with("run-a", EVERY_MINUTE));
        tracker.record_failure("run-a", "detection 0 not written: refused".into());
        tracker.record_failure("run-a", "a later failure".into());
        tracker.record_failure("run-old", "of another run".into());
        let detection = detection_of(tracker.apply(1, &span("run-a", WINDOW_START + 60_000)));
        assert_eq!(detection, None, "a run in error writes nothing more");
        tracker.apply(2, &end("run-a", 0, 1));
        let status = tracker.status("v");
        assert_eq!(
            status.error.as_deref(),
            Some("detection 0 not written: refused")
        );
        assert!(!status.done);
    }

    #[test]
    fn read_only_run_detects_nothing_and_is_done_at_its_end() {
        let mut tracker = Tracker::default();
        tracker.apply(0, &start_with("run-a", EVERY_MINUTE));
        tracker.record_read_only("run-old");
        let still = detection_of(tracker.apply(1, &span("run-a", WINDOW_START + 60_000)));
        assert!(still.is_some(), "another run's state changes nothing here");
        tracker.record_read_only("run-a");
        let detection = detection_of(tracker.apply(2, &span("run-a", WINDOW_START + 120_000)));
        assert_eq!(detection, None);
        tracker.apply(3, &end("run-a", 0, 2));
        let status = tracker.status("v");
        assert!(status.done);
        assert_eq!(status.error, None);
    }

    #[test]
    fn a_new_start_clears_the_error_of_the_previous_run() {
        let mut tracker = Tracker::default();
        tracker.apply(0, &start_with("run-a", EVERY_MINUTE));
        tracker.record_failure("run-a", "refused".into());
        tracker.apply(1, &start_with("run-b", EVERY_MINUTE));
        assert_eq!(tracker.status("v").error, None);
    }

    const SR_UNDER_95_TWICE: &str = r#"{"detector":{"algorithm":"static_threshold","consecutive_minutes":2,"quiet_minutes":15,"sr_min":95},"name":"x"}"#;

    /// The business KPI row of `service` for the minute starting `minute` minutes after the
    /// window's start, available at its end.
    fn app(run: &str, service: &str, minute: i64, sr: f64) -> ReplayMessage {
        let event = WINDOW_START + minute * 60_000;
        let row = crate::message::MetricApp {
            timestamp: event / 1000,
            rr: sr,
            sr,
            cnt: 40,
            mrt: 120.0,
            tc: service.into(),
        };
        let mut message = envelope(run, event + 60_000, Payload::Row(Row::MetricApp(row)));
        message.event_time_ms = event;
        message
    }

    #[test]
    fn static_threshold_run_detects_system_level_with_no_score() {
        let mut tracker = Tracker::default();
        tracker.apply(0, &start_with("run-a", SR_UNDER_95_TWICE));
        let first = tracker.apply(1, &app("run-a", "ServiceTest3", 0, 50.0));
        assert_eq!(detection_of(first), None);
        let second = tracker.apply(2, &app("run-a", "ServiceTest3", 1, 50.0));
        let detection = detection_of(second).unwrap();
        assert_eq!(
            (
                detection.sequence,
                detection.stage,
                detection.detected_at_ms,
                detection.component,
                detection.score
            ),
            (0, "static_threshold", WINDOW_START + 120_000, None, None)
        );
        assert_eq!(detection.evidence["service"], "ServiceTest3");
        assert_eq!(detection.replay_run_id, "run-a");
    }

    #[test]
    fn static_threshold_with_an_invalid_parameter_puts_the_run_in_error() {
        let mut tracker = Tracker::default();
        let config = r#"{"detector":{"algorithm":"static_threshold","consecutive_minutes":2,"quiet_minutes":15,"sr_min":0},"name":"x"}"#;
        tracker.apply(0, &start_with("run-a", config));
        let error = tracker.status("v").error.unwrap();
        assert!(error.contains("sr_min = 0"), "{error}");
        let row = tracker.apply(1, &app("run-a", "ServiceTest3", 0, 0.0));
        assert_eq!(detection_of(row), None);
    }

    #[test]
    fn status_of_a_run_in_error_serialises_its_message() {
        let mut tracker = Tracker::default();
        tracker.apply(0, &start_with("run-a", EVERY_MINUTE));
        tracker.record_committed("run-a");
        tracker.record_failure("run-a", "detection 1 not written: refused".into());
        tracker.apply(1, &end("run-a", 0, 0));
        let json = serde_json::to_value(tracker.status("v")).unwrap();
        assert_eq!(json["error"], "detection 1 not written: refused");
        assert_eq!(json["detections"], 1);
        assert_eq!(json["done"], false);
    }

    /// A robust z run with a floor on its memory family, from normal state
    /// `series-spread-test-v1`.
    const FLOORED: &str = r#"{"detector":{"agreeing_series":1,"agreement_minutes":3,"algorithm":"robust_z","families":{"memory":["MEMORY_MEMORY_MEMUsedMemPerc","MEMORY_MEMORY_CacheMem"]},"min_deviation":{"families":["memory"],"normal_state":"series-spread-test-v1","spreads":1.0},"min_history_minutes":0,"min_points":2,"quiet_minutes":15,"window_minutes":60,"z_min":10.0},"name":"x"}"#;

    fn floored_request() -> NormalStateRequest {
        NormalStateRequest {
            version: "series-spread-test-v1".into(),
            suffixes: vec![
                "MEMORY_MEMORY_MEMUsedMemPerc".into(),
                "MEMORY_MEMORY_CacheMem".into(),
            ],
        }
    }

    #[test]
    fn a_run_whose_detector_needs_a_normal_state_names_it_until_it_is_recorded() {
        let mut tracker = Tracker::default();
        tracker.apply(0, &start_with("run-a", FLOORED));
        assert_eq!(
            tracker.normal_state_needed("run-a"),
            Some(floored_request())
        );
        assert_eq!(tracker.normal_state_needed("run-old"), None);
        tracker.record_normal_state("run-old", SeriesSpreads::new());
        assert_eq!(
            tracker.normal_state_needed("run-a"),
            Some(floored_request())
        );
        tracker.record_normal_state("run-a", SeriesSpreads::new());
        assert_eq!(tracker.normal_state_needed("run-a"), None);
        tracker.apply(1, &metric("run-a", WINDOW_START + 1_000));
        tracker.apply(2, &end("run-a", 1, 0));
        let status = tracker.status("v");
        assert_eq!(status.error, None);
        assert!(status.done);
    }

    /// A robust z run with no z family and the rule `cpu_high` of the rule table, its levels
    /// from normal state `rule-levels-test-v1`.
    const RULED: &str = r#"{"detector":{"agreeing_series":1,"agreement_minutes":3,"algorithm":"robust_z","families":{},"min_history_minutes":0,"min_points":2,"quiet_minutes":15,"rule_levels":{"hold_readings":3,"min_calls":10,"min_tier_spans":20,"normal_state":"rule-levels-test-v1","pairing_minutes":10,"rise_within_minutes":5,"rules":["cpu_high"],"tiers":{"MG":["MG01","MG02"]}},"window_minutes":60,"z_min":10.0},"name":"x"}"#;

    fn ruled_request() -> RuleLevelsRequest {
        RuleLevelsRequest {
            version: "rule-levels-test-v1".into(),
            rules: vec![crate::rule_levels::RuleName::CpuHigh],
        }
    }

    #[test]
    fn a_run_whose_detector_needs_rule_levels_names_them_until_they_are_recorded() {
        let mut tracker = Tracker::default();
        tracker.apply(0, &start_with("run-a", RULED));
        assert_eq!(tracker.rule_levels_needed("run-a"), Some(ruled_request()));
        assert_eq!(tracker.normal_state_needed("run-a"), None);
        assert_eq!(tracker.rule_levels_needed("run-old"), None);
        tracker.record_rule_levels("run-old", LevelTable::new());
        assert_eq!(tracker.rule_levels_needed("run-a"), Some(ruled_request()));
        tracker.record_rule_levels("run-a", LevelTable::new());
        assert_eq!(tracker.rule_levels_needed("run-a"), None);
        tracker.apply(1, &metric("run-a", WINDOW_START + 1_000));
        tracker.apply(2, &end("run-a", 1, 0));
        let status = tracker.status("v");
        assert_eq!(status.error, None);
        assert!(status.done);
    }

    #[test]
    fn a_row_before_the_rule_levels_are_recorded_puts_the_run_in_error() {
        let mut tracker = Tracker::default();
        tracker.apply(0, &start_with("run-a", RULED));
        let row = tracker.apply(1, &metric("run-a", WINDOW_START + 1_000));
        assert_eq!(detection_of(row), None);
        tracker.apply(2, &end("run-a", 1, 0));
        let status = tracker.status("v");
        assert_eq!(
            status.error.as_deref(),
            Some(
                "normal state rule-levels-test-v1 was not handed to the detector before the \
                 first row of the run"
            )
        );
        assert!(!status.done);
    }

    #[test]
    fn a_run_without_a_floor_needs_no_normal_state() {
        let mut tracker = Tracker::default();
        tracker.apply(0, &start_with("run-a", EVERY_MINUTE));
        assert_eq!(tracker.normal_state_needed("run-a"), None);
    }

    #[test]
    fn a_run_without_a_rule_table_needs_no_rule_levels() {
        let mut tracker = Tracker::default();
        tracker.apply(0, &start_with("run-a", FLOORED));
        assert_eq!(tracker.rule_levels_needed("run-a"), None);
    }

    #[test]
    fn a_row_before_the_normal_state_is_recorded_puts_the_run_in_error() {
        let mut tracker = Tracker::default();
        tracker.apply(0, &start_with("run-a", FLOORED));
        let row = tracker.apply(1, &metric("run-a", WINDOW_START + 1_000));
        assert_eq!(detection_of(row), None);
        tracker.apply(2, &end("run-a", 1, 0));
        let status = tracker.status("v");
        assert_eq!(
            status.error.as_deref(),
            Some(
                "normal state series-spread-test-v1 was not handed to the detector before the \
                 first row of the run"
            )
        );
        assert!(!status.done);
    }
}
