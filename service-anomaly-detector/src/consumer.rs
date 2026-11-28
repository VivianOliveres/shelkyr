//! The consumer of the replay topic: partition 0, read in order by one client for the life
//! of the service.
//!
//! What it relies on (`.claude/decisions/architecture.md`, 2026-11-28, and
//! `pipelines/src/replayer/broker.py`): the replayer never deletes the topic, its reset
//! deletes the records, so the topic id is stable and offsets only grow; after a reset the
//! topic holds one run only, and its low watermark is that run's start message.
//!
//! Each remaining piece covers one case:
//! - The partition is assigned by hand at its beginning (the low watermark), with no group
//!   membership and no commit. A service started while a run is published, or after, reads
//!   that run from its start message, which is what its in-memory state needs.
//! - `auto.offset.reset=earliest`: the service was lagging inside run N when the replayer
//!   reset the topic for run N+1. Its position is now below the low watermark, the fetch is
//!   out of range, and it resumes at run N+1's start message. What it had prefetched of run N
//!   is processed first; run N is then superseded and never reported done.
//! - The wait for the topic before it is assigned: on a fresh stack the topic exists only
//!   once the first reset creates it, and the replayer asks `/ready` before that reset. An
//!   explicit wait does not depend on how soon librdkafka notices a topic that appears.
//! - Not handled: the topic deleted by hand while the service runs. librdkafka then stops
//!   fetching without an error (the reason for the decision above): restart the service.
//!
//! The wall clock is read here for the poll interval of that wait and for a run's
//! throughput (a log of the service itself); the tracker, which holds the logic, never sees
//! it.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use chrono::{DateTime, SecondsFormat};
use rdkafka::consumer::{BaseConsumer, Consumer, StreamConsumer};
use rdkafka::error::KafkaResult;
use rdkafka::message::Message;
use rdkafka::{ClientConfig, Offset, TopicPartitionList};
use tokio::sync::watch;
use tracing::{debug, error, info, warn};

use crate::config::Config;
use crate::message::{DecodeError, Decoder, Payload, ReplayMessage};
use crate::tracker::{IgnoreReason, Mismatch, Outcome, Started, Tracker};

/// Python's copy: `TOPIC` in `pipelines/src/replayer/contract.py`; a test holds them equal.
pub const TOPIC: &str = "shelkyr.replay";
const PARTITION: i32 = 0;
/// librdkafka's `assign()` needs a group id. The group is never joined and nothing is
/// committed under it.
const GROUP_ID: &str = "shelkyr-anomaly-detector";
/// A progress line every this many rows of a run; the first problems of a kind, then one
/// line per this many.
pub const PROGRESS_EVERY: u64 = 100_000;
const FIRST_PROBLEMS_LOGGED: u64 = 10;
const METADATA_TIMEOUT: Duration = Duration::from_secs(10);
const PROBE_TIMEOUT: Duration = Duration::from_secs(2);
/// How often the topic is looked for while it does not exist.
const TOPIC_POLL: Duration = Duration::from_secs(1);

fn client_config(config: &Config) -> ClientConfig {
    let mut client = ClientConfig::new();
    client
        .set("bootstrap.servers", &config.bootstrap_servers)
        .set("client.id", "service-anomaly-detector")
        // The replayer creates the topic with its settings: a consumer must never create it.
        .set("allow.auto.create.topics", "false");
    client
}

/// A client for metadata only (the start-up check, the wait for the topic, `/ready`).
pub fn metadata_client(config: &Config) -> KafkaResult<BaseConsumer> {
    client_config(config).create()
}

/// The consumer of the replay topic, assigned at its beginning.
fn consumer(config: &Config) -> KafkaResult<StreamConsumer> {
    let consumer: StreamConsumer = client_config(config)
        .set("group.id", GROUP_ID)
        .set("enable.auto.commit", "false")
        .set("enable.auto.offset.store", "false")
        .set("auto.offset.reset", "earliest")
        .set("enable.partition.eof", "false")
        // A full local queue (100,000 messages, at most 64 MiB) postpones the next fetch by
        // this much; the default 1 s capped a catch-up at about 150,000 messages a second.
        .set("fetch.queue.backoff.ms", "10")
        .create()?;
    let mut assignment = TopicPartitionList::new();
    assignment.add_partition_offset(TOPIC, PARTITION, Offset::Beginning)?;
    consumer.assign(&assignment)?;
    Ok(consumer)
}

/// The brokers the cluster advertises, as (host, port). Blocking.
pub fn advertised_brokers(client: &BaseConsumer) -> KafkaResult<Vec<(String, i64)>> {
    let metadata = client.fetch_metadata(None, METADATA_TIMEOUT)?;
    Ok(metadata
        .brokers()
        .iter()
        .map(|broker| (broker.host().to_owned(), i64::from(broker.port())))
        .collect())
}

/// Blocking: the probe of `/ready`.
pub fn broker_answers(client: &BaseConsumer) -> bool {
    client.fetch_metadata(Some(TOPIC), PROBE_TIMEOUT).is_ok()
}

/// Blocking.
fn topic_exists(client: &BaseConsumer) -> KafkaResult<bool> {
    let metadata = client.fetch_metadata(Some(TOPIC), METADATA_TIMEOUT)?;
    Ok(metadata.topics().iter().any(|topic| {
        is_the_topic(
            topic.name(),
            topic.error().is_some(),
            topic.partitions().len(),
        )
    }))
}

/// A topic the cluster does not know comes back named, with an error and no partition.
fn is_the_topic(name: &str, has_error: bool, partitions: usize) -> bool {
    name == TOPIC && !has_error && partitions > 0
}

/// Waits for the topic, then consumes it until `stopped` turns true; the message in hand is
/// finished first. Returns when stopped, or when the consumer cannot be created (logged;
/// `/ready` then answers not ready).
pub async fn consume(
    config: Config,
    metadata: Arc<BaseConsumer>,
    mut reader: Reader,
    mut stopped: watch::Receiver<bool>,
) {
    if !wait_for_topic(&metadata, &mut stopped).await {
        return;
    }
    let consumer = match consumer(&config) {
        Ok(consumer) => consumer,
        Err(error) => {
            error!(%error, "cannot create the consumer: nothing will be read");
            return;
        }
    };
    loop {
        let received = tokio::select! {
            biased;
            _ = stopped.wait_for(|stopped| *stopped) => break,
            received = consumer.recv() => received,
        };
        match received {
            Ok(message) => reader.handle(&message),
            // Transient (a broker restarts): librdkafka retries by itself.
            Err(error) => warn!(%error, "broker client error"),
        }
    }
    // Closing a client blocks until its threads stop.
    if let Err(error) = tokio::task::spawn_blocking(move || drop(consumer)).await {
        error!(%error, "closing the consumer did not complete");
    }
    info!("consumer stopped");
}

/// True once the topic exists; false when stopped first.
async fn wait_for_topic(metadata: &Arc<BaseConsumer>, stopped: &mut watch::Receiver<bool>) -> bool {
    let mut announced = false;
    loop {
        let client = Arc::clone(metadata);
        match tokio::task::spawn_blocking(move || topic_exists(&client)).await {
            Ok(Ok(true)) => return true,
            Ok(Ok(false)) if !announced => {
                info!(
                    topic = TOPIC,
                    "waiting for the topic: the first replay's reset creates it"
                );
                announced = true;
            }
            Ok(Ok(false)) => {}
            Ok(Err(error)) => warn!(%error, "cannot read the cluster metadata: retrying"),
            Err(error) => warn!(%error, "the metadata request did not complete: retrying"),
        }
        tokio::select! {
            _ = stopped.wait_for(|stopped| *stopped) => return false,
            () = tokio::time::sleep(TOPIC_POLL) => {}
        }
    }
}

/// Decodes each message, hands it to the tracker and logs what it did.
pub struct Reader {
    decoder: Arc<Decoder>,
    tracker: Arc<Mutex<Tracker>>,
    /// Wall time of the current run's start message, for its throughput only.
    run_started: Option<Instant>,
}

impl Reader {
    pub fn new(decoder: Arc<Decoder>, tracker: Arc<Mutex<Tracker>>) -> Self {
        Self {
            decoder,
            tracker,
            run_started: None,
        }
    }

    fn handle(&mut self, message: &impl Message) {
        let offset = message.offset();
        match self.decoder.decode(message.payload()) {
            Ok((schema_id, decoded)) => self.process(&decoded, (offset, schema_id)),
            Err(error) => self.undecodable(&error, offset),
        }
    }

    fn undecodable(&self, error: &DecodeError, offset: i64) {
        let count = lock(&self.tracker).record_decode_error();
        if worth_logging(count) {
            error!(offset, %error, decode_errors = count, "undecodable message: counted, not processed");
        }
    }

    /// `at` is (offset, schema id).
    fn process(&mut self, message: &ReplayMessage, at: (i64, u32)) {
        log_message(message, at.0);
        let outcome = lock(&self.tracker).apply(message);
        match &outcome {
            Outcome::Started(started) => {
                self.run_started = Some(Instant::now());
                log_start(started, &lock(&self.tracker), at);
            }
            Outcome::Counted { total, .. } if total % PROGRESS_EVERY == 0 => {
                log_progress(&lock(&self.tracker));
            }
            Outcome::Counted { .. } => {}
            Outcome::Ended { mismatches } => {
                let seconds = self.run_started.map(|start| start.elapsed().as_secs_f64());
                log_end(mismatches, &lock(&self.tracker), seconds);
            }
            Outcome::Ignored(reason) => log_ignored(*reason, message, at.0, &self.tracker),
        }
    }
}

/// One line per message, at debug level only: a day is about 14 million messages.
fn log_message(message: &ReplayMessage, offset: i64) {
    debug!(
        offset,
        kind = message.payload.kind(),
        replay_run_id = %message.replay_run_id,
        available_time_ms = message.available_time_ms,
        event_time_ms = message.event_time_ms,
        component = component(message),
        "message"
    );
}

fn log_ignored(
    reason: IgnoreReason,
    message: &ReplayMessage,
    offset: i64,
    tracker: &Mutex<Tracker>,
) {
    let ignored = lock(tracker).ignored();
    if worth_logging(ignored) {
        warn!(offset, replay_run_id = %message.replay_run_id, kind = message.payload.kind(), ?reason, ignored, "message ignored");
    }
}

fn lock(tracker: &Mutex<Tracker>) -> MutexGuard<'_, Tracker> {
    // The tracker has no panicking path; a poisoned lock still holds consistent counts.
    tracker.lock().unwrap_or_else(PoisonError::into_inner)
}

fn worth_logging(count: u64) -> bool {
    count <= FIRST_PROBLEMS_LOGGED || count % PROGRESS_EVERY == 0
}

fn component(message: &ReplayMessage) -> &str {
    match &message.payload {
        Payload::Row(row) => row.component(),
        _ => "",
    }
}

/// An epoch-millisecond instant as RFC 3339 UTC, for a human reading the log.
pub fn rfc3339(ms: i64) -> String {
    DateTime::from_timestamp_millis(ms)
        .map(|moment| moment.to_rfc3339_opts(SecondsFormat::Millis, true))
        .unwrap_or_else(|| format!("{ms} ms (out of range)"))
}

fn log_start(started: &Started, tracker: &Tracker, at: (i64, u32)) {
    let (offset, schema_id) = at;
    if let Some(superseded) = &started.superseded {
        warn!(replay_run_id = %superseded, "replay run superseded before its end marker");
    }
    if started.decode_errors_before + started.ignored_before > 0 {
        warn!(
            decode_errors_before = started.decode_errors_before,
            ignored_before = started.ignored_before,
            "problems before this start, now reset"
        );
    }
    let Some(run) = tracker.run() else { return };
    info!(
        offset,
        schema_id,
        experiment_id = %run.experiment_id,
        experiment_name = %run.experiment_name,
        replay_run_id = %run.replay_run_id,
        window_start = %rfc3339(run.window_start_ms),
        window_end = %rfc3339(run.window_end_ms),
        "replay run started"
    );
}

fn log_progress(tracker: &Tracker) {
    let Some(run) = tracker.run() else { return };
    info!(
        replay_run_id = %run.replay_run_id,
        metric_app = run.counts.metric_app,
        metric_container = run.counts.metric_container,
        log_service = run.counts.log_service,
        trace_span = run.counts.trace_span,
        latest_available_time = %rfc3339(run.latest_available_time_ms),
        "progress"
    );
}

fn log_end(mismatches: &[Mismatch], tracker: &Tracker, seconds: Option<f64>) {
    for mismatch in mismatches {
        error!(
            signal = mismatch.signal.name(),
            received = mismatch.received,
            expected = mismatch.expected,
            "count mismatch: the end marker disagrees with what was received"
        );
    }
    let Some(run) = tracker.run() else { return };
    let total = run.counts.total();
    let per_second = seconds.filter(|s| *s > 0.0).map(|s| total as f64 / s);
    info!(
        replay_run_id = %run.replay_run_id,
        metric_app = run.counts.metric_app,
        metric_container = run.counts.metric_container,
        log_service = run.counts.log_service,
        trace_span = run.counts.trace_span,
        counts_match = run.expected == Some(run.counts),
        decode_errors = tracker.decode_errors(),
        ignored = tracker.ignored(),
        latest_available_time = %rfc3339(run.latest_available_time_ms),
        wall_seconds = seconds,
        messages_per_second = per_second,
        "replay run done"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use rdkafka::Timestamp;
    use rdkafka::message::OwnedMessage;
    use serde_json::Value as Json;
    use tracing::Level;

    /// The fixture's values, in its order: start, the four signals, end.
    fn fixture_values() -> Vec<Vec<u8>> {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/replay_messages.json"
        );
        let fixture: Json = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let hex_bytes = |hex: &str| -> Vec<u8> {
            (0..hex.len())
                .step_by(2)
                .map(|at| u8::from_str_radix(&hex[at..at + 2], 16).unwrap())
                .collect()
        };
        fixture["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| hex_bytes(entry["value_hex"].as_str().unwrap()))
            .collect()
    }

    const FIXTURE_RUN: &str = "4f9c2a7e1b3d4c5e8f6a7b8c9d0e1f2a";
    const START: usize = 0;
    const TRACE_SPAN: usize = 4;
    const END: usize = 5;

    fn owned(value: &[u8], offset: i64) -> OwnedMessage {
        let topic = TOPIC.to_owned();
        let time = Timestamp::NotAvailable;
        OwnedMessage::new(
            Some(value.to_vec()),
            None,
            topic,
            time,
            PARTITION,
            offset,
            None,
        )
    }

    struct Harness {
        decoder: Arc<Decoder>,
        tracker: Arc<Mutex<Tracker>>,
        values: Vec<Vec<u8>>,
    }

    impl Harness {
        fn new() -> Self {
            Self {
                decoder: Arc::new(Decoder::new().unwrap()),
                tracker: Arc::new(Mutex::new(Tracker::default())),
                values: fixture_values(),
            }
        }

        fn reader(&self) -> Reader {
            Reader::new(Arc::clone(&self.decoder), Arc::clone(&self.tracker))
        }

        /// Hands the fixture messages `kinds` to a reader, at offsets from 0.
        fn feed(&self, reader: &mut Reader, kinds: &[usize]) {
            kinds
                .iter()
                .zip(0_i64..)
                .for_each(|(kind, offset)| reader.handle(&owned(&self.values[*kind], offset)));
        }
    }

    thread_local! {
        /// The log lines of the test running on this thread.
        static CAPTURED: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    struct ThreadBuffer;

    impl std::io::Write for ThreadBuffer {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            CAPTURED.with(|buffer| buffer.borrow_mut().extend_from_slice(bytes));
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// One subscriber for the whole test binary, at debug level, writing each thread's lines
    /// to that thread's buffer. A subscriber per test (`with_default`) races with the other
    /// tests: `tracing` caches per call site whether it is enabled, for the whole process.
    fn install_test_subscriber() {
        static INSTALLED: std::sync::Once = std::sync::Once::new();
        INSTALLED.call_once(|| {
            let subscriber = tracing_subscriber::fmt()
                .json()
                .flatten_event(true)
                .with_max_level(Level::DEBUG)
                .with_writer(|| ThreadBuffer)
                .finish();
            tracing::subscriber::set_global_default(subscriber).unwrap();
        });
    }

    /// The JSON lines `run` logs at `level` and above, as `main.rs` formats them.
    fn captured(level: Level, run: impl FnOnce()) -> Vec<Json> {
        install_test_subscriber();
        CAPTURED.with(|buffer| buffer.borrow_mut().clear());
        run();
        let bytes = CAPTURED.with(|buffer| std::mem::take(&mut *buffer.borrow_mut()));
        let text = String::from_utf8(bytes).unwrap();
        text.lines()
            .map(|line| serde_json::from_str::<Json>(line).unwrap())
            .filter(|line| line["level"].as_str().unwrap().parse::<Level>().unwrap() <= level)
            .collect()
    }

    fn lines<'a>(logs: &'a [Json], message: &str) -> Vec<&'a Json> {
        logs.iter()
            .filter(|line| line["message"] == message)
            .collect()
    }

    #[test]
    fn handle_counts_the_rows_of_the_current_run() {
        let harness = Harness::new();
        let mut reader = harness.reader();
        harness.feed(&mut reader, &[START, 1, TRACE_SPAN]);
        let status = harness.tracker.lock().unwrap().status("v");
        assert_eq!(status.replay_run_id.as_deref(), Some(FIXTURE_RUN));
        assert_eq!((status.counts.metric_app, status.counts.trace_span), (1, 1));
    }

    #[test]
    fn undecodable_message_is_counted_and_passed() {
        let harness = Harness::new();
        let mut reader = harness.reader();
        reader.handle(&owned(b"\x01not avro", 6));
        harness.feed(&mut reader, &[START, TRACE_SPAN]);
        let tracker = harness.tracker.lock().unwrap();
        assert_eq!(tracker.status("v").counts.trace_span, 1);
        assert_eq!(
            tracker.run().map(|run| run.replay_run_id.as_str()),
            Some(FIXTURE_RUN)
        );
    }

    #[test]
    fn undecodable_message_of_the_current_run_is_in_its_status() {
        let harness = Harness::new();
        let mut reader = harness.reader();
        harness.feed(&mut reader, &[START]);
        reader.handle(&owned(b"\x01not avro", 1));
        assert_eq!(harness.tracker.lock().unwrap().decode_errors(), 1);
    }

    #[test]
    fn row_of_a_run_whose_start_was_not_read_is_ignored_and_counted() {
        let harness = Harness::new();
        let mut reader = harness.reader();
        reader.handle(&owned(&harness.values[TRACE_SPAN], 74_247));
        let tracker = harness.tracker.lock().unwrap();
        assert_eq!(tracker.ignored(), 1);
        assert_eq!(tracker.status("v").counts.trace_span, 0);
    }

    fn whole_fixture_run_logs() -> Vec<Json> {
        let harness = Harness::new();
        let mut reader = harness.reader();
        captured(Level::INFO, || {
            harness.feed(&mut reader, &[START, 1, 2, 3, TRACE_SPAN, END]);
        })
    }

    #[test]
    fn start_of_a_run_is_logged_with_its_ids_and_window() {
        let logs = whole_fixture_run_logs();
        let start = lines(&logs, "replay run started");
        assert_eq!(start.len(), 1);
        assert_eq!(start[0]["replay_run_id"], FIXTURE_RUN);
        assert_eq!(start[0]["experiment_name"], "fixture");
        assert_eq!(start[0]["window_start"], "2021-03-04T02:00:00.000Z");
        assert_eq!(start[0]["schema_id"], 7);
        assert!(
            lines(&logs, "message").is_empty(),
            "the per-message line is debug only"
        );
    }

    #[test]
    fn end_of_a_run_is_logged_with_its_counts_and_throughput() {
        let logs = whole_fixture_run_logs();
        let end = lines(&logs, "replay run done");
        assert_eq!(end.len(), 1);
        for signal in [
            "metric_app",
            "metric_container",
            "log_service",
            "trace_span",
        ] {
            assert_eq!(end[0][signal], 1, "{signal}");
        }
        assert_eq!(end[0]["counts_match"], true);
        assert_eq!(end[0]["latest_available_time"], "2021-03-04T02:05:00.000Z");
        let seconds = end[0]["wall_seconds"].as_f64().unwrap();
        let rate = end[0]["messages_per_second"].as_f64().unwrap();
        assert!(
            (rate * seconds - 4.0).abs() < 1e-6,
            "{rate} per s over {seconds} s"
        );
    }

    #[test]
    fn each_message_has_a_debug_line_with_its_component() {
        let harness = Harness::new();
        let mut reader = harness.reader();
        let logs = captured(Level::DEBUG, || {
            harness.feed(&mut reader, &[START, 1, 2, 3, TRACE_SPAN, END]);
        });
        let components: Vec<&Json> = lines(&logs, "message")
            .iter()
            .map(|line| &line["component"])
            .collect();
        let expected = ["", "ServiceTest3", "Tomcat01", "Tomcat02", "IG01", ""];
        assert_eq!(
            components,
            expected.map(Json::from).iter().collect::<Vec<_>>()
        );
        assert_eq!(lines(&logs, "message")[4]["kind"], "trace_span");
    }

    #[test]
    fn progress_is_logged_every_100000_rows() {
        let harness = Harness::new();
        let mut reader = harness.reader();
        let rows = usize::try_from(PROGRESS_EVERY).unwrap() + 1;
        let kinds: Vec<usize> = std::iter::once(START)
            .chain(std::iter::repeat_n(TRACE_SPAN, rows))
            .collect();
        let logs = captured(Level::INFO, || {
            harness.feed(&mut reader, &kinds);
        });
        let progress = lines(&logs, "progress");
        assert_eq!(progress.len(), 1);
        assert_eq!(progress[0]["trace_span"], PROGRESS_EVERY);
    }

    #[test]
    fn message_after_the_end_is_logged_as_ignored() {
        let harness = Harness::new();
        let mut reader = harness.reader();
        let logs = captured(Level::INFO, || {
            harness.feed(&mut reader, &[START, END, TRACE_SPAN]);
        });
        let ignored = lines(&logs, "message ignored");
        assert_eq!(ignored.len(), 1);
        assert_eq!(ignored[0]["ignored"], 1);
        assert_eq!(ignored[0]["reason"], "AfterEnd");
    }

    #[test]
    fn count_mismatch_is_logged_as_an_error_per_signal() {
        let harness = Harness::new();
        let mut reader = harness.reader();
        let logs = captured(Level::INFO, || {
            harness.feed(&mut reader, &[START, TRACE_SPAN, END]);
        });
        let mismatches = lines(
            &logs,
            "count mismatch: the end marker disagrees with what was received",
        );
        let signals: Vec<&Json> = mismatches.iter().map(|line| &line["signal"]).collect();
        let expected = ["metric_app", "metric_container", "log_service"].map(Json::from);
        assert_eq!(signals, expected.iter().collect::<Vec<_>>());
        assert_eq!(mismatches[0]["received"], 0);
        assert_eq!(mismatches[0]["expected"], 1);
        assert_eq!(mismatches[0]["level"], "ERROR");
        assert_eq!(lines(&logs, "replay run done")[0]["counts_match"], false);
    }

    #[test]
    fn ignored_messages_before_a_start_are_logged_when_it_resets_them() {
        let harness = Harness::new();
        let mut reader = harness.reader();
        let logs = captured(Level::INFO, || {
            harness.feed(&mut reader, &[TRACE_SPAN, TRACE_SPAN, START]);
        });
        let problems = lines(&logs, "problems before this start, now reset");
        assert_eq!(problems.len(), 1);
        assert_eq!(problems[0]["ignored_before"], 2);
        assert_eq!(problems[0]["decode_errors_before"], 0);
    }

    #[test]
    fn decode_errors_before_a_start_are_logged_when_it_resets_them() {
        let harness = Harness::new();
        let mut reader = harness.reader();
        let logs = captured(Level::INFO, || {
            reader.handle(&owned(b"\x01not avro", 0));
            harness.feed(&mut reader, &[START]);
        });
        let problems = lines(&logs, "problems before this start, now reset");
        assert_eq!(problems.len(), 1);
        assert_eq!(problems[0]["decode_errors_before"], 1);
        assert_eq!(problems[0]["ignored_before"], 0);
        assert_eq!(
            lines(&logs, "undecodable message: counted, not processed").len(),
            1
        );
    }

    #[test]
    fn clean_start_logs_no_problem_and_no_superseded_run() {
        let harness = Harness::new();
        let mut reader = harness.reader();
        let logs = captured(Level::INFO, || {
            harness.feed(&mut reader, &[START]);
        });
        assert!(lines(&logs, "problems before this start, now reset").is_empty());
        assert!(lines(&logs, "replay run superseded before its end marker").is_empty());
    }

    #[test]
    fn start_of_an_open_run_logs_the_superseded_run() {
        let harness = Harness::new();
        let mut reader = harness.reader();
        let logs = captured(Level::INFO, || {
            harness.feed(&mut reader, &[START, TRACE_SPAN, START]);
        });
        let superseded = lines(&logs, "replay run superseded before its end marker");
        assert_eq!(superseded.len(), 1);
        assert_eq!(superseded[0]["replay_run_id"], FIXTURE_RUN);
    }

    #[test]
    fn the_topic_exists_once_named_without_error_and_with_a_partition() {
        assert!(is_the_topic(TOPIC, false, 1));
    }

    #[test]
    fn an_unknown_or_other_topic_is_not_the_topic() {
        assert!(!is_the_topic(TOPIC, true, 0), "unknown topic");
        assert!(!is_the_topic(TOPIC, true, 1), "an error");
        assert!(!is_the_topic(TOPIC, false, 0), "no partition");
        assert!(!is_the_topic("shelkyr.other", false, 1), "another topic");
    }

    #[test]
    fn rfc3339_formats_utc_milliseconds() {
        assert_eq!(rfc3339(1_614_823_200_123), "2021-03-04T02:00:00.123Z");
    }

    #[test]
    fn rfc3339_of_an_out_of_range_instant_shows_the_number() {
        assert_eq!(rfc3339(i64::MAX), format!("{} ms (out of range)", i64::MAX));
    }

    #[test]
    fn problems_are_logged_first_then_sparsely() {
        let logged: Vec<u64> = (1..=300_000)
            .filter(|count| worth_logging(*count))
            .collect();
        let mut expected: Vec<u64> = (1..=FIRST_PROBLEMS_LOGGED).collect();
        expected.extend([100_000, 200_000, 300_000]);
        assert_eq!(logged, expected);
    }
}
