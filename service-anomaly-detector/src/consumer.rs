//! The consumer of the replay topic: partition 0, read in order by one client for the life
//! of the service, on a thread of its own.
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
//! - A pause after a broker error: a client that fails on every poll cannot spin.
//! - Not handled: the topic deleted by hand while the service runs. librdkafka then stops
//!   fetching without an error (the reason for the decision above): restart the service.
//!
//! A thread, not an async task: decoding and tracking every message is CPU work, and the
//! blocking poll keeps it off the runtime that serves the API. The thread also writes the
//! detections, synchronously (`store.rs` says why), and reads the normal state a run's
//! detector needs when it processes the run's start message, before the next message.
//!
//! The wall clock is read here for poll timeouts and pauses (I/O timeouts) and for a run's
//! throughput (a log of the service itself); the tracker, which holds the logic, never sees
//! it.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use chrono::{DateTime, SecondsFormat};
use rdkafka::consumer::{BaseConsumer, Consumer};
use rdkafka::error::{KafkaError, KafkaResult};
use rdkafka::message::Message;
use rdkafka::{ClientConfig, Offset, TopicPartitionList};
use tokio::sync::watch;
use tracing::{debug, error, info, warn};

use crate::config::{Config, DATABASE_URL_VAR, advertised_problem};
use crate::message::{DecodeError, Decoder, Payload, ReplayMessage};
use crate::store::{DetectionStore, RunState};
use crate::tracker::{Detection, IgnoreReason, Mismatch, Outcome, Started, Tracker};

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
/// The longest one poll waits for a message: it bounds how late a stop is seen.
const POLL_TIMEOUT: Duration = Duration::from_millis(100);
/// After a broker error, before the next poll.
const ERROR_PAUSE: Duration = Duration::from_millis(500);
/// A pause checks the stop this often.
const PAUSE_SLICE: Duration = Duration::from_millis(50);

/// The settings of every client: a consumer must never create the topic, the replayer creates
/// it with its own settings.
fn metadata_config(config: &Config) -> ClientConfig {
    let mut client = ClientConfig::new();
    client
        .set("bootstrap.servers", &config.bootstrap_servers)
        .set("client.id", "service-anomaly-detector")
        .set("allow.auto.create.topics", "false");
    client
}

/// The settings of the consumer of the replay topic (the module comment says why each).
fn consumer_config(config: &Config) -> ClientConfig {
    let mut client = metadata_config(config);
    client
        .set("group.id", GROUP_ID)
        .set("enable.auto.commit", "false")
        .set("enable.auto.offset.store", "false")
        .set("auto.offset.reset", "earliest")
        .set("enable.partition.eof", "false")
        // A full local queue (100,000 messages, at most 64 MiB) postpones the next fetch by
        // this much; the default 1 s capped a catch-up at about 150,000 messages a second.
        .set("fetch.queue.backoff.ms", "10");
    client
}

/// A client for metadata only (the start-up check, the wait for the topic, `/ready`).
pub fn metadata_client(config: &Config) -> KafkaResult<BaseConsumer> {
    metadata_config(config).create()
}

/// The consumer of the replay topic, assigned at its beginning.
fn assigned_consumer(config: &Config) -> KafkaResult<BaseConsumer> {
    let consumer: BaseConsumer = consumer_config(config).create()?;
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

/// Why the service refuses to start on the cluster it reached.
#[derive(Debug, thiserror::Error)]
pub enum BrokerCheckError {
    #[error("cannot read the cluster metadata: {0}")]
    Metadata(#[from] KafkaError),
    #[error("refusing to start, foreign broker: {0}")]
    Foreign(String),
}

/// The consumer fetches from the brokers the cluster advertises, not from the bootstrap list:
/// each must be Shelkyr's too, as the replayer checks. `fetched` is `advertised_brokers`.
pub fn require_shelkyr_brokers(
    fetched: KafkaResult<Vec<(String, i64)>>,
) -> Result<(), BrokerCheckError> {
    match advertised_problem(&fetched?) {
        Some(problem) => Err(BrokerCheckError::Foreign(problem)),
        None => Ok(()),
    }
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

/// Whether the consumer thread runs: false once it has returned or panicked.
#[derive(Clone, Debug, Default)]
pub struct Liveness(Arc<AtomicBool>);

/// Held by the consumer thread; marks it stopped when dropped, an unwinding panic included.
pub struct Running(Arc<AtomicBool>);

impl Liveness {
    pub fn is_running(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }

    pub fn start(&self) -> Running {
        self.0.store(true, Ordering::SeqCst);
        Running(Arc::clone(&self.0))
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

/// Starts the consumer thread: it waits for the topic, then reads it until `stopped` turns
/// true, finishing the message in hand. It also ends, logged, when the consumer cannot be
/// created; `/ready` then answers not ready.
pub fn spawn(
    config: Config,
    metadata: Arc<BaseConsumer>,
    reader: Reader,
    stopped: watch::Receiver<bool>,
) -> std::io::Result<(JoinHandle<()>, Liveness)> {
    let liveness = Liveness::default();
    // Running from now: /ready must not answer "stopped" before the thread is scheduled.
    let running = liveness.start();
    let thread = std::thread::Builder::new()
        .name("consumer".into())
        .spawn(move || {
            let _running = running;
            consume(&config, &metadata, reader, &stopped);
        })?;
    Ok((thread, liveness))
}

fn consume(
    config: &Config,
    metadata: &BaseConsumer,
    mut reader: Reader,
    stopped: &watch::Receiver<bool>,
) {
    let is_stopped = || *stopped.borrow();
    if wait_for_topic(|| topic_exists(metadata), &is_stopped, TOPIC_POLL) {
        match assigned_consumer(config) {
            Ok(consumer) => drain(
                || consumer.poll(POLL_TIMEOUT),
                &mut reader,
                &is_stopped,
                ERROR_PAUSE,
            ),
            Err(error) => error!(%error, "cannot create the consumer: nothing will be read"),
        }
    }
    info!("consumer stopped");
}

/// Hands every polled message to the reader until stopped. After a broker error (transient:
/// librdkafka retries by itself) it pauses, so a client failing on every poll cannot spin.
fn drain<M: Message>(
    mut poll: impl FnMut() -> Option<KafkaResult<M>>,
    reader: &mut Reader,
    stopped: &dyn Fn() -> bool,
    error_pause: Duration,
) {
    while !stopped() {
        match poll() {
            None => {}
            Some(Ok(message)) => reader.handle(&message),
            Some(Err(error)) => {
                warn!(%error, "broker client error: pausing before the next poll");
                pause(error_pause, stopped);
            }
        }
    }
}

/// Sleeps `duration`, or less once stopped. Returns true when stopped.
fn pause(duration: Duration, stopped: &dyn Fn() -> bool) -> bool {
    let until = Instant::now() + duration;
    loop {
        if stopped() {
            return true;
        }
        let now = Instant::now();
        if now >= until {
            return false;
        }
        std::thread::sleep((until - now).min(PAUSE_SLICE));
    }
}

/// True once `exists` says the topic exists, asked every `every`; false when stopped first.
fn wait_for_topic(
    exists: impl Fn() -> KafkaResult<bool>,
    stopped: &dyn Fn() -> bool,
    every: Duration,
) -> bool {
    let mut announced = false;
    loop {
        match exists() {
            Ok(true) => return true,
            Ok(false) if !announced => {
                info!(
                    topic = TOPIC,
                    "waiting for the topic: the first replay's reset creates it"
                );
                announced = true;
            }
            Ok(false) => {}
            Err(error) => warn!(%error, "cannot read the cluster metadata: retrying"),
        }
        if pause(every, stopped) {
            return false;
        }
    }
}

/// Decodes each message, hands it to the tracker, writes what its detector decided and logs
/// what it did.
pub struct Reader {
    decoder: Arc<Decoder>,
    tracker: Arc<Mutex<Tracker>>,
    store: Box<dyn DetectionStore>,
    /// Wall time of the current run's start message, for its throughput only.
    run_started: Option<Instant>,
}

impl Reader {
    pub fn new(
        decoder: Arc<Decoder>,
        tracker: Arc<Mutex<Tracker>>,
        store: Box<dyn DetectionStore>,
    ) -> Self {
        Self {
            decoder,
            tracker,
            store,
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

    /// `at` is (offset, schema id). The tracker's lock is never held across a write: the
    /// status stays readable while the thread waits for the database.
    pub(crate) fn process(&mut self, message: &ReplayMessage, at: (i64, u32)) {
        log_message(message, at.0);
        let outcome = lock(&self.tracker).apply(at.0, message);
        match &outcome {
            Outcome::Started(started) => self.start(started, &message.replay_run_id, at),
            Outcome::Counted {
                total, detections, ..
            } => self.counted(*total, detections),
            Outcome::Ended { mismatches } => {
                let seconds = self.run_started.map(|start| start.elapsed().as_secs_f64());
                log_end(mismatches, &lock(&self.tracker), seconds);
            }
            Outcome::Ignored(reason) => log_ignored(*reason, message, at.0, &self.tracker),
        }
    }

    /// A row of the current run: what its detector decided is committed, in order, before the
    /// next message is processed.
    fn counted(&self, total: u64, detections: &[Detection]) {
        for detection in detections {
            self.write(detection);
        }
        if total % PROGRESS_EVERY == 0 {
            log_progress(&lock(&self.tracker));
        }
    }

    /// A run starts, or is read again from its start: its earlier rows go first, unless it
    /// is closed to writes (`store.rs` says why). An open run then reads the normal state its
    /// detector needs, before the next message.
    fn start(&mut self, started: &Started, replay_run_id: &str, at: (i64, u32)) {
        self.run_started = Some(Instant::now());
        log_start(started, &lock(&self.tracker), at);
        match self.store.open_run(replay_run_id) {
            Ok(RunState::Open { deleted }) => {
                log_deleted(replay_run_id, deleted);
                self.load_normal_state(replay_run_id);
            }
            Ok(RunState::Closed) => self.read_only(replay_run_id),
            Ok(RunState::Unknown) => self.fail(replay_run_id, unknown_run(replay_run_id), None),
            Err(error) => self.fail(
                replay_run_id,
                format!("the run could not be opened in the database: {error}"),
                error.detail(),
            ),
        }
    }

    /// The normal state the detector of run `replay_run_id` needs, read and handed to it: the
    /// spreads of a minimum deviation, the levels of a rule table. A read that fails puts the
    /// run in error.
    fn load_normal_state(&self, replay_run_id: &str) {
        self.load_series_spreads(replay_run_id);
        self.load_rule_levels(replay_run_id);
    }

    fn load_rule_levels(&self, replay_run_id: &str) {
        let Some(needed) = lock(&self.tracker).rule_levels_needed(replay_run_id) else {
            return;
        };
        match self.store.rule_levels(&needed) {
            Ok(levels) => {
                info!(
                    replay_run_id,
                    normal_state = %needed.version,
                    series = levels.len(),
                    "rule levels loaded"
                );
                lock(&self.tracker).record_rule_levels(replay_run_id, levels);
            }
            Err(error) => self.fail(
                replay_run_id,
                format!("the normal state could not be loaded: {error}"),
                error.detail(),
            ),
        }
    }

    fn load_series_spreads(&self, replay_run_id: &str) {
        let Some(needed) = lock(&self.tracker).normal_state_needed(replay_run_id) else {
            return;
        };
        match self.store.series_spreads(&needed.version, &needed.suffixes) {
            Ok(spreads) => {
                info!(
                    replay_run_id,
                    normal_state = %needed.version,
                    series = spreads.len(),
                    "normal state loaded"
                );
                lock(&self.tracker).record_normal_state(replay_run_id, spreads);
            }
            Err(error) => self.fail(
                replay_run_id,
                format!("the normal state could not be loaded: {error}"),
                error.detail(),
            ),
        }
    }

    fn read_only(&self, replay_run_id: &str) {
        info!(
            replay_run_id,
            "replay run closed to writes in the database (scoring, done or failed): read again \
             without writing"
        );
        lock(&self.tracker).record_read_only(replay_run_id);
    }

    fn write(&self, detection: &Detection) {
        match self.store.insert(detection) {
            Ok(()) => {
                lock(&self.tracker).record_committed(&detection.replay_run_id);
                info!(
                    replay_run_id = %detection.replay_run_id,
                    sequence = detection.sequence,
                    stage = detection.stage,
                    detected_at = %rfc3339(detection.detected_at_ms),
                    "detection written"
                );
            }
            Err(error) => self.fail(
                &detection.replay_run_id,
                format!("detection {} was not written: {error}", detection.sequence),
                error.detail(),
            ),
        }
    }

    /// `error` goes to the status, `detail` (the driver's message) to the log only.
    fn fail(&self, replay_run_id: &str, error: String, detail: Option<String>) {
        error!(replay_run_id, %error, detail, "the run is in error: it will not be reported done");
        lock(&self.tracker).record_failure(replay_run_id, error);
    }
}

fn log_deleted(replay_run_id: &str, deleted: u64) {
    if deleted > 0 {
        info!(
            replay_run_id,
            deleted, "detections of an earlier reading of this run deleted"
        );
    }
}

/// The error of a run whose `replay_run` row the service's database does not hold. It names
/// the variable, never its value.
fn unknown_run(replay_run_id: &str) -> String {
    format!(
        "replay run {replay_run_id} is unknown to the service's database: the replayer writes \
         its replay_run row before it publishes, so the service is not on the replayer's \
         database (check {DATABASE_URL_VAR})"
    )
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
        stage = run.detector.stage(),
        "replay run started"
    );
    if let Some(error) = &run.error {
        error!(replay_run_id = %run.replay_run_id, %error, "the run is in error: it will not be reported done");
    }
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
        detections = run.detections,
        error = run.error.as_deref(),
        decode_errors = tracker.decode_errors(),
        ignored = tracker.ignored(),
        unpaired_spans = run.detector.unpaired_spans(),
        latest_available_time = %rfc3339(run.latest_available_time_ms),
        wall_seconds = seconds,
        messages_per_second = per_second,
        "replay run done"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::min_deviation::SeriesSpreads;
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

    /// What the reader asked of the store.
    #[derive(Debug, Default)]
    struct Calls {
        opened: Vec<String>,
        /// Each normal state read: (version, suffixes) of spreads, (version, rule names) of
        /// rule levels.
        loaded: Vec<(String, Vec<String>)>,
        /// Each detection, with whether the status showed its run done when it was written.
        inserted: Vec<(Detection, bool)>,
    }

    /// A store in memory that can refuse, and that reads the status at each write.
    struct FakeStore {
        calls: Arc<Mutex<Calls>>,
        tracker: Arc<Mutex<Tracker>>,
        refuse_clear: bool,
        refuse_insert: bool,
        /// What `open_run` answers when it does not refuse.
        state: RunState,
        refuse_normal_state: bool,
    }

    fn refused() -> crate::store::StoreError {
        crate::store::StoreError::Database(sqlx::Error::PoolTimedOut)
    }

    fn refuse_if(refuse: bool) -> Result<(), crate::store::StoreError> {
        (!refuse).then_some(()).ok_or_else(refused)
    }

    impl DetectionStore for FakeStore {
        fn open_run(&self, replay_run_id: &str) -> Result<RunState, crate::store::StoreError> {
            refuse_if(self.refuse_clear)?;
            self.calls.lock().unwrap().opened.push(replay_run_id.into());
            Ok(self.state)
        }

        fn series_spreads(
            &self,
            version: &str,
            suffixes: &[String],
        ) -> Result<SeriesSpreads, crate::store::StoreError> {
            let asked = (version.to_owned(), suffixes.to_vec());
            self.calls.lock().unwrap().loaded.push(asked);
            let refused = crate::store::StoreError::UnknownNormalState(version.into());
            let key = ("Tomcat01".into(), "OSLinux-CPU_CPU_CPUCpuUtil".into());
            (!self.refuse_normal_state)
                .then(|| SeriesSpreads::from([(key, 0.5)]))
                .ok_or(refused)
        }

        fn rule_levels(
            &self,
            request: &crate::rule_levels::RuleLevelsRequest,
        ) -> Result<crate::rule_levels::LevelTable, crate::store::StoreError> {
            let rules = request.rules.iter().map(|rule| rule.name().to_owned());
            let asked = (request.version.clone(), rules.collect());
            self.calls.lock().unwrap().loaded.push(asked);
            let refused = crate::store::StoreError::UnknownRuleLevels(request.version.clone());
            let level = crate::rule_levels::Level {
                rule: crate::rule_levels::RuleName::CpuHigh,
                level: 30.0,
                quantile: 0.999,
            };
            let key = ("Tomcat01".into(), "OSLinux-CPU_CPU_CPUCpuUtil".into());
            (!self.refuse_normal_state)
                .then(|| crate::rule_levels::LevelTable::from([(key, level)]))
                .ok_or(refused)
        }

        fn insert(&self, detection: &Detection) -> Result<(), crate::store::StoreError> {
            refuse_if(self.refuse_insert)?;
            let done = self.tracker.lock().unwrap().status("v").done;
            self.calls
                .lock()
                .unwrap()
                .inserted
                .push((detection.clone(), done));
            Ok(())
        }
    }

    struct Harness {
        decoder: Arc<Decoder>,
        tracker: Arc<Mutex<Tracker>>,
        values: Vec<Vec<u8>>,
        calls: Arc<Mutex<Calls>>,
        /// Whether the store refuses to read a normal state, as for an unknown version.
        refuse_normal_state: bool,
    }

    impl Harness {
        fn new() -> Self {
            Self {
                decoder: Arc::new(Decoder::new().unwrap()),
                tracker: Arc::new(Mutex::new(Tracker::default())),
                values: fixture_values(),
                calls: Arc::default(),
                refuse_normal_state: false,
            }
        }

        fn reader(&self) -> Reader {
            self.reader_refusing(false, false)
        }

        fn reader_refusing(&self, refuse_clear: bool, refuse_insert: bool) -> Reader {
            self.reader_with(refuse_clear, refuse_insert, RunState::Open { deleted: 0 })
        }

        fn reader_with(&self, refuse_clear: bool, refuse_insert: bool, state: RunState) -> Reader {
            let store = FakeStore {
                calls: Arc::clone(&self.calls),
                tracker: Arc::clone(&self.tracker),
                refuse_clear,
                refuse_insert,
                state,
                refuse_normal_state: self.refuse_normal_state,
            };
            Reader::new(
                Arc::clone(&self.decoder),
                Arc::clone(&self.tracker),
                Box::new(store),
            )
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
        assert_eq!(
            start[0].get("window_end"),
            None,
            "the start of a run does not know its end"
        );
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

    /// A run of the edge gap rule: a client span left alone for 11 minutes, then another one,
    /// then the end marker.
    fn run_leaving_one_span_unpaired() -> [ReplayMessage; 4] {
        use crate::edge_gap::tests::{EDGE_GAP_EXPERIMENT, IG01, client};
        use crate::message::{ReplayEnd, ReplayStart, SignalCounts};
        const T: i64 = 1_614_823_200_000;
        let span = client(IG01, 1, T + 1_000, 640);
        let envelope = |available_time_ms: i64, payload: Payload| ReplayMessage {
            available_time_ms,
            event_time_ms: available_time_ms,
            payload,
            ..span.clone()
        };
        let start = ReplayStart {
            experiment_name: "x".into(),
            experiment_config: EDGE_GAP_EXPERIMENT.into(),
            window_start_ms: T,
        };
        let counts = SignalCounts {
            trace_span: 2,
            ..SignalCounts::default()
        };
        [
            envelope(T, Payload::Start(start)),
            span.clone(),
            client(IG01, 2, T + 11 * 60_000, 640),
            envelope(T + 12 * 60_000, Payload::End(ReplayEnd { counts })),
        ]
    }

    #[test]
    fn the_end_of_a_run_logs_the_spans_the_edge_gap_rule_left_unpaired() {
        let messages = run_leaving_one_span_unpaired();
        let harness = Harness::new();
        let mut reader = harness.reader();
        let logs = captured(Level::INFO, || {
            (0..)
                .zip(&messages)
                .for_each(|(offset, message)| reader.process(message, (offset, 7)));
        });
        let end = lines(&logs, "replay run done");
        assert_eq!(end[0]["unpaired_spans"], 1, "{end:?}");
        let skeleton = whole_fixture_run_logs();
        let end = lines(&skeleton, "replay run done");
        assert_eq!(end[0].get("unpaired_spans"), None, "no edge gap rule");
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

    fn test_config() -> Config {
        Config {
            bootstrap_servers: "127.0.0.1:29092".into(),
            listen_port: 28090,
            log_filter: "info".into(),
        }
    }

    #[test]
    fn every_client_is_forbidden_to_create_the_topic() {
        for client in [
            metadata_config(&test_config()),
            consumer_config(&test_config()),
        ] {
            assert_eq!(client.get("allow.auto.create.topics"), Some("false"));
            assert_eq!(client.get("bootstrap.servers"), Some("127.0.0.1:29092"));
        }
    }

    #[test]
    fn consumer_commits_nothing_and_restarts_at_the_earliest_offset() {
        let client = consumer_config(&test_config());
        let expected = [
            ("group.id", GROUP_ID),
            ("enable.auto.commit", "false"),
            ("enable.auto.offset.store", "false"),
            ("auto.offset.reset", "earliest"),
            ("enable.partition.eof", "false"),
            ("fetch.queue.backoff.ms", "10"),
        ];
        for (key, value) in expected {
            assert_eq!(client.get(key), Some(value), "{key}");
        }
    }

    #[test]
    fn shelkyr_s_advertised_brokers_pass() {
        let ours = Ok(vec![("localhost".to_owned(), 29092)]);
        assert!(require_shelkyr_brokers(ours).is_ok());
    }

    #[test]
    fn a_foreign_advertised_broker_refuses_the_start() {
        let foreign = Ok(vec![
            ("localhost".to_owned(), 29092),
            ("redpanda".to_owned(), 9092),
        ]);
        let error = require_shelkyr_brokers(foreign).unwrap_err();
        assert!(error.to_string().contains("redpanda:9092"), "{error}");
    }

    #[test]
    fn no_advertised_broker_or_no_metadata_refuses_the_start() {
        assert!(require_shelkyr_brokers(Ok(vec![])).is_err());
        let failed = Err(KafkaError::MetadataFetch(
            rdkafka::types::RDKafkaErrorCode::BrokerTransportFailure,
        ));
        let error = require_shelkyr_brokers(failed).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("cannot read the cluster metadata"),
            "{error}"
        );
    }

    #[test]
    fn handle_hands_the_message_s_offset_to_the_tracker() {
        let harness = Harness::new();
        let mut reader = harness.reader();
        reader.handle(&owned(&harness.values[START], 1_661_054));
        let status = harness.tracker.lock().unwrap().status("v");
        assert_eq!(status.start_offset, Some(1_661_054));
    }

    #[test]
    fn drain_hands_every_message_to_the_reader_until_stopped() {
        let harness = Harness::new();
        let mut reader = harness.reader();
        let mut queue: std::collections::VecDeque<KafkaResult<OwnedMessage>> =
            [START, TRACE_SPAN, END]
                .iter()
                .zip(0_i64..)
                .map(|(kind, offset)| Ok(owned(&harness.values[*kind], offset)))
                .collect();
        let polled = std::cell::Cell::new(0);
        let stopped = || polled.get() >= 4;
        let poll = || {
            polled.set(polled.get() + 1);
            queue.pop_front()
        };
        drain(poll, &mut reader, &stopped, Duration::ZERO);
        let status = harness.tracker.lock().unwrap().status("v");
        assert!(status.done);
        assert_eq!(status.counts.trace_span, 1);
    }

    #[test]
    fn drain_pauses_after_a_broker_error() {
        let harness = Harness::new();
        let mut reader = harness.reader();
        let until = Instant::now() + Duration::from_millis(300);
        let stopped = || Instant::now() >= until;
        let polled = std::cell::Cell::new(0_u32);
        let poll = || -> Option<KafkaResult<OwnedMessage>> {
            polled.set(polled.get() + 1);
            Some(Err(KafkaError::NoMessageReceived))
        };
        drain(poll, &mut reader, &stopped, Duration::from_millis(100));
        assert!(
            polled.get() <= 4,
            "{} polls in 300 ms with a 100 ms pause",
            polled.get()
        );
    }

    #[test]
    fn pause_returns_at_once_when_stopped() {
        let started = Instant::now();
        assert!(pause(Duration::from_secs(60), &|| true));
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn pause_sleeps_its_duration_when_not_stopped() {
        let started = Instant::now();
        assert!(!pause(Duration::from_millis(120), &|| false));
        assert!(started.elapsed() >= Duration::from_millis(120));
    }

    #[test]
    fn wait_for_topic_returns_once_it_exists_and_says_it_waits_once() {
        let asked = std::cell::Cell::new(0);
        let exists = || {
            asked.set(asked.get() + 1);
            Ok(asked.get() >= 3)
        };
        let mut found = false;
        let logs = captured(Level::INFO, || {
            found = wait_for_topic(exists, &|| false, Duration::from_millis(1));
        });
        assert!(found);
        assert_eq!(asked.get(), 3);
        let waiting = "waiting for the topic: the first replay's reset creates it";
        assert_eq!(lines(&logs, waiting).len(), 1);
    }

    #[test]
    fn wait_for_topic_retries_after_a_metadata_error() {
        let asked = std::cell::Cell::new(0);
        let exists = || {
            asked.set(asked.get() + 1);
            match asked.get() {
                1 => Err(KafkaError::NoMessageReceived),
                _ => Ok(true),
            }
        };
        assert!(wait_for_topic(exists, &|| false, Duration::from_millis(1)));
        assert_eq!(asked.get(), 2);
    }

    #[test]
    fn wait_for_topic_gives_up_when_stopped() {
        let asked = std::cell::Cell::new(0);
        // A wait that missed the stop would ask forever: fail instead of hanging.
        let exists = || {
            asked.set(asked.get() + 1);
            assert!(asked.get() < 1000, "the stop was not seen");
            Ok(false)
        };
        assert!(!wait_for_topic(exists, &|| true, Duration::from_secs(60)));
    }

    #[test]
    fn liveness_follows_the_running_guard() {
        let liveness = Liveness::default();
        assert!(!liveness.is_running());
        let running = liveness.start();
        assert!(liveness.is_running());
        drop(running);
        assert!(!liveness.is_running());
    }

    #[test]
    fn liveness_is_false_after_a_panic_in_the_thread() {
        let liveness = Liveness::default();
        let running = liveness.start();
        let thread = std::thread::spawn(move || {
            let _running = running;
            panic!("the consumer thread fails");
        });
        assert!(thread.join().is_err());
        assert!(!liveness.is_running());
    }

    #[test]
    fn rfc3339_formats_utc_milliseconds() {
        assert_eq!(rfc3339(1_614_823_200_123), "2021-03-04T02:00:00.123Z");
    }

    #[test]
    fn rfc3339_of_an_out_of_range_instant_shows_the_number() {
        assert_eq!(rfc3339(i64::MAX), format!("{} ms (out of range)", i64::MAX));
    }

    const RUN: &str = "run-fixed-rate";
    /// 2021-03-04T02:00:00Z.
    const WINDOW_START: i64 = 1_614_823_200_000;
    const EVERY_MINUTE: &str =
        r#"{"detector":{"algorithm":"fixed_rate","anchor":"epoch","period_s":60},"name":"x"}"#;

    fn envelope(available_ms: i64, payload: Payload) -> ReplayMessage {
        ReplayMessage {
            experiment_id: "8704edb991a5ef24".into(),
            replay_run_id: RUN.into(),
            event_time_ms: available_ms,
            available_time_ms: available_ms,
            payload,
        }
    }

    fn start_of(experiment_config: &str) -> ReplayMessage {
        let start = crate::message::ReplayStart {
            experiment_name: "x".into(),
            experiment_config: experiment_config.into(),
            window_start_ms: WINDOW_START,
        };
        envelope(WINDOW_START, Payload::Start(start))
    }

    fn metric_at(available_ms: i64) -> ReplayMessage {
        let row = crate::message::MetricContainer {
            timestamp: available_ms / 1000,
            cmdb_id: "Tomcat01".into(),
            kpi_name: "OSLinux-CPU_CPU_CPUCpuUtil".into(),
            value: 37.5,
        };
        envelope(
            available_ms,
            Payload::Row(crate::message::Row::MetricContainer(row)),
        )
    }

    fn end_after(metric_container: u64) -> ReplayMessage {
        let counts = crate::message::SignalCounts {
            metric_container,
            ..Default::default()
        };
        envelope(
            WINDOW_START + 300_000,
            Payload::End(crate::message::ReplayEnd { counts }),
        )
    }

    /// A fixed-rate run of one detection a minute: rows at 0:30, 1:00, 2:30 and 2:40, then
    /// the end marker at 5:00.
    fn fixed_rate_run(reader: &mut Reader) {
        let messages = [
            start_of(EVERY_MINUTE),
            metric_at(WINDOW_START + 30_000),
            metric_at(WINDOW_START + 60_000),
            metric_at(WINDOW_START + 150_000),
            metric_at(WINDOW_START + 160_000),
            end_after(4),
        ];
        for (message, offset) in messages.iter().zip(0_i64..) {
            reader.process(message, (offset, 7));
        }
    }

    #[test]
    fn detections_are_written_in_sequence_before_the_run_is_done() {
        let harness = Harness::new();
        let mut reader = harness.reader();
        fixed_rate_run(&mut reader);
        let calls = harness.calls.lock().unwrap();
        let written: Vec<(i64, i64, bool)> = calls
            .inserted
            .iter()
            .map(|(detection, done)| (detection.sequence, detection.detected_at_ms, *done))
            .collect();
        assert_eq!(
            written,
            [
                (0, WINDOW_START + 60_000, false),
                (1, WINDOW_START + 150_000, false)
            ]
        );
        let status = harness.tracker.lock().unwrap().status("v");
        assert!(status.done);
        assert_eq!((status.detections, status.error), (2, None));
    }

    #[test]
    fn start_of_a_run_opens_it_in_the_store() {
        let harness = Harness::new();
        let mut reader = harness.reader();
        harness.feed(&mut reader, &[START]);
        let opened = harness.calls.lock().unwrap().opened.clone();
        assert_eq!(opened, [FIXTURE_RUN]);
    }

    #[test]
    fn closed_run_read_again_writes_nothing_and_logs_why() {
        let harness = Harness::new();
        let mut reader = harness.reader_with(false, false, RunState::Closed);
        let logs = captured(Level::INFO, || fixed_rate_run(&mut reader));
        assert!(harness.calls.lock().unwrap().inserted.is_empty());
        let status = harness.tracker.lock().unwrap().status("v");
        assert!(status.done);
        assert_eq!(status.error, None);
        let why = "replay run closed to writes in the database (scoring, done or failed): read \
                   again without writing";
        assert_eq!(lines(&logs, why).len(), 1);
    }

    #[test]
    fn unknown_run_is_an_error_naming_it_and_the_variable() {
        let harness = Harness::new();
        let mut reader = harness.reader_with(false, false, RunState::Unknown);
        fixed_rate_run(&mut reader);
        assert!(harness.calls.lock().unwrap().inserted.is_empty());
        let status = harness.tracker.lock().unwrap().status("v");
        let error = status.error.unwrap();
        let expected = format!("replay run {RUN} is unknown to the service's database");
        assert!(error.starts_with(&expected), "{error}");
        assert!(error.contains("check SHELKYR_DATABASE_URL"), "{error}");
        assert!(!status.done);
    }

    #[test]
    fn refused_write_logs_the_driver_s_detail_apart_from_the_status() {
        let harness = Harness::new();
        let mut reader = harness.reader_refusing(false, true);
        let logs = captured(Level::INFO, || fixed_rate_run(&mut reader));
        let line = lines(&logs, "the run is in error: it will not be reported done")[0];
        assert_eq!(
            line["detail"],
            "pool timed out while waiting for an open connection"
        );
        let status = harness.tracker.lock().unwrap().status("v");
        assert_eq!(
            status.error.as_deref(),
            Some("detection 0 was not written: no database connection was free in time")
        );
    }

    #[test]
    fn skeleton_run_writes_nothing() {
        let harness = Harness::new();
        let mut reader = harness.reader();
        harness.feed(&mut reader, &[START, 1, 2, 3, TRACE_SPAN, END]);
        assert!(harness.calls.lock().unwrap().inserted.is_empty());
        let status = harness.tracker.lock().unwrap().status("v");
        assert!(status.done);
        assert_eq!(status.detections, 0);
    }

    #[test]
    fn refused_write_puts_the_run_in_error_and_logs_it() {
        let harness = Harness::new();
        let mut reader = harness.reader_refusing(false, true);
        let logs = captured(Level::INFO, || fixed_rate_run(&mut reader));
        let status = harness.tracker.lock().unwrap().status("v");
        let error = status.error.unwrap();
        assert!(
            error.starts_with("detection 0 was not written: "),
            "{error}"
        );
        assert!(!status.done);
        assert_eq!(status.detections, 0);
        let lines = lines(&logs, "the run is in error: it will not be reported done");
        assert_eq!(lines.len(), 1, "the detector stops after the first failure");
        assert_eq!(lines[0]["level"], "ERROR");
    }

    #[test]
    fn refused_clear_puts_the_run_in_error_and_writes_nothing() {
        let harness = Harness::new();
        let mut reader = harness.reader_refusing(true, false);
        fixed_rate_run(&mut reader);
        let status = harness.tracker.lock().unwrap().status("v");
        let error = status.error.unwrap();
        assert!(
            error.starts_with("the run could not be opened in the database: "),
            "{error}"
        );
        assert!(harness.calls.lock().unwrap().inserted.is_empty());
        assert!(!status.done);
    }

    #[test]
    fn each_detection_written_is_logged() {
        let harness = Harness::new();
        let mut reader = harness.reader();
        let logs = captured(Level::INFO, || fixed_rate_run(&mut reader));
        let written = lines(&logs, "detection written");
        assert_eq!(written.len(), 2);
        assert_eq!(written[1]["sequence"], 1);
        assert_eq!(written[1]["detected_at"], "2021-03-04T02:02:30.000Z");
        assert_eq!(written[1]["stage"], "fixed_rate");
        let end = lines(&logs, "replay run done");
        assert_eq!(end[0]["detections"], 2);
    }

    #[test]
    fn configuration_error_is_logged_at_the_start() {
        let harness = Harness::new();
        let mut reader = harness.reader();
        let logs = captured(Level::INFO, || {
            reader.process(&start_of(r#"{"detector":{"algorithm":"nope"}}"#), (0, 7));
        });
        let errors = lines(&logs, "the run is in error: it will not be reported done");
        assert_eq!(errors.len(), 1);
        assert!(
            errors[0]["error"]
                .as_str()
                .unwrap()
                .contains("unknown variant `nope`")
        );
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

    /// A robust z experiment with a floor on its CPU family, from normal state
    /// `series-spread-test-v1`.
    const FLOORED: &str = r#"{"detector":{"agreeing_series":1,"agreement_minutes":3,"algorithm":"robust_z","families":{"cpu":["CPU_CPU_CPUCpuUtil"]},"min_deviation":{"families":["cpu"],"normal_state":"series-spread-test-v1","spreads":1.0},"min_history_minutes":0,"min_points":2,"quiet_minutes":15,"window_minutes":60,"z_min":10.0},"name":"x"}"#;

    /// A run of `experiment_config`: its start, two rows, its end marker.
    fn run_of(reader: &mut Reader, experiment_config: &str) {
        let messages = [
            start_of(experiment_config),
            metric_at(WINDOW_START + 30_000),
            metric_at(WINDOW_START + 60_000),
            end_after(2),
        ];
        for (message, offset) in messages.iter().zip(0_i64..) {
            reader.process(message, (offset, 7));
        }
    }

    #[test]
    fn start_of_an_open_run_reads_the_normal_state_its_detector_needs() {
        let harness = Harness::new();
        let mut reader = harness.reader();
        let logs = captured(Level::INFO, || run_of(&mut reader, FLOORED));
        let loaded = harness.calls.lock().unwrap().loaded.clone();
        let suffixes = vec!["CPU_CPU_CPUCpuUtil".to_owned()];
        assert_eq!(loaded, [("series-spread-test-v1".to_owned(), suffixes)]);
        let tracker = harness.tracker.lock().unwrap();
        assert_eq!(
            tracker.normal_state_needed(RUN),
            None,
            "handed to the detector"
        );
        let status = tracker.status("v");
        assert_eq!((status.done, status.error), (true, None));
        let line = lines(&logs, "normal state loaded");
        assert_eq!(line.len(), 1);
        assert_eq!(
            (&line[0]["normal_state"], &line[0]["series"]),
            (&Json::from("series-spread-test-v1"), &Json::from(1))
        );
    }

    #[test]
    fn a_normal_state_not_read_puts_the_run_in_error_and_writes_nothing() {
        let mut harness = Harness::new();
        harness.refuse_normal_state = true;
        let mut reader = harness.reader();
        let logs = captured(Level::INFO, || run_of(&mut reader, FLOORED));
        let status = harness.tracker.lock().unwrap().status("v");
        let error = status.error.unwrap();
        assert!(
            error.starts_with(
                "the normal state could not be loaded: normal state version \
                 series-spread-test-v1 is not in the service's database"
            ),
            "{error}"
        );
        assert!(!status.done);
        assert!(harness.calls.lock().unwrap().inserted.is_empty());
        let failed = lines(&logs, "the run is in error: it will not be reported done");
        assert_eq!(failed.len(), 1);
    }

    /// A robust z experiment with no z family and the rule `cpu_high` of the rule table, its
    /// levels from normal state `rule-levels-test-v1`, deciding on one reading.
    const RULED: &str = r#"{"detector":{"agreeing_series":1,"agreement_minutes":3,"algorithm":"robust_z","families":{},"min_history_minutes":0,"min_points":2,"quiet_minutes":15,"rule_levels":{"hold_readings":1,"min_calls":10,"min_tier_spans":20,"normal_state":"rule-levels-test-v1","pairing_minutes":10,"rise_within_minutes":5,"rules":["cpu_high"],"tiers":{"MG":["MG01","MG02"]}},"window_minutes":60,"z_min":10.0},"name":"x"}"#;

    #[test]
    fn start_of_an_open_run_reads_the_rule_levels_its_detector_needs() {
        let harness = Harness::new();
        let mut reader = harness.reader();
        let logs = captured(Level::INFO, || run_of(&mut reader, RULED));
        let loaded = harness.calls.lock().unwrap().loaded.clone();
        let rules = vec!["cpu_high".to_owned()];
        assert_eq!(loaded, [("rule-levels-test-v1".to_owned(), rules)]);
        let tracker = harness.tracker.lock().unwrap();
        assert_eq!(
            tracker.rule_levels_needed(RUN),
            None,
            "handed to the detector"
        );
        let status = tracker.status("v");
        assert_eq!((status.done, status.error), (true, None));
        let inserted = harness.calls.lock().unwrap().inserted.clone();
        let evidence: Vec<&Json> = inserted.iter().map(|(row, _)| &row.evidence).collect();
        assert_eq!(evidence.len(), 1, "one episode: {evidence:?}");
        assert_eq!(
            (&evidence[0]["rule"], &evidence[0]["level"]),
            (&Json::from("cpu_high"), &Json::from(30.0))
        );
        let line = lines(&logs, "rule levels loaded");
        assert_eq!(line.len(), 1);
        assert_eq!(
            (&line[0]["normal_state"], &line[0]["series"]),
            (&Json::from("rule-levels-test-v1"), &Json::from(1))
        );
    }

    #[test]
    fn a_run_with_a_floor_and_a_rule_table_reads_both_normal_states() {
        let both = FLOORED.replace(
            r#""z_min":10.0}"#,
            r#""z_min":10.0,"rule_levels":{"hold_readings":1,"min_calls":10,"min_tier_spans":20,"normal_state":"rule-levels-test-v1","pairing_minutes":10,"rise_within_minutes":5,"rules":["memory_rise"],"tiers":{"MG":["MG01","MG02"]}}}"#,
        );
        let harness = Harness::new();
        let mut reader = harness.reader();
        run_of(&mut reader, &both);
        let loaded = harness.calls.lock().unwrap().loaded.clone();
        let expected = [
            (
                "series-spread-test-v1".to_owned(),
                vec!["CPU_CPU_CPUCpuUtil".to_owned()],
            ),
            (
                "rule-levels-test-v1".to_owned(),
                vec!["memory_rise".to_owned()],
            ),
        ];
        assert_eq!(loaded, expected);
        let status = harness.tracker.lock().unwrap().status("v");
        assert_eq!((status.done, status.error), (true, None));
    }

    #[test]
    fn rule_levels_not_read_put_the_run_in_error_and_write_nothing() {
        let mut harness = Harness::new();
        harness.refuse_normal_state = true;
        let mut reader = harness.reader();
        run_of(&mut reader, RULED);
        let status = harness.tracker.lock().unwrap().status("v");
        let error = status.error.unwrap();
        assert_eq!(
            error,
            "the normal state could not be loaded: normal state version rule-levels-test-v1 is \
             not in the service's database: expected a version written by the fit step \
             (pipelines/src/steps/fit_rule_levels.py)"
        );
        assert!(!status.done);
        assert!(harness.calls.lock().unwrap().inserted.is_empty());
    }

    #[test]
    fn a_run_closed_to_writes_or_unknown_reads_no_normal_state() {
        for state in [RunState::Closed, RunState::Unknown] {
            let harness = Harness::new();
            let mut reader = harness.reader_with(false, false, state);
            run_of(&mut reader, FLOORED);
            assert!(harness.calls.lock().unwrap().loaded.is_empty(), "{state:?}");
        }
        let harness = Harness::new();
        let mut reader = harness.reader_with(false, false, RunState::Closed);
        run_of(&mut reader, FLOORED);
        let status = harness.tracker.lock().unwrap().status("v");
        assert_eq!(
            (status.done, status.error),
            (true, None),
            "followed, not written"
        );
    }

    #[test]
    fn a_run_without_a_floor_reads_no_normal_state() {
        let harness = Harness::new();
        let mut reader = harness.reader();
        fixed_rate_run(&mut reader);
        assert!(harness.calls.lock().unwrap().loaded.is_empty());
    }

    #[test]
    fn rows_of_an_earlier_reading_deleted_at_the_start_are_logged_when_there_are_some() {
        for (deleted, expected) in [(0, None), (1, Some(1)), (3, Some(3))] {
            let harness = Harness::new();
            let mut reader = harness.reader_with(false, false, RunState::Open { deleted });
            let logs = captured(Level::INFO, || fixed_rate_run(&mut reader));
            let line = lines(
                &logs,
                "detections of an earlier reading of this run deleted",
            );
            let logged: Vec<u64> = line
                .iter()
                .map(|line| line["deleted"].as_u64().unwrap())
                .collect();
            assert_eq!(
                logged,
                expected.into_iter().collect::<Vec<_>>(),
                "{deleted}"
            );
        }
    }
}
