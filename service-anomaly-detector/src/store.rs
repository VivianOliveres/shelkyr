//! The service's Postgres: one pool, the writes of the `detection` table, the read of a
//! normal state (`series_spreads` and `rule_levels`, at the start of a run whose detector
//! needs one) and the probe of `/ready`.
//!
//! The consumer thread writes synchronously: a detection is committed before the next message
//! is processed, so every row of a run is committed before its end marker makes it done (the
//! `replay` skill, "Contract of a service under replay"). The writes block that thread on the
//! runtime's handle; it is not a runtime thread, so blocking there is allowed.
//!
//! A run read again from its start (a service restarted, or reset to the start of a run)
//! writes its detections again. Its start message first deletes the rows the run already has,
//! as a step deletes before it writes: the run then ends with exactly the rows of its last
//! reading, none duplicated and none stale. An upsert on (run, sequence) would leave stale
//! rows behind whenever the second reading emits fewer detections than the first.
//!
//! A run is written only while its `replay_run` row is `started` or `published`
//! (`WRITABLE_STATUSES`). The replayer sets it `scoring` before it reads a row to score, then
//! `done`, or `failed` from any status (`pipelines/src/replayer/run_registry.py`;
//! `.claude/decisions/architecture.md`, 2026-12-01). What the code guarantees:
//! - Every write, the delete at the start and each insert, is one statement that also checks
//!   that row exists with a writable status, under a share lock on it. The replayer's UPDATE
//!   of the status waits for a write in progress, and a write that waited for that UPDATE
//!   sees the new status and writes nothing. So no row of a run is deleted or inserted once
//!   the run is `scoring`, `done` or `failed` in the database: the rows the replayer scores
//!   are the rows the run ends with, whenever the service is restarted.
//! - A run closed to writes at its start message (the topic keeps the last run after it is
//!   scored, and a restart of the service, during the score or after it, reads it again) is
//!   followed without writing: its rows stay what it is scored on.
//! - A run found closed at an insert (the replayer moved on during this reading: it began
//!   the score after an earlier reading reported the run done, its wait timed out, or it was
//!   stopped) puts the run in error: what it detected after that point is in no row.
//! - A run unknown at its start is an error of the run: the replayer writes the row before it
//!   publishes, so the service is not on the replayer's database.
//!
//! An error shown on `/status` says what failed in fixed words, the SQLSTATE and the
//! constraint name at most: a server message can quote the role or the database name, parts
//! of the URL. The driver's own message goes to the service's log only (`StoreError::detail`).

use std::time::Duration;

use chrono::{DateTime, Utc};
use sqlx::Connection;
use sqlx::postgres::{PgConnectOptions, PgPool, PgPoolOptions};
use tokio::runtime::Handle;

use crate::min_deviation::{PAYLOAD_KIND, SeriesSpreads, spread_of};
use crate::rule_levels::{self, LevelTable, RuleLevelsRequest, level_of, levels_of};
use crate::tracker::Detection;

/// The consumer thread is the only writer; the second connection serves `/ready`.
const MAX_CONNECTIONS: u32 = 2;
const ACQUIRE_TIMEOUT: Duration = Duration::from_secs(5);
/// One call of the consumer thread to the database, acquisition included.
const WRITE_TIMEOUT: Duration = Duration::from_secs(10);
const PROBE_TIMEOUT: Duration = Duration::from_secs(2);

/// The values of `replay_run.status` under which the service writes a run: the replayer has
/// neither begun to read its rows (`scoring`) nor ended it (`done`, `failed`). The one
/// definition in the crate, bound into each writing statement. The statuses themselves are
/// the schema's (the CHECK of the column, `infra-local/migrations/`): the tests set runs to
/// each status through it, and a run at `started` or `published` must be written and one
/// at any other status must not, so a value misspelled or missing here fails them.
const WRITABLE_STATUSES: [&str; 2] = ["started", "published"];

/// What failed. The message says it without quoting the database: it reaches `/status`.
#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error("{}", database_summary(.0))]
    Database(#[source] sqlx::Error),
    #[error("no answer from the database within {} s", WRITE_TIMEOUT.as_secs())]
    Timeout,
    #[error("detected_at of {0} ms is not a representable instant")]
    InstantOutOfRange(i64),
    #[error(
        "replay run {0} is no longer open in the service's database (being scored or \
         finished, or its row is gone): its detections can no longer be written"
    )]
    RunNotOpen(String),
    #[error(
        "normal state version {0} is not in the service's database: expected a version written \
         by the fit step (pipelines/src/steps/fit_series_spread.py)"
    )]
    UnknownNormalState(String),
    #[error(
        "normal state version {version}, component {component}, series {series}: payload_kind \
         {found}, expected {PAYLOAD_KIND}"
    )]
    PayloadKind {
        version: String,
        component: String,
        series: String,
        found: String,
    },
    #[error(
        "normal state version {version}, component {component}, series {series}: the payload \
         is not a {PAYLOAD_KIND}: {reason}"
    )]
    Payload {
        version: String,
        component: String,
        series: String,
        reason: String,
    },
    #[error(
        "normal state version {0} is not in the service's database: expected a version written \
         by the fit step (pipelines/src/steps/fit_rule_levels.py)"
    )]
    UnknownRuleLevels(String),
    #[error("normal state version {version} is of kind {found}: expected {expected}")]
    NormalStateKind {
        version: String,
        found: String,
        expected: &'static str,
    },
    #[error("normal state version {version}, component {component}, series {series}: {reason}")]
    RuleLevel {
        version: String,
        component: String,
        series: String,
        reason: String,
    },
    #[error(
        "normal state version {version} holds no level of rule {rule}, which the experiment \
         enables: expected at least one row of each fitted rule of rule_levels.rules"
    )]
    NoRuleLevel { version: String, rule: &'static str },
}

impl From<sqlx::Error> for StoreError {
    fn from(error: sqlx::Error) -> Self {
        StoreError::Database(error)
    }
}

impl StoreError {
    /// The driver's message, for the service's log only. It never holds the password: sqlx
    /// formats none into an error, and the server does not echo it.
    pub fn detail(&self) -> Option<String> {
        match self {
            StoreError::Database(error) => Some(error.to_string()),
            _ => None,
        }
    }
}

/// A database error in fixed words: the SQLSTATE and the constraint are the schema's, the
/// server's message is not shown.
fn database_summary(error: &sqlx::Error) -> String {
    match error {
        sqlx::Error::Database(refusal) => {
            let code = refusal
                .code()
                .map_or_else(String::new, |code| format!(", SQLSTATE {code}"));
            let constraint = refusal
                .constraint()
                .map_or_else(String::new, |name| format!(", constraint {name}"));
            format!("the database refused the statement{code}{constraint}")
        }
        sqlx::Error::Io(_) => "the connection to the database failed".into(),
        sqlx::Error::PoolTimedOut => "no database connection was free in time".into(),
        sqlx::Error::PoolClosed => "the database pool is closed".into(),
        _ => "a database error (its message is in the service's log)".into(),
    }
}

/// The pool, connected once: the start fails when the database does not answer.
pub async fn connect(options: PgConnectOptions) -> Result<PgPool, sqlx::Error> {
    PgPoolOptions::new()
        .max_connections(MAX_CONNECTIONS)
        .acquire_timeout(ACQUIRE_TIMEOUT)
        .connect_with(options)
        .await
}

/// The probe of `/ready`: a connection answers a ping in time.
pub async fn answers(pool: &PgPool) -> bool {
    let ping = async {
        let mut connection = pool.acquire().await?;
        connection.ping().await
    };
    matches!(tokio::time::timeout(PROBE_TIMEOUT, ping).await, Ok(Ok(())))
}

/// A run's `replay_run` row, at its start message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunState {
    /// `started` or `published`: the rows an earlier reading wrote are deleted, this many.
    Open { deleted: u64 },
    /// `scoring`, `done` or `failed`: closed to writes. Followed, never written.
    Closed,
    /// No row: the service is not on the replayer's database.
    Unknown,
}

/// The state of a run at its start, and the delete of an open run's earlier rows, in one
/// statement under a share lock on its `replay_run` row.
pub async fn open_run(pool: &PgPool, replay_run_id: &str) -> Result<RunState, StoreError> {
    let found = sqlx::query!(
        r#"WITH run AS (
               SELECT status = ANY($2::text[]) AS open FROM replay_run
               WHERE replay_run_id = $1
               FOR SHARE
           ), deleted AS (
               DELETE FROM detection
               WHERE replay_run_id = $1 AND EXISTS (SELECT 1 FROM run WHERE open)
               RETURNING 1
           )
           SELECT (SELECT open FROM run) AS "open?",
                  (SELECT count(*) FROM deleted) AS "deleted!""#,
        replay_run_id,
        &WRITABLE_STATUSES[..] as &[&str],
    )
    .fetch_one(pool)
    .await?;
    Ok(match found.open {
        Some(true) => RunState::Open {
            deleted: found.deleted.unsigned_abs(),
        },
        Some(false) => RunState::Closed,
        None => RunState::Unknown,
    })
}

/// Inserts a detection while its run is open; `RunNotOpen` when the run is closed to writes
/// or has no row.
pub async fn insert_detection(pool: &PgPool, detection: &Detection) -> Result<(), StoreError> {
    let detected_at = DateTime::<Utc>::from_timestamp_millis(detection.detected_at_ms)
        .ok_or(StoreError::InstantOutOfRange(detection.detected_at_ms))?;
    let inserted = sqlx::query!(
        "INSERT INTO detection (replay_run_id, sequence, experiment_id, stage, detected_at, \
         component, score, evidence) \
         SELECT $1::text, $2::bigint, $3::text, $4::text, $5::timestamptz, $6::text, \
                $7::float8, $8::jsonb \
         WHERE EXISTS (SELECT 1 FROM replay_run \
                       WHERE replay_run_id = $1 AND status = ANY($9::text[]) FOR SHARE)",
        detection.replay_run_id,
        detection.sequence,
        detection.experiment_id,
        detection.stage,
        detected_at,
        detection.component,
        detection.score,
        detection.evidence,
        &WRITABLE_STATUSES[..] as &[&str],
    )
    .execute(pool)
    .await?;
    if inserted.rows_affected() == 0 {
        return Err(StoreError::RunNotOpen(detection.replay_run_id.clone()));
    }
    Ok(())
}

/// The spreads of normal state `version` for the series whose name ends with one of
/// `suffixes`, by (component, series). An unknown version, a row of another payload kind or
/// a payload that is not one of `PAYLOAD_KIND` is an error naming it, never a default.
pub async fn series_spreads(
    pool: &PgPool,
    version: &str,
    suffixes: &[String],
) -> Result<SeriesSpreads, StoreError> {
    let known = sqlx::query_scalar!(
        r#"SELECT EXISTS (SELECT 1 FROM normal_state_version WHERE version_id = $1) AS "known!""#,
        version
    )
    .fetch_one(pool)
    .await?;
    if !known {
        return Err(StoreError::UnknownNormalState(version.to_owned()));
    }
    // `right`, not LIKE: an `_` of a suffix is a character, not a wildcard. The rows come in
    // no defined order (and a locale's order is not byte order): they are keyed in a map.
    let rows = sqlx::query_as!(
        StateRow,
        r#"SELECT component, series, payload_kind, payload::text AS "payload!"
           FROM normal_state
           WHERE version_id = $1
             AND EXISTS (SELECT 1 FROM unnest($2::text[]) AS suffix
                         WHERE right(series, length(suffix)) = suffix)"#,
        version,
        suffixes
    )
    .fetch_all(pool)
    .await?;
    rows.into_iter().map(|row| row.spread(version)).collect()
}

/// The levels of normal state `request.version` for the fitted rules it enables, by
/// (component, series). Every row of the version is checked (`rule_levels::level_of`), the rows
/// of a rule not enabled or not fitted included: an unknown version, a version of another kind,
/// a row that is not a level of the rule of its series, or a fitted rule enabled without any
/// row is an error naming it, never a default. The rows of a rule that is not fitted are then
/// left out (`rule_levels::levels_of`).
pub async fn rule_levels(
    pool: &PgPool,
    request: &RuleLevelsRequest,
) -> Result<LevelTable, StoreError> {
    let version = request.version.as_str();
    check_rule_levels_kind(pool, version).await?;
    // The rows come in no defined order: they are keyed in a map.
    let rows = sqlx::query_as!(
        StateRow,
        r#"SELECT component, series, payload_kind, payload::text AS "payload!"
           FROM normal_state WHERE version_id = $1"#,
        version
    )
    .fetch_all(pool)
    .await?;
    let levels = rows
        .into_iter()
        .map(|row| row.level(version))
        .collect::<Result<Vec<_>, StoreError>>()?;
    levels_of(levels, &request.rules).map_err(|rule| StoreError::NoRuleLevel {
        version: version.to_owned(),
        rule: rule.name(),
    })
}

/// Version `version` exists and is of kind `rule_levels::KIND`.
async fn check_rule_levels_kind(pool: &PgPool, version: &str) -> Result<(), StoreError> {
    let kind = sqlx::query_scalar!(
        "SELECT kind FROM normal_state_version WHERE version_id = $1",
        version
    )
    .fetch_optional(pool)
    .await?
    .ok_or_else(|| StoreError::UnknownRuleLevels(version.to_owned()))?;
    if kind != rule_levels::KIND {
        return Err(StoreError::NormalStateKind {
            version: version.to_owned(),
            found: kind,
            expected: rule_levels::KIND,
        });
    }
    Ok(())
}

/// A `normal_state` row, its payload as JSON text.
struct StateRow {
    component: String,
    series: String,
    payload_kind: String,
    payload: String,
}

impl StateRow {
    /// Its key and its spread, when it is a row of `PAYLOAD_KIND` of version `version`.
    fn spread(self, version: &str) -> Result<((String, String), f64), StoreError> {
        if self.payload_kind != PAYLOAD_KIND {
            return Err(StoreError::PayloadKind {
                version: version.to_owned(),
                component: self.component,
                series: self.series,
                found: self.payload_kind,
            });
        }
        match spread_of(&self.payload) {
            Ok(spread) => Ok(((self.component, self.series), spread)),
            Err(reason) => Err(StoreError::Payload {
                version: version.to_owned(),
                component: self.component,
                series: self.series,
                reason,
            }),
        }
    }

    /// Its key and its level, when it is a level of the rule of its series, of version
    /// `version`.
    fn level(self, version: &str) -> Result<((String, String), rule_levels::Level), StoreError> {
        match level_of(
            (&self.component, &self.series),
            &self.payload_kind,
            &self.payload,
        ) {
            Ok(level) => Ok(((self.component, self.series), level)),
            Err(reason) => Err(StoreError::RuleLevel {
                version: version.to_owned(),
                component: self.component,
                series: self.series,
                reason,
            }),
        }
    }
}

/// Where the consumer thread writes a run's detections and reads its normal state. Blocking.
pub trait DetectionStore: Send {
    /// `open_run`, at the start message of a run.
    fn open_run(&self, replay_run_id: &str) -> Result<RunState, StoreError>;
    /// `series_spreads`, at the start message of a run whose detector needs them.
    fn series_spreads(
        &self,
        version: &str,
        suffixes: &[String],
    ) -> Result<SeriesSpreads, StoreError>;
    /// `rule_levels`, at the start message of a run whose detector needs them.
    fn rule_levels(&self, request: &RuleLevelsRequest) -> Result<LevelTable, StoreError>;
    /// Returns once the row is committed.
    fn insert(&self, detection: &Detection) -> Result<(), StoreError>;
}

/// The store of the service: Postgres, from the consumer thread.
pub struct PgStore {
    pool: PgPool,
    runtime: Handle,
}

impl PgStore {
    /// `runtime` drives the pool's I/O; the caller must not be one of its threads.
    pub fn new(pool: PgPool, runtime: Handle) -> Self {
        Self { pool, runtime }
    }
}

/// `write`, or `Timeout` once it has taken `WRITE_TIMEOUT`.
async fn within_write_timeout<T>(
    write: impl Future<Output = Result<T, StoreError>>,
) -> Result<T, StoreError> {
    tokio::time::timeout(WRITE_TIMEOUT, write)
        .await
        .unwrap_or(Err(StoreError::Timeout))
}

impl DetectionStore for PgStore {
    fn open_run(&self, replay_run_id: &str) -> Result<RunState, StoreError> {
        self.runtime
            .block_on(within_write_timeout(open_run(&self.pool, replay_run_id)))
    }

    fn insert(&self, detection: &Detection) -> Result<(), StoreError> {
        self.runtime.block_on(within_write_timeout(insert_detection(
            &self.pool, detection,
        )))
    }

    fn series_spreads(
        &self,
        version: &str,
        suffixes: &[String],
    ) -> Result<SeriesSpreads, StoreError> {
        self.runtime.block_on(within_write_timeout(series_spreads(
            &self.pool, version, suffixes,
        )))
    }

    fn rule_levels(&self, request: &RuleLevelsRequest) -> Result<LevelTable, StoreError> {
        self.runtime
            .block_on(within_write_timeout(rule_levels(&self.pool, request)))
    }
}

/// Database tests: each gets an ephemeral database of the test cluster with every migration
/// of `infra-local/migrations/` applied (`.claude/rules/lang/rust.md`, "Database tests").
#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    use serde_json::json;
    use sqlx::PgConnection;

    use crate::consumer::Reader;
    use crate::isolation::database_url_problem;
    use crate::message::{
        Decoder, MetricContainer, Payload, ReplayEnd, ReplayMessage, ReplayStart, Row, SignalCounts,
    };
    use crate::rule_levels::RuleName;
    use crate::tracker::{Status, Tracker};

    const MIGRATIONS: &str = "../infra-local/migrations";
    /// The schema of the ephemeral databases: the stack's migrations, read in place.
    static MIGRATOR: sqlx::migrate::Migrator = sqlx::migrate!("../infra-local/migrations");

    /// A database test. What `#[sqlx::test]` expands to (sqlx 0.8,
    /// `sqlx-macros-core/src/test_attr.rs`), with one step first: the check of `DATABASE_URL`
    /// before sqlx's harness connects to it. A test binary run by hand with another
    /// project's `DATABASE_URL` then refuses before any connection, whatever it was built
    /// with (`build.rs` covers the builds).
    macro_rules! database_test {
        (async fn $name:ident($pool:ident: PgPool $(,)?) $body:block) => {
            #[test]
            fn $name() {
                async fn $name($pool: PgPool) $body
                run_database_test(concat!(module_path!(), "::", stringify!($name)), $name);
            }
        };
    }

    fn run_database_test<Fut: Future<Output = ()>>(
        test_path: &'static str,
        test: fn(PgPool) -> Fut,
    ) {
        require_test_database();
        let mut args = sqlx::testing::TestArgs::new(test_path);
        args.migrator(&MIGRATOR);
        sqlx::testing::TestFn::run_test(test, args);
    }

    /// sqlx's harness reads `DATABASE_URL` and creates databases there: it must be the test
    /// cluster, or at least a Shelkyr database. The message never quotes the URL.
    fn require_test_database() {
        let Ok(url) = std::env::var("DATABASE_URL") else {
            panic!(
                "DATABASE_URL is not set: run the database tests from service-anomaly-detector/ \
                 (its .cargo/config.toml names the test cluster) or with `just test-rust`"
            );
        };
        if let Some(problem) = database_url_problem(&url) {
            panic!(
                "refusing to run the database tests: DATABASE_URL is not a Shelkyr database \
                 ({problem}). Run them from service-anomaly-detector/ or with `just test-rust`"
            );
        }
    }
    const EXPERIMENT: &str = "e1e2e3e4e5e6e7e8";
    const OTHER_EXPERIMENT: &str = "f1f2f3f4f5f6f7f8";
    const RUN: &str = "0a1b2c3d4e5f60718293a4b5c6d7e8f9";
    const OTHER_RUN: &str = "9f8e7d6c5b4a39281706f5e4d3c2b1a0";
    /// 2021-03-04T02:00:00Z.
    const WINDOW_START: i64 = 1_614_823_200_000;
    const EVERY_MINUTE: &str =
        r#"{"detector":{"algorithm":"fixed_rate","anchor":"epoch","period_s":60},"name":"x"}"#;

    /// The rows the replayer writes before it publishes a run's start message.
    async fn register_run(pool: &PgPool, experiment_id: &str, replay_run_id: &str) {
        sqlx::query!(
            "INSERT INTO experiment (experiment_id, name, config) VALUES ($1, 'x', '{}') \
             ON CONFLICT DO NOTHING",
            experiment_id
        )
        .execute(pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO replay_run (replay_run_id, experiment_id, window_start, window_end) \
             VALUES ($1, $2, '2021-03-04T02:00:00Z', '2021-03-04T02:05:00Z')",
            replay_run_id,
            experiment_id
        )
        .execute(pool)
        .await
        .unwrap();
    }

    fn detection(replay_run_id: &str, experiment_id: &str, sequence: i64) -> Detection {
        Detection {
            replay_run_id: replay_run_id.into(),
            experiment_id: experiment_id.into(),
            sequence,
            stage: "fixed_rate",
            detected_at_ms: WINDOW_START + 60_000 * (sequence + 1) + 250,
            component: None,
            score: None,
            evidence: json!({"tick": "t", "period_s": 60, "anchor": "epoch"}),
        }
    }

    /// One stored row, as text where the database renders it: what must be the same, byte for
    /// byte, from one reading of a run to the next.
    #[derive(Debug, PartialEq)]
    struct Stored {
        replay_run_id: String,
        sequence: i64,
        experiment_id: String,
        stage: String,
        detected_at: String,
        component: Option<String>,
        score: Option<f64>,
        evidence: String,
    }

    /// Read on a connection of its own: what another session, the scorer, sees committed.
    async fn stored(pool: &PgPool, replay_run_id: &str) -> Vec<Stored> {
        let mut own = PgConnection::connect_with(&pool.connect_options())
            .await
            .unwrap();
        sqlx::query_as!(
            Stored,
            r#"SELECT replay_run_id, sequence, experiment_id, stage,
                      to_char(detected_at AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS.MS"Z"') AS "detected_at!",
                      component, score, evidence::text AS "evidence!"
               FROM detection WHERE replay_run_id = $1 ORDER BY sequence"#,
            replay_run_id
        )
        .fetch_all(&mut own)
        .await
        .unwrap()
    }

    database_test! {
    async fn inserted_detection_is_stored_with_its_ids_and_values(pool: PgPool) {
        register_run(&pool, EXPERIMENT, RUN).await;
        let mut first = detection(RUN, EXPERIMENT, 0);
        first.component = Some("Tomcat01".into());
        first.score = Some(0.75);
        insert_detection(&pool, &first).await.unwrap();
        insert_detection(&pool, &detection(RUN, EXPERIMENT, 1))
            .await
            .unwrap();
        let rows = stored(&pool, RUN).await;
        assert_eq!(
            rows[0],
            Stored {
                replay_run_id: RUN.into(),
                sequence: 0,
                experiment_id: EXPERIMENT.into(),
                stage: "fixed_rate".into(),
                detected_at: "2021-03-04T02:01:00.250Z".into(),
                component: Some("Tomcat01".into()),
                score: Some(0.75),
                evidence: r#"{"tick": "t", "anchor": "epoch", "period_s": 60}"#.into(),
            }
        );
        assert_eq!((rows[1].sequence, rows[1].component.as_deref()), (1, None));
        assert_eq!(rows.len(), 2);
    }
    }

    database_test! {
    async fn detection_under_another_experiment_than_its_run_s_is_refused(pool: PgPool) {
        register_run(&pool, EXPERIMENT, RUN).await;
        register_run(&pool, OTHER_EXPERIMENT, OTHER_RUN).await;
        let error = insert_detection(&pool, &detection(RUN, OTHER_EXPERIMENT, 0))
            .await
            .unwrap_err();
        let StoreError::Database(sqlx::Error::Database(refusal)) = &error else {
            panic!("expected a refusal of the database, got {error}");
        };
        assert_eq!(
            refusal.constraint(),
            Some("detection_replay_run_id_experiment_id_fkey")
        );
        assert!(stored(&pool, RUN).await.is_empty());
        // Shown on /status: fixed words, the SQLSTATE and the constraint, not the server's text.
        assert_eq!(
            error.to_string(),
            "the database refused the statement, SQLSTATE 23503, constraint \
             detection_replay_run_id_experiment_id_fkey"
        );
        let detail = error.detail().unwrap();
        assert!(detail.contains("violates foreign key constraint"), "{detail}");
    }
    }

    database_test! {
    async fn detection_of_a_run_not_registered_is_refused(pool: PgPool) {
        let error = insert_detection(&pool, &detection(RUN, EXPERIMENT, 0)).await;
        assert!(matches!(&error, Err(StoreError::RunNotOpen(run)) if run == RUN), "{error:?}");
    }
    }

    database_test! {
    async fn detection_at_an_instant_postgres_cannot_hold_is_refused_before_the_query(
        pool: PgPool,
    ) {
        let mut far = detection(RUN, EXPERIMENT, 0);
        far.detected_at_ms = i64::MAX;
        let error = insert_detection(&pool, &far).await.unwrap_err();
        assert!(
            matches!(error, StoreError::InstantOutOfRange(i64::MAX)),
            "{error}"
        );
    }
    }

    database_test! {
    async fn open_run_deletes_that_run_s_rows_only(pool: PgPool) {
        register_run(&pool, EXPERIMENT, RUN).await;
        register_run(&pool, EXPERIMENT, OTHER_RUN).await;
        for sequence in 0..3 {
            insert_detection(&pool, &detection(RUN, EXPERIMENT, sequence))
                .await
                .unwrap();
        }
        insert_detection(&pool, &detection(OTHER_RUN, EXPERIMENT, 0))
            .await
            .unwrap();
        assert_eq!(open_run(&pool, RUN).await.unwrap(), RunState::Open { deleted: 3 });
        assert!(stored(&pool, RUN).await.is_empty());
        assert_eq!(stored(&pool, OTHER_RUN).await.len(), 1);
        let other = open_run(&pool, OTHER_RUN).await.unwrap();
        assert_eq!(other, RunState::Open { deleted: 1 });
    }
    }

    database_test! {
    async fn open_run_of_a_run_closed_to_writes_or_unknown_touches_nothing(pool: PgPool) {
        for status in CLOSED_STATUSES {
            let run = run_at(status);
            register_run(&pool, EXPERIMENT, &run).await;
            insert_detection(&pool, &detection(&run, EXPERIMENT, 0))
                .await
                .unwrap();
            set_status(&pool, &run, status).await;
            let state = open_run(&pool, &run).await.unwrap();
            assert_eq!(state, RunState::Closed, "at {status}");
            assert_eq!(stored(&pool, &run).await.len(), 1, "at {status}");
        }
        assert_eq!(open_run(&pool, OTHER_RUN).await.unwrap(), RunState::Unknown);
    }
    }

    database_test! {
    async fn a_run_started_or_published_is_written(pool: PgPool) {
        // The contract's values, not `WRITABLE_STATUSES`: a change to the constant must fail
        // here.
        for status in ["started", "published"] {
            let run = run_at(status);
            register_run(&pool, EXPERIMENT, &run).await;
            set_status(&pool, &run, status).await;
            let inserted = insert_detection(&pool, &detection(&run, EXPERIMENT, 0)).await;
            assert!(inserted.is_ok(), "at {status}: {inserted:?}");
            let state = open_run(&pool, &run).await.unwrap();
            assert_eq!(state, RunState::Open { deleted: 1 }, "at {status}");
            assert!(stored(&pool, &run).await.is_empty(), "at {status}");
        }
    }
    }

    /// The statuses of a run the service must not write: being scored, or ended.
    const CLOSED_STATUSES: [&str; 3] = ["scoring", "done", "failed"];

    /// A run id of its own for each status a test goes through, in one database.
    fn run_at(status: &str) -> String {
        format!("{RUN}-{status}")
    }

    /// The replayer's update of a run's status (`pipelines/src/replayer/run_registry.py`,
    /// `_UPDATE_STATUS`): `finished_at` is set at `done` and `failed` only, so a run at
    /// `scoring` still has it null. It takes the row lock of `replay_run`.
    /// A status the CHECK of `replay_run.status` does not hold fails the test, naming it.
    async fn set_status(db: impl sqlx::PgExecutor<'_>, replay_run_id: &str, status: &str) {
        sqlx::query!(
            "UPDATE replay_run \
             SET status = $2, finished_at = CASE WHEN $2 IN ('done', 'failed') THEN now() END \
             WHERE replay_run_id = $1",
            replay_run_id,
            status
        )
        .execute(db)
        .await
        .unwrap_or_else(|error| panic!("status {status} was not set: {error}"));
    }

    database_test! {
    async fn store_insert_returns_once_the_row_is_committed(pool: PgPool) {
        register_run(&pool, EXPERIMENT, RUN).await;
        let store = PgStore::new(pool.clone(), Handle::current());
        // From a thread that is not the runtime's, as the consumer thread.
        tokio::task::spawn_blocking(move || store.insert(&detection(RUN, EXPERIMENT, 0)))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(stored(&pool, RUN).await.len(), 1);
    }
    }

    fn envelope(replay_run_id: &str, available_ms: i64, payload: Payload) -> ReplayMessage {
        ReplayMessage {
            experiment_id: EXPERIMENT.into(),
            replay_run_id: replay_run_id.into(),
            event_time_ms: available_ms,
            available_time_ms: available_ms,
            payload,
        }
    }

    /// A run of one detection a minute: rows at 0:30, 1:00, 1:00, 3:10 and 3:59, the end
    /// marker at 5:00. It detects at 1:00 and at 3:10, never at the marker.
    fn fixed_rate_run(replay_run_id: &str) -> Vec<ReplayMessage> {
        let start = ReplayStart {
            experiment_name: "x".into(),
            experiment_config: EVERY_MINUTE.into(),
            window_start_ms: WINDOW_START,
        };
        let mut messages = vec![envelope(replay_run_id, WINDOW_START, Payload::Start(start))];
        for at_s in [30, 60, 60, 190, 239] {
            let row = MetricContainer {
                timestamp: WINDOW_START / 1000 + at_s,
                cmdb_id: "Tomcat01".into(),
                kpi_name: "OSLinux-CPU_CPU_CPUCpuUtil".into(),
                value: 37.5,
            };
            let payload = Payload::Row(Row::MetricContainer(row));
            messages.push(envelope(replay_run_id, WINDOW_START + at_s * 1000, payload));
        }
        let counts = SignalCounts {
            metric_container: 5,
            ..SignalCounts::default()
        };
        let end = Payload::End(ReplayEnd { counts });
        messages.push(envelope(replay_run_id, WINDOW_START + 300_000, end));
        messages
    }

    const ROBUST_Z: &str = r#"{"detector":{"agreeing_series":2,"agreement_minutes":3,"algorithm":"robust_z","families":{"cpu":["CPU_CPU_CPUUserTime","_JVM_CPULoad"]},"min_history_minutes":30,"min_points":10,"quiet_minutes":15,"window_minutes":60,"z_min":10.0},"name":"x"}"#;

    /// A robust z run: two CPU series of Tomcat01, a point every one or three minutes for 40
    /// minutes, then both far off at 42:00 and 43:00; the end marker at 45:00. It detects
    /// once, at 42:00, naming the component.
    fn robust_z_run(replay_run_id: &str) -> Vec<ReplayMessage> {
        robust_z_run_of(replay_run_id, ROBUST_Z)
    }

    /// The same run under `experiment_config`.
    fn robust_z_run_of(replay_run_id: &str, experiment_config: &str) -> Vec<ReplayMessage> {
        let start = ReplayStart {
            experiment_name: "x".into(),
            experiment_config: experiment_config.into(),
            window_start_ms: WINDOW_START,
        };
        let mut messages = vec![envelope(replay_run_id, WINDOW_START, Payload::Start(start))];
        let ordinary = (0..20).map(|index| {
            (
                index * 2 + index % 2,
                [40.0, 41.0, 39.5][index as usize % 3],
            )
        });
        let points = ordinary
            .chain([(42, 95.0), (43, 95.0)])
            .flat_map(|(minute, value)| {
                [
                    "OSLinux-CPU_CPU_CPUUserTime",
                    "JVM-Operating System_7779_JVM_JVM_CPULoad",
                ]
                .map(|kpi_name| tomcat_metric(replay_run_id, kpi_name, minute, value))
            });
        messages.extend(points);
        let counts = SignalCounts {
            metric_container: 44,
            ..SignalCounts::default()
        };
        let end = Payload::End(ReplayEnd { counts });
        messages.push(envelope(replay_run_id, WINDOW_START + 45 * 60_000, end));
        messages
    }

    /// A container metric row of Tomcat01, `minute` minutes after the window's start.
    fn tomcat_metric(
        replay_run_id: &str,
        kpi_name: &str,
        minute: i64,
        value: f64,
    ) -> ReplayMessage {
        let at = WINDOW_START + minute * 60_000;
        let row = MetricContainer {
            timestamp: at / 1000,
            cmdb_id: "Tomcat01".into(),
            kpi_name: kpi_name.into(),
            value,
        };
        envelope(replay_run_id, at, Payload::Row(Row::MetricContainer(row)))
    }

    database_test! {
    async fn a_robust_z_detection_is_written_with_its_component(pool: PgPool) {
        register_run(&pool, EXPERIMENT, RUN).await;
        let tracker = Arc::new(Mutex::new(Tracker::default()));
        let status = read(&pool, &tracker, robust_z_run(RUN)).await;
        assert!(status.done, "{status:?}");
        assert_eq!((status.detections, status.error), (1, None));
        let rows = stored(&pool, RUN).await;
        assert_eq!(rows.len(), 1);
        let row = &rows[0];
        let written = (row.stage.as_str(), row.component.as_deref(), row.detected_at.as_str());
        assert_eq!(written, ("robust_z", Some("Tomcat01"), "2021-03-04T02:42:00.000Z"));
        assert_eq!(row.score, None);
        let evidence: serde_json::Value = serde_json::from_str(&row.evidence).unwrap();
        assert_eq!(evidence["family"], "cpu");
    }
    }

    /// Hands `messages` to a reader writing to `pool`, on a thread that is not the
    /// runtime's, as the consumer thread does; returns the status after the last one.
    async fn read(
        pool: &PgPool,
        tracker: &Arc<Mutex<Tracker>>,
        messages: Vec<ReplayMessage>,
    ) -> Status {
        let store = PgStore::new(pool.clone(), Handle::current());
        let mut reader = Reader::new(
            Arc::new(Decoder::new().unwrap()),
            Arc::clone(tracker),
            Box::new(store),
        );
        let tracker = Arc::clone(tracker);
        tokio::task::spawn_blocking(move || {
            messages
                .iter()
                .zip(0_i64..)
                .for_each(|(message, offset)| reader.process(message, (offset, 7)));
            tracker.lock().unwrap().status("v")
        })
        .await
        .unwrap()
    }

    database_test! {
    async fn a_run_done_has_every_detection_committed(pool: PgPool) {
        register_run(&pool, EXPERIMENT, RUN).await;
        let tracker = Arc::new(Mutex::new(Tracker::default()));
        let status = read(&pool, &tracker, fixed_rate_run(RUN)).await;
        assert!(status.done);
        assert_eq!((status.detections, status.error), (2, None));
        // Read on another connection the moment the run is done: nothing is left to commit.
        let rows = stored(&pool, RUN).await;
        let summary: Vec<(i64, &str)> = rows
            .iter()
            .map(|row| (row.sequence, row.detected_at.as_str()))
            .collect();
        assert_eq!(
            summary,
            [
                (0, "2021-03-04T02:01:00.000Z"),
                (1, "2021-03-04T02:03:10.000Z")
            ]
        );
        assert_eq!(
            rows[1].evidence,
            r#"{"tick": "2021-03-04T02:03:00.000Z", "anchor": "epoch", "period_s": 60}"#
        );
        assert!(
            rows.iter()
                .all(|row| row.experiment_id == EXPERIMENT && row.component.is_none())
        );
    }
    }

    database_test! {
    async fn a_run_read_again_from_its_start_ends_with_the_same_rows_once(pool: PgPool) {
        register_run(&pool, EXPERIMENT, RUN).await;
        // A stale row an earlier reading could have left, beyond what this one writes.
        insert_detection(&pool, &detection(RUN, EXPERIMENT, 7))
            .await
            .unwrap();
        let tracker = Arc::new(Mutex::new(Tracker::default()));
        let first = read(&pool, &tracker, fixed_rate_run(RUN)).await;
        let once = stored(&pool, RUN).await;
        // The consumer reset to the start of the run, half-way through or after its end.
        let mut again = fixed_rate_run(RUN);
        again.truncate(4);
        read(&pool, &tracker, again).await;
        let second = read(&pool, &tracker, fixed_rate_run(RUN)).await;
        assert_eq!(
            stored(&pool, RUN).await,
            once,
            "the same rows, byte for byte"
        );
        assert_eq!(
            once.iter().map(|row| row.sequence).collect::<Vec<_>>(),
            [0, 1]
        );
        assert_eq!((first.detections, second.detections), (2, 2));
        assert!(second.done);
    }
    }

    database_test! {
    async fn a_failed_write_puts_the_run_in_error_and_never_done(pool: PgPool) {
        register_run(&pool, EXPERIMENT, RUN).await;
        // DDL with no parameter, in this test's own ephemeral database: the database refuses
        // every detection, as a full disk or a lost connection would.
        sqlx::raw_sql(
            "CREATE FUNCTION refuse() RETURNS trigger LANGUAGE plpgsql AS \
             $$ BEGIN RAISE EXCEPTION 'refused by the test'; END $$; \
             CREATE TRIGGER refuse BEFORE INSERT ON detection FOR EACH ROW EXECUTE FUNCTION refuse();",
        )
        .execute(&pool)
        .await
        .unwrap();
        let tracker = Arc::new(Mutex::new(Tracker::default()));
        let status = read(&pool, &tracker, fixed_rate_run(RUN)).await;
        let error = status.error.unwrap();
        assert!(
            error.starts_with("detection 0 was not written: "),
            "{error}"
        );
        // The server's message stays in the log: the status names the SQLSTATE only.
        assert!(error.ends_with("the database refused the statement, SQLSTATE P0001"), "{error}");
        assert!(!error.contains("refused by the test"), "{error}");
        assert!(!status.done);
        assert_eq!(status.counts_match, Some(true));
        assert_eq!(status.detections, 0);
    }
    }

    database_test! {
    async fn a_run_closed_to_writes_read_again_keeps_the_rows_it_is_scored_on(pool: PgPool) {
        // A detector restarted during or after a run's score reads it again from its start:
        // the topic still holds it. Its rows are being scored, or were; a new reading must not
        // replace them.
        for status in CLOSED_STATUSES {
            let run = run_at(status);
            register_run(&pool, EXPERIMENT, &run).await;
            insert_detection(&pool, &detection(&run, EXPERIMENT, 0))
                .await
                .unwrap();
            set_status(&pool, &run, status).await;
            let before = stored(&pool, &run).await;
            let tracker = Arc::new(Mutex::new(Tracker::default()));
            let status_shown = read(&pool, &tracker, fixed_rate_run(&run)).await;
            assert_eq!(stored(&pool, &run).await, before, "at {status}");
            assert!(status_shown.done, "at {status}");
            let written = (status_shown.detections, status_shown.error);
            assert_eq!(written, (0, None), "at {status}");
        }
    }
    }

    database_test! {
    async fn a_run_unknown_to_the_database_is_an_error_of_the_run(pool: PgPool) {
        // The replayer writes the row before it publishes: the service is on another database.
        let tracker = Arc::new(Mutex::new(Tracker::default()));
        let status = read(&pool, &tracker, fixed_rate_run(RUN)).await;
        let error = status.error.unwrap();
        assert!(error.starts_with(&format!("replay run {RUN} is unknown to the service's database")), "{error}");
        assert!(!status.done);
        assert_eq!(status.detections, 0);
    }
    }

    database_test! {
    async fn a_new_run_keeps_the_rows_of_the_previous_one(pool: PgPool) {
        register_run(&pool, EXPERIMENT, RUN).await;
        register_run(&pool, EXPERIMENT, OTHER_RUN).await;
        let tracker = Arc::new(Mutex::new(Tracker::default()));
        read(&pool, &tracker, fixed_rate_run(RUN)).await;
        read(&pool, &tracker, fixed_rate_run(OTHER_RUN)).await;
        assert_eq!(stored(&pool, RUN).await.len(), 2);
        assert_eq!(stored(&pool, OTHER_RUN).await.len(), 2);
    }
    }

    // The normal state.

    const VERSION: &str = "series-spread-test-v1";
    const USED_MEM: &str = "OSLinux-OSLinux_MEMORY_MEMORY_MEMUsedMemPerc";
    const CACHE_MEM: &str = "OSLinux-OSLinux_MEMORY_MEMORY_CacheMem";
    const USER_TIME: &str = "OSLinux-CPU_CPU_CPUUserTime";
    const JVM_CPU: &str = "JVM-Operating System_7779_JVM_JVM_CPULoad";

    fn memory_suffixes() -> Vec<String> {
        vec![
            "MEMORY_MEMORY_MEMUsedMemPerc".into(),
            "MEMORY_MEMORY_CacheMem".into(),
        ]
    }

    /// A payload as the fit step writes it.
    fn spread(spread: f64) -> String {
        json!({"spread": spread, "points": 2880}).to_string()
    }

    /// What the fit step writes: the version row, then its rows (component, series,
    /// payload kind, payload as JSON text), in the order given.
    async fn write_version(pool: &PgPool, version: &str, rows: &[(&str, &str, &str, String)]) {
        write_version_of_kind(pool, (version, "series_spread"), rows).await;
    }

    /// `write_version`, the version of kind `kind`.
    async fn write_version_of_kind(
        pool: &PgPool,
        (version, kind): (&str, &str),
        rows: &[(&str, &str, &str, String)],
    ) {
        sqlx::query!(
            "INSERT INTO normal_state_version (version_id, kind, days, code_version) \
             VALUES ($1, $2, ARRAY['2021-03-04'::date], 'test')",
            version,
            kind
        )
        .execute(pool)
        .await
        .unwrap();
        for (component, series, payload_kind, payload) in rows {
            sqlx::query!(
                "INSERT INTO normal_state (version_id, component, series, payload_kind, payload) \
                 VALUES ($1, $2, $3, $4, $5::text::jsonb)",
                version,
                component,
                series,
                payload_kind,
                payload
            )
            .execute(pool)
            .await
            .unwrap();
        }
    }

    fn key(component: &str, series: &str) -> (String, String) {
        (component.to_owned(), series.to_owned())
    }

    database_test! {
    async fn spreads_of_an_unknown_version_are_refused_naming_it(pool: PgPool) {
        write_version(&pool, VERSION, &[("Tomcat01", USED_MEM, PAYLOAD_KIND, spread(1.0))]).await;
        let error = series_spreads(&pool, "series-spread-absent", &memory_suffixes()).await;
        let Err(error) = error else { panic!("expected an error, got {error:?}") };
        assert!(matches!(&error, StoreError::UnknownNormalState(_)), "{error:?}");
        assert!(
            error.to_string().starts_with(
                "normal state version series-spread-absent is not in the service's database"
            ),
            "{error}"
        );
        assert_eq!(error.detail(), None);
    }
    }

    database_test! {
    async fn a_version_without_a_row_of_the_series_asked_gives_no_spread(pool: PgPool) {
        write_version(&pool, VERSION, &[("Tomcat01", USER_TIME, PAYLOAD_KIND, spread(1.0))]).await;
        let spreads = series_spreads(&pool, VERSION, &memory_suffixes()).await.unwrap();
        assert!(spreads.is_empty(), "{spreads:?}");
    }
    }

    database_test! {
    async fn a_row_of_another_payload_kind_is_refused_naming_its_series_and_kind(pool: PgPool) {
        let rows = [
            ("Tomcat01", USED_MEM, PAYLOAD_KIND, spread(1.0)),
            ("Tomcat02", CACHE_MEM, "series_spread.v2", spread(1.0)),
        ];
        write_version(&pool, VERSION, &rows).await;
        let error = series_spreads(&pool, VERSION, &memory_suffixes()).await.unwrap_err();
        assert_eq!(
            error.to_string(),
            format!(
                "normal state version {VERSION}, component Tomcat02, series {CACHE_MEM}: \
                 payload_kind series_spread.v2, expected series_spread.v1"
            )
        );
    }
    }

    database_test! {
    async fn a_payload_not_of_its_kind_is_refused_naming_its_series(pool: PgPool) {
        let payloads = [
            (r#"{"spread": 0.4, "points": 3, "median": 2}"#, "unknown field `median`"),
            (r#"{"spread": 0.4}"#, "missing field `points`"),
            (r#"{"spread": -0.4, "points": 3}"#, "spread = -0.4: expected a number, at least 0"),
            (r#"{"spread": 1e400, "points": 3}"#, "number out of range"),
            (r#"{"spread": "0.4", "points": 3}"#, "invalid type: string"),
        ];
        for (index, (payload, reason)) in payloads.into_iter().enumerate() {
            let version = format!("{VERSION}-{index}");
            let rows = [
                ("Tomcat01", USED_MEM, PAYLOAD_KIND, spread(1.0)),
                ("Tomcat02", CACHE_MEM, PAYLOAD_KIND, payload.to_owned()),
            ];
            write_version(&pool, &version, &rows).await;
            let error = series_spreads(&pool, &version, &memory_suffixes()).await.unwrap_err();
            let shown = error.to_string();
            let expected = format!(
                "normal state version {version}, component Tomcat02, series {CACHE_MEM}: the \
                 payload is not a series_spread.v1: "
            );
            assert!(shown.starts_with(&expected), "{payload}: {shown}");
            assert!(shown.contains(reason), "{payload}: {shown}");
        }
    }
    }

    database_test! {
    async fn the_spreads_of_the_series_asked_are_read_by_component_and_series(pool: PgPool) {
        // Another version holds the same key, a series of another family is not asked (its
        // payload would be refused), and a name that ends with a suffix only if `_` is a
        // wildcard is not one of the series asked.
        write_version(&pool, "series-spread-other", &[("Tomcat01", USED_MEM, PAYLOAD_KIND, spread(9.0))]).await;
        let rows = [
            ("Tomcat01", USED_MEM, PAYLOAD_KIND, spread(0.42)),
            ("MG01", USED_MEM, PAYLOAD_KIND, spread(0.0)),
            ("Tomcat01", CACHE_MEM, PAYLOAD_KIND, spread(3.5)),
            ("Tomcat01", USER_TIME, PAYLOAD_KIND, r#"{"unread": true}"#.to_owned()),
            ("Tomcat01", "OSLinux-OSLinux_MEMORYxMEMORYxMEMUsedMemPerc", PAYLOAD_KIND, spread(7.0)),
        ];
        write_version(&pool, VERSION, &rows).await;
        let spreads = series_spreads(&pool, VERSION, &memory_suffixes()).await.unwrap();
        let expected = SeriesSpreads::from([
            (key("MG01", USED_MEM), 0.0),
            (key("Tomcat01", CACHE_MEM), 3.5),
            (key("Tomcat01", USED_MEM), 0.42),
        ]);
        assert_eq!(spreads, expected);
    }
    }

    database_test! {
    async fn the_spreads_do_not_depend_on_the_order_the_rows_come_in(pool: PgPool) {
        // Upper and lower case: byte order and a locale's order disagree on them.
        let rows = [
            ("apache01", USED_MEM, PAYLOAD_KIND, spread(1.0)),
            ("Tomcat01", USED_MEM, PAYLOAD_KIND, spread(2.0)),
            ("IG01", CACHE_MEM, PAYLOAD_KIND, spread(3.0)),
            ("Tomcat01", CACHE_MEM, PAYLOAD_KIND, spread(4.0)),
        ];
        let mut reversed = rows.clone();
        reversed.reverse();
        write_version(&pool, VERSION, &rows).await;
        write_version(&pool, "series-spread-test-reversed", &reversed).await;
        let read = series_spreads(&pool, VERSION, &memory_suffixes()).await.unwrap();
        let read_reversed = series_spreads(&pool, "series-spread-test-reversed", &memory_suffixes())
            .await
            .unwrap();
        assert_eq!(read, read_reversed);
        let components: Vec<&str> = read.keys().map(|(component, _)| component.as_str()).collect();
        assert_eq!(components, ["IG01", "Tomcat01", "Tomcat01", "apache01"]);
        assert_eq!(read[&key("Tomcat01", CACHE_MEM)], 4.0);
    }
    }

    /// `ROBUST_Z` with a floor of one spread on its CPU family, from `VERSION`.
    const FLOORED: &str = r#"{"detector":{"agreeing_series":2,"agreement_minutes":3,"algorithm":"robust_z","families":{"cpu":["CPU_CPU_CPUUserTime","_JVM_CPULoad"]},"min_deviation":{"families":["cpu"],"normal_state":"series-spread-test-v1","spreads":1.0},"min_history_minutes":30,"min_points":10,"quiet_minutes":15,"window_minutes":60,"z_min":10.0},"name":"x"}"#;

    database_test! {
    async fn a_floored_run_writes_its_detection_with_the_spreads_of_its_version(pool: PgPool) {
        register_run(&pool, EXPERIMENT, RUN).await;
        let rows = [
            ("Tomcat01", USER_TIME, PAYLOAD_KIND, spread(10.0)),
            ("Tomcat01", JVM_CPU, PAYLOAD_KIND, spread(12.5)),
        ];
        write_version(&pool, VERSION, &rows).await;
        let tracker = Arc::new(Mutex::new(Tracker::default()));
        let status = read(&pool, &tracker, robust_z_run_of(RUN, FLOORED)).await;
        assert_eq!((status.done, status.detections, status.error), (true, 1, None));
        let rows = stored(&pool, RUN).await;
        assert_eq!(rows[0].detected_at, "2021-03-04T02:42:00.000Z");
        let evidence: serde_json::Value = serde_json::from_str(&rows[0].evidence).unwrap();
        assert_eq!(evidence["normal_state"], VERSION);
        let floors: Vec<(&serde_json::Value, &serde_json::Value)> = evidence["series"]
            .as_array()
            .unwrap()
            .iter()
            .map(|series| (&series["kpi_name"], &series["min_deviation"]))
            .collect();
        let (jvm, user) = (json!(JVM_CPU), json!(USER_TIME));
        assert_eq!(floors, [(&jvm, &json!(12.5)), (&user, &json!(10.0))]);
    }
    }

    database_test! {
    async fn a_floored_run_read_twice_ends_with_the_same_rows_byte_for_byte(pool: PgPool) {
        register_run(&pool, EXPERIMENT, RUN).await;
        let rows = [
            ("Tomcat01", USER_TIME, PAYLOAD_KIND, spread(10.0)),
            ("Tomcat01", JVM_CPU, PAYLOAD_KIND, spread(12.5)),
        ];
        write_version(&pool, VERSION, &rows).await;
        let tracker = Arc::new(Mutex::new(Tracker::default()));
        read(&pool, &tracker, robust_z_run_of(RUN, FLOORED)).await;
        let once = stored(&pool, RUN).await;
        let again = read(&pool, &tracker, robust_z_run_of(RUN, FLOORED)).await;
        assert_eq!((again.done, again.detections), (true, 1));
        assert_eq!(stored(&pool, RUN).await, once);
        assert_eq!(once.len(), 1);
    }
    }

    database_test! {
    async fn a_floored_run_of_a_version_not_written_is_in_error_and_writes_nothing(pool: PgPool) {
        register_run(&pool, EXPERIMENT, RUN).await;
        let tracker = Arc::new(Mutex::new(Tracker::default()));
        let status = read(&pool, &tracker, robust_z_run_of(RUN, FLOORED)).await;
        let error = status.error.unwrap_or_default();
        assert!(
            error.starts_with(&format!(
                "the normal state could not be loaded: normal state version {VERSION} is not in"
            )),
            "{error}"
        );
        assert!(!status.done);
        assert_eq!(status.detections, 0);
        assert!(stored(&pool, RUN).await.is_empty());
    }
    }

    database_test! {
    async fn answers_while_the_pool_is_open_only(pool: PgPool) {
        assert!(answers(&pool).await);
        pool.close().await;
        assert!(!answers(&pool).await);
    }
    }

    database_test! {
    async fn insert_into_a_run_closed_to_writes_is_refused_and_writes_nothing(pool: PgPool) {
        for status in CLOSED_STATUSES {
            let run = run_at(status);
            register_run(&pool, EXPERIMENT, &run).await;
            set_status(&pool, &run, status).await;
            let error = insert_detection(&pool, &detection(&run, EXPERIMENT, 0)).await;
            assert!(
                matches!(&error, Err(StoreError::RunNotOpen(refused)) if *refused == run),
                "at {status}: {error:?}"
            );
            assert!(stored(&pool, &run).await.is_empty(), "at {status}");
        }
    }
    }

    database_test! {
    async fn a_run_closed_while_it_is_read_is_in_error_and_writes_no_more(pool: PgPool) {
        // The service was behind when the replayer moved on: it began the score (`scoring`),
        // gave up (its wait timed out, or it was stopped) or ended the run. What the service
        // detects after that is in no row, so the run cannot be scored.
        for status in CLOSED_STATUSES {
            let run = run_at(status);
            register_run(&pool, EXPERIMENT, &run).await;
            let tracker = Arc::new(Mutex::new(Tracker::default()));
            let mut messages = fixed_rate_run(&run);
            let rest = messages.split_off(3);
            read(&pool, &tracker, messages).await;
            set_status(&pool, &run, status).await;
            let shown = read(&pool, &tracker, rest).await;
            let error = shown.error.unwrap_or_default();
            let expected = format!("detection 1 was not written: replay run {run} is no longer open");
            assert!(error.starts_with(&expected), "at {status}: {error}");
            assert!(!shown.done, "at {status}");
            assert_eq!(shown.detections, 1, "at {status}");
            let rows = stored(&pool, &run).await;
            let sequences: Vec<_> = rows.iter().map(|row| row.sequence).collect();
            assert_eq!(sequences, [0], "at {status}");
        }
    }
    }

    /// The replayer's update of `replay_run` to `status`, left uncommitted: its row lock is
    /// held.
    async fn closing(
        pool: &PgPool,
        replay_run_id: &str,
        status: &str,
    ) -> sqlx::Transaction<'static, sqlx::Postgres> {
        let mut replayer = pool.begin().await.unwrap();
        set_status(&mut *replayer, replay_run_id, status).await;
        replayer
    }

    /// Waits until a statement of this test's database waits for a lock, or `write` ends
    /// first: then it did not wait for the replayer's UPDATE, and the test fails. A deadline,
    /// not a fixed sleep, bounds the wait.
    async fn wait_until_blocked<T>(pool: &PgPool, write: &tokio::task::JoinHandle<T>) {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(60);
        while lock_waiters(pool).await == 0 {
            assert!(
                !write.is_finished(),
                "the write did not wait for the replayer's UPDATE"
            );
            assert!(
                tokio::time::Instant::now() < deadline,
                "no write waits for a lock"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    /// Sessions of this test's database waiting for a lock.
    async fn lock_waiters(pool: &PgPool) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "waiting!" FROM pg_stat_activity
               WHERE datname = current_database() AND wait_event_type = 'Lock'"#
        )
        .fetch_one(pool)
        .await
        .unwrap()
    }

    database_test! {
    async fn an_insert_racing_the_replayer_s_close_waits_for_it_then_writes_nothing(pool: PgPool) {
        // `scoring` is the race the status exists for (the replayer is about to read the rows);
        // `failed` is the replayer giving up while the service writes.
        for status in ["scoring", "failed"] {
            let run = run_at(status);
            register_run(&pool, EXPERIMENT, &run).await;
            let replayer = closing(&pool, &run, status).await;
            let (writer, inserted) = (pool.clone(), detection(&run, EXPERIMENT, 0));
            let insert = tokio::spawn(async move { insert_detection(&writer, &inserted).await });
            wait_until_blocked(&pool, &insert).await;
            replayer.commit().await.unwrap();
            let error = insert.await.unwrap();
            assert!(matches!(&error, Err(StoreError::RunNotOpen(_))), "at {status}: {error:?}");
            assert!(stored(&pool, &run).await.is_empty(), "at {status}");
        }
    }
    }

    database_test! {
    async fn an_open_run_racing_the_replayer_s_close_waits_for_it_then_deletes_nothing(pool: PgPool) {
        for status in ["scoring", "failed"] {
            let run = run_at(status);
            register_run(&pool, EXPERIMENT, &run).await;
            insert_detection(&pool, &detection(&run, EXPERIMENT, 0)).await.unwrap();
            let replayer = closing(&pool, &run, status).await;
            let (writer, opening) = (pool.clone(), run.clone());
            let opened = tokio::spawn(async move { open_run(&writer, &opening).await });
            wait_until_blocked(&pool, &opened).await;
            replayer.commit().await.unwrap();
            assert_eq!(opened.await.unwrap().unwrap(), RunState::Closed, "at {status}");
            assert_eq!(stored(&pool, &run).await.len(), 1, "at {status}");
        }
    }
    }

    #[tokio::test(start_paused = true)]
    async fn a_write_without_an_answer_times_out_after_the_write_timeout() {
        let started = tokio::time::Instant::now();
        let answer = within_write_timeout(std::future::pending::<Result<(), StoreError>>()).await;
        assert!(matches!(answer, Err(StoreError::Timeout)), "{answer:?}");
        assert_eq!(started.elapsed(), WRITE_TIMEOUT);
    }

    #[tokio::test(start_paused = true)]
    async fn a_write_that_answers_in_time_gives_its_answer() {
        let answer = within_write_timeout(std::future::ready(Ok::<u8, StoreError>(7))).await;
        assert_eq!(answer.unwrap(), 7);
    }

    #[test]
    fn errors_without_a_server_refusal_are_shown_in_fixed_words() {
        let io = sqlx::Error::Io(std::io::Error::other("db.example.com:5432 refused"));
        let shown = [
            io,
            sqlx::Error::PoolTimedOut,
            sqlx::Error::PoolClosed,
            sqlx::Error::RowNotFound,
        ]
        .map(|error| StoreError::Database(error).to_string());
        assert_eq!(
            shown,
            [
                "the connection to the database failed",
                "no database connection was free in time",
                "the database pool is closed",
                "a database error (its message is in the service's log)",
            ]
        );
        assert_eq!(StoreError::Timeout.detail(), None);
    }

    #[test]
    fn migrations_are_the_stack_s() {
        // The ephemeral databases get the schema of infra-local/migrations, the one directory
        // `just migrate` applies: no copy of it lives in this crate.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(MIGRATIONS);
        assert!(path.join("000003_detection.up.sql").is_file());
    }

    // The levels of a rule table.

    const LEVELS: &str = "rule-levels-test-v1";
    const CPU_UTIL: &str = "OSLinux-CPU_CPU_CPUCpuUtil";
    const NOCACHE: &str = "OSLinux-OSLinux_MEMORY_MEMORY_NoCacheMemPerc";

    /// A payload as the fit step of the rule levels writes it.
    fn level(rule: &str, level: f64) -> String {
        json!({"rule": rule, "level": level, "quantile": 0.999, "points": 2880}).to_string()
    }

    fn levels_request(rules: &[RuleName]) -> RuleLevelsRequest {
        RuleLevelsRequest {
            version: LEVELS.into(),
            rules: rules.to_vec(),
        }
    }

    async fn write_levels(pool: &PgPool, version: &str, rows: &[(&str, &str, &str, String)]) {
        write_version_of_kind(pool, (version, rule_levels::KIND), rows).await;
    }

    fn cpu_and_memory() -> [(&'static str, &'static str, &'static str, String); 3] {
        [
            (
                "Tomcat01",
                CPU_UTIL,
                rule_levels::PAYLOAD_KIND,
                level("cpu_high", 80.0),
            ),
            (
                "Mysql01",
                CPU_UTIL,
                rule_levels::PAYLOAD_KIND,
                level("cpu_high", 60.0),
            ),
            (
                "Redis01",
                NOCACHE,
                rule_levels::PAYLOAD_KIND,
                level("memory_rise", 2.5),
            ),
        ]
    }

    database_test! {
    async fn the_levels_of_the_rules_enabled_are_read_by_component_and_series(pool: PgPool) {
        write_levels(&pool, LEVELS, &cpu_and_memory()).await;
        let levels = rule_levels(&pool, &levels_request(&[RuleName::CpuHigh])).await.unwrap();
        let read: Vec<(&(String, String), RuleName, f64)> =
            levels.iter().map(|(key, level)| (key, level.rule, level.level)).collect();
        let (mysql, tomcat) = (key("Mysql01", CPU_UTIL), key("Tomcat01", CPU_UTIL));
        assert_eq!(read, [(&mysql, RuleName::CpuHigh, 60.0), (&tomcat, RuleName::CpuHigh, 80.0)]);
        let both = [RuleName::MemoryRise, RuleName::CpuHigh];
        let levels = rule_levels(&pool, &levels_request(&both)).await.unwrap();
        assert_eq!(levels[&key("Redis01", NOCACHE)].quantile, 0.999);
        assert_eq!(levels.len(), 3);
    }
    }

    database_test! {
    async fn rule_levels_of_an_unknown_version_are_refused_naming_it_and_the_fit_step(
        pool: PgPool,
    ) {
        write_levels(&pool, LEVELS, &cpu_and_memory()).await;
        let mut request = levels_request(&[RuleName::CpuHigh]);
        request.version = "rule-levels-absent".into();
        let error = rule_levels(&pool, &request).await.unwrap_err();
        assert_eq!(
            error.to_string(),
            "normal state version rule-levels-absent is not in the service's database: expected \
             a version written by the fit step (pipelines/src/steps/fit_rule_levels.py)"
        );
    }
    }

    database_test! {
    async fn rule_levels_of_a_version_of_another_kind_are_refused_naming_both_kinds(
        pool: PgPool,
    ) {
        write_version(&pool, LEVELS, &[("Tomcat01", USED_MEM, PAYLOAD_KIND, spread(1.0))]).await;
        let error = rule_levels(&pool, &levels_request(&[RuleName::CpuHigh])).await.unwrap_err();
        assert_eq!(
            error.to_string(),
            format!("normal state version {LEVELS} is of kind series_spread: expected rule_level")
        );
    }
    }

    database_test! {
    async fn a_row_that_is_not_a_level_of_its_series_rule_is_refused_naming_it(pool: PgPool) {
        let kind = rule_levels::PAYLOAD_KIND;
        let cases = [
            (("Tomcat02", CPU_UTIL, "series_spread.v1", spread(1.0)),
             "payload_kind series_spread.v1, expected rule_level.v1"),
            (("Tomcat02", CPU_UTIL, kind, r#"{"rule": "cpu_high", "level": 1}"#.to_owned()),
             "the payload is not a rule_level.v1: missing field `quantile`"),
            (("Tomcat02", CPU_UTIL, kind, level("memory_rise", 1.0)),
             "rule = memory_rise: expected cpu_high, the rule the table assigns to this series"),
            (("Tomcat02", NOCACHE, kind, level("cpu_high", 1.0)),
             "rule = cpu_high: expected memory_rise, the rule the table assigns to this series"),
        ];
        for (index, (row, reason)) in cases.into_iter().enumerate() {
            let version = format!("{LEVELS}-{index}");
            let mut rows = cpu_and_memory().to_vec();
            rows.push(row.clone());
            write_levels(&pool, &version, &rows).await;
            let mut request = levels_request(&[RuleName::CpuHigh]);
            request.version = version.clone();
            let error = rule_levels(&pool, &request).await.unwrap_err();
            let expected = format!(
                "normal state version {version}, component Tomcat02, series {}: {reason}",
                row.1
            );
            assert!(error.to_string().starts_with(&expected), "{error}");
        }
    }
    }

    database_test! {
    async fn a_rule_enabled_without_any_row_is_refused_naming_it(pool: PgPool) {
        write_levels(&pool, LEVELS, &cpu_and_memory()).await;
        let request = levels_request(&[RuleName::CpuHigh, RuleName::NonheapRise]);
        let error = rule_levels(&pool, &request).await.unwrap_err();
        assert_eq!(
            error.to_string(),
            format!(
                "normal state version {LEVELS} holds no level of rule nonheap_rise, which the \
                 experiment enables: expected at least one row of each fitted rule of \
                 rule_levels.rules"
            )
        );
    }
    }

    database_test! {
    async fn the_rows_of_a_rule_not_fitted_are_checked_then_left_out(pool: PgPool) {
        let tier_share = |level: String| ("Tomcat04", rule_levels::TIER_SHARE,
                                          rule_levels::PAYLOAD_KIND, level);
        let mut rows = cpu_and_memory().to_vec();
        rows.push(tier_share(level("tier_share_low", 0.1)));
        write_levels(&pool, LEVELS, &rows).await;
        let request = levels_request(&[RuleName::TierShareLow, RuleName::CpuHigh]);
        let levels = rule_levels(&pool, &request).await.unwrap();
        let rules: Vec<RuleName> = levels.values().map(|level| level.rule).collect();
        assert_eq!(rules, [RuleName::CpuHigh, RuleName::CpuHigh]);
        let version = format!("{LEVELS}-bad");
        let mut rows = cpu_and_memory().to_vec();
        rows.push(tier_share(level("cpu_high", 0.1)));
        write_levels(&pool, &version, &rows).await;
        let mut request = request;
        request.version = version;
        let error = rule_levels(&pool, &request).await.unwrap_err();
        assert!(error.to_string().contains("rule = cpu_high: expected tier_share_low"), "{error}");
    }
    }

    /// A robust z experiment with no z family and the rule `cpu_high`, from `LEVELS`.
    const RULED: &str = r#"{"detector":{"agreeing_series":2,"agreement_minutes":3,"algorithm":"robust_z","episode_key":"component_family","families":{},"min_history_minutes":30,"min_points":10,"quiet_minutes":15,"rule_levels":{"hold_readings":3,"min_calls":10,"min_tier_spans":20,"normal_state":"rule-levels-test-v1","pairing_minutes":10,"rise_within_minutes":5,"rules":["cpu_high"],"tiers":{"MG":["MG01","MG02"]}},"window_minutes":60,"z_min":10.0},"name":"x"}"#;

    /// A run of `RULED`: Tomcat01's CPU at 40 for 20 minutes, then at 95 three minutes.
    fn ruled_run(replay_run_id: &str) -> Vec<ReplayMessage> {
        let start = ReplayStart {
            experiment_name: "x".into(),
            experiment_config: RULED.into(),
            window_start_ms: WINDOW_START,
        };
        let mut messages = vec![envelope(replay_run_id, WINDOW_START, Payload::Start(start))];
        let values =
            (0..20)
                .map(|minute| (minute, 40.0))
                .chain([(20, 95.0), (21, 95.0), (22, 95.0)]);
        messages.extend(
            values.map(|(minute, value)| tomcat_metric(replay_run_id, CPU_UTIL, minute, value)),
        );
        let counts = SignalCounts {
            metric_container: 23,
            ..SignalCounts::default()
        };
        let end = Payload::End(ReplayEnd { counts });
        messages.push(envelope(replay_run_id, WINDOW_START + 25 * 60_000, end));
        messages
    }

    database_test! {
    async fn a_rule_level_run_writes_its_detection_with_the_level_of_its_version(pool: PgPool) {
        register_run(&pool, EXPERIMENT, RUN).await;
        write_levels(&pool, LEVELS, &cpu_and_memory()).await;
        let tracker = Arc::new(Mutex::new(Tracker::default()));
        let status = read(&pool, &tracker, ruled_run(RUN)).await;
        assert_eq!((status.done, status.detections, status.error), (true, 1, None));
        let once = stored(&pool, RUN).await;
        assert_eq!(once[0].detected_at, "2021-03-04T02:22:00.000Z");
        let evidence: serde_json::Value = serde_json::from_str(&once[0].evidence).unwrap();
        let named = (&evidence["normal_state"], &evidence["rule"], &evidence["level"]);
        assert_eq!(named, (&json!(LEVELS), &json!("cpu_high"), &json!(80.0)));
        let again = read(&pool, &tracker, ruled_run(RUN)).await;
        assert_eq!((again.done, again.detections), (true, 1));
        assert_eq!(stored(&pool, RUN).await, once, "the same rows byte for byte");
    }
    }
}
