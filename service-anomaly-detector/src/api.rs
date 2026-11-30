//! The HTTP API: `/status` for the replayer's wait step, `/health` and `/ready` for probes.
//!
//! Explicitly public and unauthenticated: the server binds 127.0.0.1 only (`main.rs`), every
//! route is a read-only GET, and the status holds ids, counts and times, no telemetry and
//! no secret. A route that changes state, or a bind beyond loopback, needs authentication
//! first (`.claude/rules/core/security.md`).

use std::pin::Pin;
use std::sync::{Arc, Mutex, PoisonError};

use axum::extract::{DefaultBodyLimit, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use serde_json::json;
use std::future::Future;
use std::time::Duration;
use tokio::sync::watch;

use crate::consumer::Liveness;

use crate::tracker::Tracker;

/// No route reads a body.
const BODY_LIMIT_BYTES: usize = 1024;

/// Does the broker answer? Blocking: called on the blocking pool.
pub type BrokerProbe = Arc<dyn Fn() -> bool + Send + Sync>;
/// Does the database answer? Bounded in time by the probe itself (`store::answers`).
pub type DatabaseProbe = Arc<dyn Fn() -> Pin<Box<dyn Future<Output = bool> + Send>> + Send + Sync>;

#[derive(Clone)]
pub struct AppState {
    pub tracker: Arc<Mutex<Tracker>>,
    pub build_version: &'static str,
    pub broker_probe: BrokerProbe,
    pub database_probe: DatabaseProbe,
    /// The consumer thread: once it has ended, nothing more is read.
    pub consumer: Liveness,
}

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/status", get(status))
        .route("/health", get(health))
        .route("/ready", get(ready))
        .layer(DefaultBodyLimit::max(BODY_LIMIT_BYTES))
        .with_state(state)
}

async fn status(State(state): State<AppState>) -> Response {
    let status = state
        .tracker
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .status(state.build_version);
    Json(status).into_response()
}

/// The process is alive and serving.
async fn health() -> Response {
    Json(json!({"status": "ok"})).into_response()
}

/// The consumer task is running, the broker answers a metadata request and the database a
/// ping. A replay asks this before its reset: a service whose consumer has ended would never
/// report it done, and one without its database could not write its detections.
async fn ready(State(state): State<AppState>) -> Response {
    if !state.consumer.is_running() {
        return unavailable("stopped", "not checked", "not checked");
    }
    let probe = state.broker_probe.clone();
    let (broker, database) = tokio::join!(
        tokio::task::spawn_blocking(move || probe()),
        (state.database_probe)()
    );
    let broker = match broker {
        Ok(true) => "ok",
        Ok(false) => "unreachable",
        Err(error) => {
            tracing::error!(%error, "the broker probe did not complete");
            "unknown"
        }
    };
    let database = if database { "ok" } else { "unreachable" };
    if (broker, database) == ("ok", "ok") {
        let body =
            json!({"status": "ready", "consumer": "running", "broker": "ok", "database": "ok"});
        return Json(body).into_response();
    }
    unavailable("running", broker, database)
}

/// `serving` until it ends, or `grace` after `stopped` turns true, whichever comes first;
/// None when the grace ran out. A graceful shutdown waits for every open connection, and a
/// client that opened one and never sent its request would hold the process forever.
pub async fn bounded<F: Future>(
    serving: F,
    mut stopped: watch::Receiver<bool>,
    grace: Duration,
) -> Option<F::Output> {
    let grace_over = async move {
        // A dropped sender also means stopped.
        let _ = stopped.wait_for(|stopped| *stopped).await;
        tokio::time::sleep(grace).await;
    };
    tokio::select! {
        served = serving => Some(served),
        () = grace_over => None,
    }
}

fn unavailable(consumer: &str, broker: &str, database: &str) -> Response {
    let body = Json(json!({
        "status": "not ready", "consumer": consumer, "broker": broker, "database": database
    }));
    (StatusCode::SERVICE_UNAVAILABLE, body).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::{Payload, ReplayMessage, ReplayStart};
    use axum::body::Body;
    use axum::http::{Method, Request};
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    fn state_with(broker_answers: bool, consumer: Liveness) -> AppState {
        AppState {
            tracker: Arc::new(Mutex::new(Tracker::default())),
            build_version: "0.1.0+test",
            broker_probe: Arc::new(move || broker_answers),
            database_probe: database_answering(true),
            consumer,
        }
    }

    fn database_answering(answers: bool) -> DatabaseProbe {
        Arc::new(move || Box::pin(std::future::ready(answers)))
    }

    /// A consumer thread that runs until the test ends.
    fn running() -> Liveness {
        let liveness = Liveness::default();
        std::mem::forget(liveness.start());
        liveness
    }

    fn state(broker_answers: bool) -> AppState {
        state_with(broker_answers, running())
    }

    async fn call(state: AppState, method: Method, path: &str) -> (StatusCode, serde_json::Value) {
        let request = Request::builder()
            .method(method)
            .uri(path)
            .body(Body::empty())
            .unwrap();
        let response = router(state).oneshot(request).await.unwrap();
        let code = response.status();
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let body = serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null);
        (code, body)
    }

    #[tokio::test]
    async fn status_before_any_run_has_null_ids() {
        let (code, body) = call(state(true), Method::GET, "/status").await;
        assert_eq!(code, StatusCode::OK);
        assert_eq!(body["build_version"], "0.1.0+test");
        assert_eq!(body["replay_run_id"], serde_json::Value::Null);
        assert_eq!(body["done"], false);
        assert_eq!(body["counts"]["trace_span"], 0);
    }

    #[tokio::test]
    async fn status_reports_the_current_run() {
        let state = state(true);
        let start = ReplayMessage {
            experiment_id: "8704edb991a5ef24".into(),
            replay_run_id: "4f9c2a7e1b3d4c5e8f6a7b8c9d0e1f2a".into(),
            event_time_ms: 1_614_823_200_000,
            available_time_ms: 1_614_823_200_000,
            payload: Payload::Start(ReplayStart {
                experiment_name: "skeleton".into(),
                experiment_config: "{}".into(),
                window_start_ms: 1_614_823_200_000,
            }),
        };
        state.tracker.lock().unwrap().apply(1_661_054, &start);
        let (code, body) = call(state, Method::GET, "/status").await;
        assert_eq!(code, StatusCode::OK);
        assert_eq!(body["experiment_id"], "8704edb991a5ef24");
        assert_eq!(body["replay_run_id"], "4f9c2a7e1b3d4c5e8f6a7b8c9d0e1f2a");
        assert_eq!(body["latest_available_time_ms"], 1_614_823_200_000_i64);
        assert_eq!(body["done"], false);
        assert_eq!(body["start_offset"], 1_661_054);
        assert_eq!(body["schema_sha256"].as_str().map(str::len), Some(64));
    }

    #[tokio::test]
    async fn health_answers_ok() {
        let (code, body) = call(state(false), Method::GET, "/health").await;
        assert_eq!(code, StatusCode::OK);
        assert_eq!(body, json!({"status": "ok"}));
    }

    #[tokio::test]
    async fn ready_follows_the_broker() {
        let (code, body) = call(state(true), Method::GET, "/ready").await;
        assert_eq!(code, StatusCode::OK);
        assert_eq!(body["broker"], "ok");
        let (code, body) = call(state(false), Method::GET, "/ready").await;
        assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["broker"], "unreachable");
    }

    #[tokio::test]
    async fn ready_is_false_once_the_consumer_thread_has_ended() {
        let liveness = Liveness::default();
        drop(liveness.start());
        let (code, body) = call(state_with(true, liveness), Method::GET, "/ready").await;
        assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["consumer"], "stopped");
    }

    #[tokio::test]
    async fn ready_follows_the_database() {
        let (code, body) = call(state(true), Method::GET, "/ready").await;
        assert_eq!(code, StatusCode::OK);
        assert_eq!(
            body,
            json!({"status": "ready", "consumer": "running", "broker": "ok", "database": "ok"})
        );
        let mut without_database = state(true);
        without_database.database_probe = database_answering(false);
        let (code, body) = call(without_database, Method::GET, "/ready").await;
        assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            body,
            json!({
                "status": "not ready", "consumer": "running", "broker": "ok",
                "database": "unreachable"
            })
        );
    }

    #[tokio::test]
    async fn ready_reports_the_broker_and_the_database_both_down() {
        let mut state = state(false);
        state.database_probe = database_answering(false);
        let (code, body) = call(state, Method::GET, "/ready").await;
        assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            (&body["broker"], &body["database"]),
            (&json!("unreachable"), &json!("unreachable"))
        );
    }

    #[tokio::test]
    async fn ready_checks_nothing_once_the_consumer_has_ended() {
        let liveness = Liveness::default();
        drop(liveness.start());
        let (_, body) = call(state_with(true, liveness), Method::GET, "/ready").await;
        assert_eq!(body["database"], "not checked");
        assert_eq!(body["broker"], "not checked");
    }

    const RUN: &str = "4f9c2a7e1b3d4c5e8f6a7b8c9d0e1f2a";

    /// The tracker of `state` after the start of a fixed-rate run and one committed detection.
    fn fixed_rate_run_with_one_detection(state: &AppState) {
        let start = ReplayMessage {
            experiment_id: "8704edb991a5ef24".into(),
            replay_run_id: RUN.into(),
            event_time_ms: 1_614_823_200_000,
            available_time_ms: 1_614_823_200_000,
            payload: Payload::Start(ReplayStart {
                experiment_name: "fixed-rate".into(),
                experiment_config:
                    r#"{"detector":{"algorithm":"fixed_rate","anchor":"epoch","period_s":60}}"#
                        .into(),
                window_start_ms: 1_614_823_200_000,
            }),
        };
        let mut tracker = state.tracker.lock().unwrap();
        tracker.apply(0, &start);
        tracker.record_committed(RUN);
    }

    #[tokio::test]
    async fn status_reports_the_detections_and_the_error_of_the_run() {
        let state = state(true);
        fixed_rate_run_with_one_detection(&state);
        let (code, body) = call(state.clone(), Method::GET, "/status").await;
        assert_eq!(code, StatusCode::OK);
        assert_eq!(
            (&body["detections"], &body["error"]),
            (&json!(1), &json!(null))
        );
        let failure = "detection 1 was not written: refused";
        let recorded = state
            .tracker
            .lock()
            .map(|mut tracker| tracker.record_failure(RUN, failure.into()));
        recorded.unwrap();
        let (_, body) = call(state, Method::GET, "/status").await;
        assert_eq!(body["error"], failure);
        assert_eq!(body["done"], false);
    }

    #[tokio::test]
    async fn ready_names_a_running_consumer() {
        let (code, body) = call(state(true), Method::GET, "/ready").await;
        assert_eq!(code, StatusCode::OK);
        assert_eq!(body["consumer"], "running");
    }

    async fn served_after(delay: Duration) -> &'static str {
        tokio::time::sleep(delay).await;
        "served"
    }

    #[tokio::test(start_paused = true)]
    async fn bounded_gives_up_a_grace_after_the_stop() {
        let (stop, stopped) = watch::channel(false);
        stop.send(true).unwrap();
        let started = tokio::time::Instant::now();
        let ended = bounded(
            std::future::pending::<()>(),
            stopped,
            Duration::from_secs(5),
        )
        .await;
        assert_eq!(ended, None);
        assert_eq!(started.elapsed(), Duration::from_secs(5));
    }

    #[tokio::test(start_paused = true)]
    async fn bounded_returns_what_serving_returns() {
        let (_stop, stopped) = watch::channel(false);
        let ended = bounded(std::future::ready(7), stopped, Duration::from_secs(5)).await;
        assert_eq!(ended, Some(7));
    }

    #[tokio::test(start_paused = true)]
    async fn bounded_waits_for_serving_while_not_stopped() {
        let (_stop, stopped) = watch::channel(false);
        let ended = bounded(
            served_after(Duration::from_secs(60)),
            stopped,
            Duration::from_secs(5),
        )
        .await;
        assert_eq!(ended, Some("served"));
    }

    #[tokio::test]
    async fn status_is_read_only() {
        let (code, _) = call(state(true), Method::POST, "/status").await;
        assert_eq!(code, StatusCode::METHOD_NOT_ALLOWED);
    }

    #[tokio::test]
    async fn unknown_route_is_not_found() {
        let (code, _) = call(state(true), Method::GET, "/admin").await;
        assert_eq!(code, StatusCode::NOT_FOUND);
    }
}
