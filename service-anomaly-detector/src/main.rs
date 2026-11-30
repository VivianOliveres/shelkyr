//! Start-up: configuration, isolation checks, the consumer and the HTTP API; graceful stop on
//! SIGTERM or Ctrl-C.

use std::net::{Ipv4Addr, SocketAddr};
use std::process::ExitCode;
use std::sync::{Arc, Mutex};

use std::future::IntoFuture;
use std::time::Duration;

use anyhow::{Context, anyhow};
use rdkafka::consumer::BaseConsumer;
use sqlx::PgPool;
use tokio::net::TcpListener;
use tokio::signal::unix::{SignalKind, signal};
use tokio::sync::watch;
use tracing::{error, info, warn};
use tracing_subscriber::EnvFilter;

use service_anomaly_detector::BUILD_VERSION;
use service_anomaly_detector::api::{self, AppState, DatabaseProbe, router};
use service_anomaly_detector::config::{Config, DATABASE_URL_VAR, DatabaseConfig, LOG_FILTER_VAR};
use service_anomaly_detector::consumer::{self, Reader, TOPIC};
use service_anomaly_detector::message::Decoder;
use service_anomaly_detector::store::{self, PgStore};
use service_anomaly_detector::tracker::Tracker;

/// How long open connections may delay the exit once stopped: a request here takes
/// milliseconds, a client that never sends one would hold the process forever.
const SHUTDOWN_GRACE: Duration = Duration::from_secs(3);

#[tokio::main]
async fn main() -> ExitCode {
    let configs = Config::from_env()
        .map_err(|error| error.to_string())
        .and_then(|config| {
            Ok((
                config,
                DatabaseConfig::from_env().map_err(|e| e.to_string())?,
            ))
        });
    let (config, database) = match configs {
        Ok(configs) => configs,
        Err(error) => {
            eprintln!("service-anomaly-detector: {error}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(error) = init_logging(&config.log_filter) {
        eprintln!("service-anomaly-detector: {error:#}");
        return ExitCode::FAILURE;
    }
    match run(config, database).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            error!(error = format!("{error:#}"), "the service stops");
            ExitCode::FAILURE
        }
    }
}

fn init_logging(filter: &str) -> anyhow::Result<()> {
    let filter = EnvFilter::try_new(filter).with_context(|| {
        format!("{LOG_FILTER_VAR} is '{filter}': expected a tracing filter such as info or debug")
    })?;
    tracing_subscriber::fmt()
        .json()
        .flatten_event(true)
        .with_current_span(false)
        .with_span_list(false)
        .with_env_filter(filter)
        .try_init()
        .map_err(|error| anyhow!(error))
}

async fn run(config: Config, database: DatabaseConfig) -> anyhow::Result<()> {
    // Loopback only: the API is public and unauthenticated (`api.rs`).
    let listen = SocketAddr::from((Ipv4Addr::LOCALHOST, config.listen_port));
    info!(pid = std::process::id(), build_version = BUILD_VERSION, topic = TOPIC, bootstrap_servers = %config.bootstrap_servers, database = DATABASE_URL_VAR, %listen, "starting");
    let decoder = Arc::new(Decoder::new()?);
    let metadata = connect(&config).await?;
    let pool = connect_database(&database).await?;
    let listener = TcpListener::bind(listen)
        .await
        .with_context(|| format!("binding {listen}"))?;
    let stopped = stop_on_signal()?;
    let tracker = Arc::new(Mutex::new(Tracker::default()));
    // The consumer thread is not a runtime thread: it may block on the runtime's handle.
    let writer = PgStore::new(pool.clone(), tokio::runtime::Handle::current());
    let reader = Reader::new(decoder, Arc::clone(&tracker), Box::new(writer));
    let probe = Arc::clone(&metadata);
    let (thread, liveness) = consumer::spawn(config, metadata, reader, stopped.clone())
        .context("starting the consumer thread")?;
    let state = AppState {
        tracker,
        build_version: BUILD_VERSION,
        broker_probe: Arc::new(move || consumer::broker_answers(&probe)),
        database_probe: database_probe(pool),
        consumer: liveness,
    };
    serve(listener, state, stopped).await?;
    join_consumer(thread).await;
    Ok(())
}

/// The thread sees the stop within one poll timeout, finishes the message in hand (its
/// write included), then closes its client.
async fn join_consumer(thread: std::thread::JoinHandle<()>) {
    match tokio::task::spawn_blocking(move || thread.join()).await {
        Ok(Ok(())) => info!("stopped"),
        Ok(Err(_)) => error!("the consumer thread had panicked"),
        Err(error) => error!(%error, "joining the consumer thread did not complete"),
    }
}

/// The pool, connected: the start fails when the database does not answer. The error names
/// the variable; sqlx's own message names neither the URL nor its password.
async fn connect_database(database: &DatabaseConfig) -> anyhow::Result<PgPool> {
    store::connect(database.connect_options()?)
        .await
        .with_context(|| format!("connecting to the database of {DATABASE_URL_VAR}"))
}

fn database_probe(pool: PgPool) -> DatabaseProbe {
    Arc::new(move || {
        let pool = pool.clone();
        Box::pin(async move { store::answers(&pool).await })
    })
}

/// The metadata client, once the brokers it advertises are checked to be Shelkyr's.
async fn connect(config: &Config) -> anyhow::Result<Arc<BaseConsumer>> {
    let client = consumer::metadata_client(config).context("creating the metadata client")?;
    let client = Arc::new(client);
    let checked = Arc::clone(&client);
    tokio::task::spawn_blocking(move || {
        consumer::require_shelkyr_brokers(consumer::advertised_brokers(&checked))
    })
    .await??;
    Ok(client)
}

/// Turns true on SIGTERM or Ctrl-C.
fn stop_on_signal() -> anyhow::Result<watch::Receiver<bool>> {
    let mut terminate =
        signal(SignalKind::terminate()).context("installing the SIGTERM handler")?;
    let (stop, stopped) = watch::channel(false);
    tokio::spawn(async move {
        tokio::select! {
            _ = terminate.recv() => info!("SIGTERM: stopping"),
            _ = tokio::signal::ctrl_c() => info!("SIGINT: stopping"),
        }
        // No receiver left means everything stopped already.
        let _ = stop.send(true);
    });
    Ok(stopped)
}

async fn serve(
    listener: TcpListener,
    state: AppState,
    stopped: watch::Receiver<bool>,
) -> anyhow::Result<()> {
    info!(listen = %listener.local_addr()?, "serving /status, /health, /ready");
    let mut until_stopped = stopped.clone();
    let serving = axum::serve(listener, router(state))
        .with_graceful_shutdown(async move {
            let _ = until_stopped.wait_for(|stopped| *stopped).await;
        })
        .into_future();
    match api::bounded(serving, stopped, SHUTDOWN_GRACE).await {
        Some(served) => served.context("serving the API"),
        None => {
            warn!(
                grace_s = SHUTDOWN_GRACE.as_secs(),
                "connections still open after the stop: closing them"
            );
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn init_logging_refuses_a_bad_filter_naming_the_variable() {
        let error = init_logging("info,service_anomaly_detector=loudest").unwrap_err();
        assert!(error.to_string().contains(LOG_FILTER_VAR), "{error}");
    }
}
