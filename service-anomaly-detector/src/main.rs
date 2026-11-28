//! Start-up: configuration, isolation checks, the consumer and the HTTP API; graceful stop on
//! SIGTERM or Ctrl-C.

use std::net::{Ipv4Addr, SocketAddr};
use std::process::ExitCode;
use std::sync::{Arc, Mutex};

use anyhow::{Context, anyhow, bail};
use rdkafka::consumer::BaseConsumer;
use tokio::net::TcpListener;
use tokio::signal::unix::{SignalKind, signal};
use tokio::sync::watch;
use tracing::{error, info};
use tracing_subscriber::EnvFilter;

use service_anomaly_detector::BUILD_VERSION;
use service_anomaly_detector::api::{AppState, router};
use service_anomaly_detector::config::{Config, LOG_FILTER_VAR, advertised_problem};
use service_anomaly_detector::consumer::{self, Reader, TOPIC};
use service_anomaly_detector::message::Decoder;
use service_anomaly_detector::tracker::Tracker;

#[tokio::main]
async fn main() -> ExitCode {
    let config = match Config::from_env() {
        Ok(config) => config,
        Err(error) => {
            eprintln!("service-anomaly-detector: {error}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(error) = init_logging(&config.log_filter) {
        eprintln!("service-anomaly-detector: {error:#}");
        return ExitCode::FAILURE;
    }
    match run(config).await {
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

async fn run(config: Config) -> anyhow::Result<()> {
    // Loopback only: the API is public and unauthenticated (`api.rs`).
    let listen = SocketAddr::from((Ipv4Addr::LOCALHOST, config.listen_port));
    info!(pid = std::process::id(), build_version = BUILD_VERSION, topic = TOPIC, bootstrap_servers = %config.bootstrap_servers, %listen, "starting");
    let decoder = Arc::new(Decoder::new()?);
    let metadata = connect(&config).await?;
    let listener = TcpListener::bind(listen)
        .await
        .with_context(|| format!("binding {listen}"))?;
    let stopped = stop_on_signal()?;
    let tracker = Arc::new(Mutex::new(Tracker::default()));
    let reader = Reader::new(decoder, Arc::clone(&tracker));
    let consuming = tokio::spawn(consumer::consume(
        config,
        Arc::clone(&metadata),
        reader,
        stopped.clone(),
    ));
    let state = AppState {
        tracker,
        build_version: BUILD_VERSION,
        broker_probe: Arc::new(move || consumer::broker_answers(&metadata)),
        consumer: consuming.abort_handle(),
    };
    serve(listener, state, stopped).await?;
    consuming.await.context("joining the consumer")?;
    info!("stopped");
    Ok(())
}

/// The metadata client, once the brokers are checked to be Shelkyr's.
async fn connect(config: &Config) -> anyhow::Result<Arc<BaseConsumer>> {
    let client = consumer::metadata_client(config).context("creating the metadata client")?;
    let client = Arc::new(client);
    require_shelkyr_brokers(&client).await?;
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
    mut stopped: watch::Receiver<bool>,
) -> anyhow::Result<()> {
    info!(listen = %listener.local_addr()?, "serving /status, /health, /ready");
    axum::serve(listener, router(state))
        .with_graceful_shutdown(async move {
            let _ = stopped.wait_for(|stopped| *stopped).await;
        })
        .await
        .context("serving the API")
}

/// The consumer fetches from the brokers the cluster advertises, not from the bootstrap
/// list: each one must be Shelkyr's too, as the replayer checks.
async fn require_shelkyr_brokers(metadata: &Arc<BaseConsumer>) -> anyhow::Result<()> {
    let client = Arc::clone(metadata);
    let brokers = tokio::task::spawn_blocking(move || consumer::advertised_brokers(&client))
        .await?
        .context("fetching the cluster metadata")?;
    if let Some(problem) = advertised_problem(&brokers) {
        bail!("refusing to start, foreign broker: {problem}");
    }
    Ok(())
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
