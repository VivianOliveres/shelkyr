//! The binary itself, on configurations it must refuse before it opens any connection: no
//! broker is needed, and the process exits on its own.

// The whole file is test code; clippy's allow-unwrap-in-tests only sees `#[test]` functions.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::process::{Command, Output};

use service_anomaly_detector::config::{BOOTSTRAP_SERVERS_VAR, DATABASE_URL_VAR, LISTEN_PORT_VAR};

/// The binary with only `vars` in its environment: nothing of this shell reaches it.
fn run_with(vars: &[(&str, &str)]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_service-anomaly-detector"))
        .env_clear()
        .envs(vars.iter().copied())
        .output()
        .unwrap()
}

#[test]
fn a_foreign_broker_stops_the_start_with_a_failure() {
    let output = run_with(&[(BOOTSTRAP_SERVERS_VAR, "127.0.0.1:9092")]);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("Refusing an endpoint that is not Shelkyr's"),
        "{stderr}"
    );
}

#[test]
fn a_missing_broker_variable_stops_the_start_naming_it() {
    let output = run_with(&[(LISTEN_PORT_VAR, "28090")]);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains(BOOTSTRAP_SERVERS_VAR), "{stderr}");
}

#[test]
fn a_missing_database_variable_stops_the_start_naming_it() {
    let output = run_with(&[(BOOTSTRAP_SERVERS_VAR, "127.0.0.1:29092")]);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains(&format!("{DATABASE_URL_VAR} is not set")),
        "{stderr}"
    );
}

#[test]
fn a_foreign_database_stops_the_start_without_showing_its_url() {
    let password = "s3cr3t-synthetic";
    let url = format!("postgresql://someone:{password}@127.0.0.1:5432/other");
    let output = run_with(&[
        (BOOTSTRAP_SERVERS_VAR, "127.0.0.1:29092"),
        (DATABASE_URL_VAR, &url),
    ]);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("Refusing an endpoint that is not Shelkyr's"),
        "{stderr}"
    );
    assert!(stderr.contains(DATABASE_URL_VAR), "{stderr}");
    assert!(
        !stderr.contains(password) && !stderr.contains("5432/other"),
        "{stderr}"
    );
}
