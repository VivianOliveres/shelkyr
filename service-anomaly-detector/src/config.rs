//! The configuration, read once from `SHELKYR_*` variables, and the refusal of any endpoint
//! that is not Shelkyr's own: a loopback host with a port in Shelkyr's range (the rule and
//! its one definition are in `isolation.rs`).

use std::env::VarError;
use std::str::FromStr;

use secrecy::{ExposeSecret, SecretString};
use sqlx::postgres::PgConnectOptions;

pub use crate::isolation::{LOOPBACK_HOSTS, SHELKYR_PORTS, host_port_problem};

pub const BOOTSTRAP_SERVERS_VAR: &str = "SHELKYR_KAFKA_BOOTSTRAP_SERVERS";
pub const LISTEN_PORT_VAR: &str = "SHELKYR_ANOMALY_DETECTOR_PORT";
pub const LOG_FILTER_VAR: &str = "SHELKYR_ANOMALY_DETECTOR_LOG";
/// The stack's Postgres, as the replayer and `just migrate` read it. Holds a password: a
/// message names this variable, never its value.
pub const DATABASE_URL_VAR: &str = "SHELKYR_DATABASE_URL";
/// Used when the variable is unset; `infra-local/.env.example` holds the same value, and a
/// test holds the two equal.
pub const DEFAULT_LISTEN_PORT: u16 = 28090;
/// `tracing` filter syntax. `debug` adds one line per message.
pub const DEFAULT_LOG_FILTER: &str = "info";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    /// The Kafka bootstrap list, `host:port[,host:port]`; every server is Shelkyr's.
    pub bootstrap_servers: String,
    /// The HTTP API listens on 127.0.0.1 at this port, and nowhere else.
    pub listen_port: u16,
    pub log_filter: String,
}

/// A variable that stops the start. No variable here holds a secret, so values are shown.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum ConfigError {
    #[error("{0} is not set: expected it in infra-local/.env (names: .env.example)")]
    Missing(&'static str),
    #[error("{0} is not valid Unicode")]
    NotUnicode(&'static str),
    #[error("{name}: {problem}. Refusing an endpoint that is not Shelkyr's")]
    Foreign { name: &'static str, problem: String },
    #[error("{name} is '{value}': expected a port in {}-{}", SHELKYR_PORTS.start(), SHELKYR_PORTS.end())]
    Port { name: &'static str, value: String },
}

impl Config {
    pub fn from_env() -> Result<Self, ConfigError> {
        Self::from_lookup(|name| std::env::var(name))
    }

    /// `lookup` is `std::env::var` in the service, a map in the tests.
    pub fn from_lookup(
        lookup: impl Fn(&str) -> Result<String, VarError>,
    ) -> Result<Self, ConfigError> {
        let read = |name: &'static str| match lookup(name) {
            Ok(value) => Ok(Some(value)),
            Err(VarError::NotPresent) => Ok(None),
            Err(VarError::NotUnicode(_)) => Err(ConfigError::NotUnicode(name)),
        };
        let bootstrap_servers =
            read(BOOTSTRAP_SERVERS_VAR)?.ok_or(ConfigError::Missing(BOOTSTRAP_SERVERS_VAR))?;
        if let Some(problem) = servers_problem(&bootstrap_servers) {
            return Err(ConfigError::Foreign {
                name: BOOTSTRAP_SERVERS_VAR,
                problem,
            });
        }
        let listen_port = match read(LISTEN_PORT_VAR)? {
            None => DEFAULT_LISTEN_PORT,
            Some(value) => parse_port(&value).ok_or(ConfigError::Port {
                name: LISTEN_PORT_VAR,
                value,
            })?,
        };
        let log_filter = read(LOG_FILTER_VAR)?.unwrap_or_else(|| DEFAULT_LOG_FILTER.to_owned());
        Ok(Self {
            bootstrap_servers,
            listen_port,
            log_filter,
        })
    }
}

fn parse_port(value: &str) -> Option<u16> {
    value
        .parse::<u16>()
        .ok()
        .filter(|port| SHELKYR_PORTS.contains(port))
}

fn server_problem(server: &str) -> Option<String> {
    let Some((host, port)) = split_host_port(server) else {
        return Some(format!("'{server}' is not host:port"));
    };
    match port.parse::<i64>() {
        Ok(port) => host_port_problem(host, port),
        Err(_) => Some(format!("'{server}': the port is not a number")),
    }
}

/// `host:port`, or `[v6 address]:port`.
fn split_host_port(server: &str) -> Option<(&str, &str)> {
    if let Some(bracketed) = server.strip_prefix('[') {
        return bracketed.split_once("]:");
    }
    server
        .rsplit_once(':')
        .filter(|(host, _)| !host.contains(':'))
}

/// None when every server of the bootstrap list is Shelkyr's.
pub fn servers_problem(servers: &str) -> Option<String> {
    let problems: Vec<String> = servers
        .split(',')
        .filter_map(|server| server_problem(server.trim()))
        .collect();
    (!problems.is_empty()).then(|| problems.join("; "))
}

/// The brokers the cluster advertises: the consumer reads from these, not from the
/// bootstrap list. None when every one is Shelkyr's.
pub fn advertised_problem(brokers: &[(String, i64)]) -> Option<String> {
    if brokers.is_empty() {
        return Some("the cluster advertises no broker: is Redpanda up?".into());
    }
    let problems: Vec<String> = brokers
        .iter()
        .filter_map(|(host, port)| host_port_problem(host, *port))
        .collect();
    (!problems.is_empty()).then(|| problems.join("; "))
}

/// The database the service writes its detections to. Its URL holds a password: `Debug`
/// shows it redacted, and no error carries any part of it.
#[derive(Clone, Debug)]
pub struct DatabaseConfig {
    url: SecretString,
}

/// The database variable stops the start. The messages name the variable, never a value.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum DatabaseConfigError {
    #[error("{DATABASE_URL_VAR} is not set: expected it in infra-local/.env (names: .env.example)")]
    Missing,
    #[error("{DATABASE_URL_VAR} is not valid Unicode")]
    NotUnicode,
    #[error(
        "{DATABASE_URL_VAR} does not parse: expected postgresql://user:password@host:port/database"
    )]
    Unparsable,
    #[error(
        "{DATABASE_URL_VAR}: its host and port, as the client resolves them (PGHOST and PGPORT \
         included), are not a loopback host with a port in {}-{}. Refusing an endpoint that is \
         not Shelkyr's",
        SHELKYR_PORTS.start(),
        SHELKYR_PORTS.end()
    )]
    Foreign,
}

impl DatabaseConfig {
    pub fn from_env() -> Result<Self, DatabaseConfigError> {
        Self::from_lookup(|name| std::env::var(name))
    }

    /// `lookup` is `std::env::var` in the service, a map in the tests.
    pub fn from_lookup(
        lookup: impl Fn(&str) -> Result<String, VarError>,
    ) -> Result<Self, DatabaseConfigError> {
        let url = match lookup(DATABASE_URL_VAR) {
            Ok(url) => SecretString::from(url),
            Err(VarError::NotPresent) => return Err(DatabaseConfigError::Missing),
            Err(VarError::NotUnicode(_)) => return Err(DatabaseConfigError::NotUnicode),
        };
        let config = Self { url };
        let options = config.connect_options()?;
        let ours = options.get_socket().is_none()
            && host_port_problem(options.get_host(), i64::from(options.get_port())).is_none();
        if ours {
            Ok(config)
        } else {
            Err(DatabaseConfigError::Foreign)
        }
    }

    /// The client's options. sqlx fills what the URL leaves out from libpq's `PG*` variables,
    /// so the host and port are checked on this result, not on the URL.
    pub fn connect_options(&self) -> Result<PgConnectOptions, DatabaseConfigError> {
        // The parser's error is dropped: it may quote a part of the URL.
        PgConnectOptions::from_str(self.url.expose_secret())
            .map_err(|_| DatabaseConfigError::Unparsable)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn config_of(pairs: &[(&str, &str)]) -> Result<Config, ConfigError> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
            .collect();
        Config::from_lookup(|name| map.get(name).cloned().ok_or(VarError::NotPresent))
    }

    #[test]
    fn config_with_only_the_brokers_uses_the_defaults() {
        let config = config_of(&[(BOOTSTRAP_SERVERS_VAR, "127.0.0.1:29092")]).unwrap();
        assert_eq!(
            config,
            Config {
                bootstrap_servers: "127.0.0.1:29092".into(),
                listen_port: DEFAULT_LISTEN_PORT,
                log_filter: DEFAULT_LOG_FILTER.into(),
            }
        );
    }

    #[test]
    fn config_reads_every_variable() {
        let config = config_of(&[
            (BOOTSTRAP_SERVERS_VAR, "localhost:29092,[::1]:29093"),
            (LISTEN_PORT_VAR, "28091"),
            (LOG_FILTER_VAR, "debug"),
        ])
        .unwrap();
        assert_eq!(config.listen_port, 28091);
        assert_eq!(config.log_filter, "debug");
        assert_eq!(config.bootstrap_servers, "localhost:29092,[::1]:29093");
    }

    #[test]
    fn config_without_brokers_names_the_variable() {
        let error = config_of(&[]).unwrap_err();
        assert_eq!(error, ConfigError::Missing(BOOTSTRAP_SERVERS_VAR));
        assert!(
            error
                .to_string()
                .contains("SHELKYR_KAFKA_BOOTSTRAP_SERVERS")
        );
    }

    #[test]
    fn config_never_reads_an_unprefixed_variable() {
        let read = std::cell::RefCell::new(Vec::new());
        let _ = Config::from_lookup(|name| {
            read.borrow_mut().push(name.to_owned());
            Err(VarError::NotPresent)
        });
        let _ = Config::from_lookup(|name| {
            read.borrow_mut().push(name.to_owned());
            Ok("127.0.0.1:29092".into())
        });
        assert!(
            read.borrow()
                .iter()
                .all(|name| name.starts_with("SHELKYR_"))
        );
    }

    #[test]
    fn config_refuses_a_foreign_broker() {
        for servers in [
            "127.0.0.1:9092",
            "10.0.0.5:29092",
            "127.0.0.1:29092,kafka.example.com:29092",
            "127.0.0.1:30000",
            "127.0.0.1:19999",
            "127.0.0.1",
            "127.0.0.1:port",
            "PLAINTEXT://127.0.0.1:29092",
            "::1:29092",
        ] {
            let error = config_of(&[(BOOTSTRAP_SERVERS_VAR, servers)]).unwrap_err();
            assert!(
                matches!(
                    error,
                    ConfigError::Foreign {
                        name: BOOTSTRAP_SERVERS_VAR,
                        ..
                    }
                ),
                "{servers}: {error}"
            );
        }
    }

    #[test]
    fn config_accepts_the_bounds_of_the_range() {
        for servers in ["127.0.0.1:20000", "127.0.0.1:29999"] {
            assert!(
                config_of(&[(BOOTSTRAP_SERVERS_VAR, servers)]).is_ok(),
                "{servers}"
            );
        }
    }

    #[test]
    fn config_refuses_a_listen_port_outside_the_range() {
        for port in ["8080", "30000", "19999", "port", "-1", "70000"] {
            let error = config_of(&[
                (BOOTSTRAP_SERVERS_VAR, "127.0.0.1:29092"),
                (LISTEN_PORT_VAR, port),
            ])
            .unwrap_err();
            assert_eq!(
                error,
                ConfigError::Port {
                    name: LISTEN_PORT_VAR,
                    value: port.into()
                }
            );
        }
    }

    #[test]
    fn config_accepts_listen_ports_at_the_bounds() {
        for port in ["20000", "29999"] {
            let config = config_of(&[
                (BOOTSTRAP_SERVERS_VAR, "127.0.0.1:29092"),
                (LISTEN_PORT_VAR, port),
            ])
            .unwrap();
            assert_eq!(config.listen_port.to_string(), port);
        }
    }

    #[test]
    fn config_refuses_a_variable_that_is_not_unicode() {
        let error = Config::from_lookup(|_| Err(VarError::NotUnicode("\u{fffd}".into())));
        assert_eq!(
            error.unwrap_err(),
            ConfigError::NotUnicode(BOOTSTRAP_SERVERS_VAR)
        );
    }

    #[test]
    fn advertised_brokers_must_be_shelkyr_s() {
        assert_eq!(advertised_problem(&[("localhost".into(), 29092)]), None);
        let foreign = advertised_problem(&[("localhost".into(), 29092), ("redpanda".into(), 9092)]);
        assert_eq!(
            foreign.as_deref(),
            Some("redpanda:9092 is not a loopback host with a port in 20000-29999")
        );
        assert!(advertised_problem(&[]).unwrap().contains("no broker"));
        assert!(advertised_problem(&[("localhost".into(), -1)]).is_some());
    }

    /// A synthetic password, to look for in every output.
    const PASSWORD: &str = "s3cr3t-synthetic";

    fn database_of(url: Option<&str>) -> Result<DatabaseConfig, DatabaseConfigError> {
        DatabaseConfig::from_lookup(|name| {
            assert_eq!(name, DATABASE_URL_VAR, "only the prefixed variable is read");
            url.map(str::to_owned).ok_or(VarError::NotPresent)
        })
    }

    fn url_at(host_port: &str) -> String {
        format!("postgresql://shelkyr_admin:{PASSWORD}@{host_port}/shelkyr?sslmode=disable")
    }

    #[test]
    fn database_url_of_shelkyr_s_postgres_is_accepted() {
        let config = database_of(Some(&url_at("127.0.0.1:25432"))).unwrap();
        let options = config.connect_options().unwrap();
        assert_eq!(
            (options.get_host(), options.get_port()),
            ("127.0.0.1", 25432)
        );
        assert_eq!(options.get_database(), Some("shelkyr"));
    }

    #[test]
    fn missing_database_url_names_the_variable() {
        let error = database_of(None).unwrap_err();
        assert_eq!(error, DatabaseConfigError::Missing);
        assert!(error.to_string().contains(DATABASE_URL_VAR), "{error}");
    }

    #[test]
    fn database_url_that_is_not_unicode_names_the_variable() {
        let error = DatabaseConfig::from_lookup(|_| Err(VarError::NotUnicode("\u{fffd}".into())));
        assert_eq!(error.unwrap_err(), DatabaseConfigError::NotUnicode);
    }

    #[test]
    fn foreign_database_is_refused_without_showing_the_url() {
        for host_port in [
            "127.0.0.1:5432",
            "10.0.0.5:25432",
            "db.example.com:25432",
            "127.0.0.1:30000",
            "127.0.0.1:19999",
        ] {
            let error = database_of(Some(&url_at(host_port))).unwrap_err();
            assert_eq!(error, DatabaseConfigError::Foreign, "{host_port}");
            let message = error.to_string();
            assert!(message.contains(DATABASE_URL_VAR), "{message}");
            assert!(
                !message.contains(PASSWORD) && !message.contains(host_port),
                "{message}"
            );
        }
    }

    #[test]
    fn database_through_a_unix_socket_is_refused() {
        let url = format!(
            "postgresql://shelkyr_admin:{PASSWORD}@%2Fvar%2Frun%2Fpostgresql:25432/shelkyr"
        );
        assert_eq!(
            database_of(Some(&url)).unwrap_err(),
            DatabaseConfigError::Foreign
        );
    }

    #[test]
    fn unparsable_database_url_is_refused_without_showing_it() {
        let url = format!("not a url {PASSWORD}");
        let error = database_of(Some(&url)).unwrap_err();
        assert_eq!(error, DatabaseConfigError::Unparsable);
        assert!(!error.to_string().contains(PASSWORD));
    }

    #[test]
    fn database_config_debug_does_not_show_the_password() {
        let config = database_of(Some(&url_at("127.0.0.1:25432"))).unwrap();
        let shown = format!("{config:?}");
        assert!(!shown.contains(PASSWORD), "{shown}");
        assert!(shown.contains("REDACTED"), "{shown}");
    }
}
