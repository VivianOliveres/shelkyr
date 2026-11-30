//! Shelkyr's endpoints are loopback hosts with a port in Shelkyr's range ("Isolation by
//! design", `.claude/rules/core/agent-conduct.md`). The replayer applies the same rule
//! (`pipelines/src/replayer/isolation.py`); a test holds the two copies of the range and of
//! the loopback names equal.
//!
//! This file has no dependency: `build.rs` compiles it too (`#[path]`), so the build script's
//! check of sqlx's `DATABASE_URL` and the service's checks share one definition.

use std::ops::RangeInclusive;

/// Shelkyr's ports. Python's copy: `SHELKYR_PORTS` in `pipelines/src/replayer/isolation.py`.
pub const SHELKYR_PORTS: RangeInclusive<u16> = 20000..=29999;
/// Python's copy: `LOOPBACK_HOSTS` in `pipelines/src/replayer/isolation.py`.
pub const LOOPBACK_HOSTS: [&str; 3] = ["127.0.0.1", "localhost", "::1"];
/// The query parameters with which sqlx's URL parser replaces the host or the port.
const REDIRECTING_PARAMETERS: [&str; 3] = ["host", "hostaddr", "port"];

/// None when `host:port` is Shelkyr's, else what is wrong with it.
pub fn host_port_problem(host: &str, port: i64) -> Option<String> {
    let ours = LOOPBACK_HOSTS.contains(&host)
        && u16::try_from(port).is_ok_and(|port| SHELKYR_PORTS.contains(&port));
    (!ours).then(|| {
        format!(
            "{host}:{port} is not a loopback host with a port in {}-{}",
            SHELKYR_PORTS.start(),
            SHELKYR_PORTS.end()
        )
    })
}

/// None when sqlx's `DATABASE_URL` names a Shelkyr database: a `postgres://` or
/// `postgresql://` URL with an explicit loopback host and a port in Shelkyr's range, and no
/// query parameter that would replace them. A check of the text only: nothing is dialled.
/// The answer never quotes the URL, which may hold another project's password.
pub fn database_url_problem(url: &str) -> Option<&'static str> {
    let Some(rest) = url
        .strip_prefix("postgres://")
        .or_else(|| url.strip_prefix("postgresql://"))
    else {
        return Some("it is not a postgres:// or postgresql:// URL");
    };
    let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let (authority, tail) = rest.split_at(end);
    let host_port = authority
        .rsplit_once('@')
        .map_or(authority, |(_, after)| after);
    let split = match host_port.strip_prefix('[') {
        Some(bracketed) => bracketed.split_once("]:"),
        None => host_port.rsplit_once(':'),
    };
    let Some((host, port)) = split else {
        return Some("it has no explicit host:port");
    };
    let port = port.parse::<i64>().unwrap_or(-1);
    if host_port_problem(host, port).is_some() {
        return Some("its host and port are not a loopback host with a port in Shelkyr's range");
    }
    let query = tail.split_once('?').map_or("", |(_, query)| query);
    let redirects = query
        .split(['&', '#'])
        .any(|pair| REDIRECTING_PARAMETERS.contains(&pair.split('=').next().unwrap_or(pair)));
    redirects.then_some("a query parameter (host, hostaddr or port) replaces its host or port")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shelkyr_s_database_urls_pass() {
        for url in [
            "postgres://postgres:test@127.0.0.1:25433/postgres",
            "postgresql://shelkyr_admin:p%40ss@127.0.0.1:25432/shelkyr?sslmode=disable",
            "postgres://u@localhost:20000/d",
            "postgres://u@[::1]:29999/d",
            "postgres://u:p@w@127.0.0.1:25433/d",
        ] {
            assert_eq!(database_url_problem(url), None, "{url}");
        }
    }

    #[test]
    fn foreign_database_urls_are_refused_without_quoting_them() {
        for url in [
            "postgres://x@127.0.0.1:1/x",
            "postgres://x@127.0.0.1:5432/x",
            "postgres://x@db.example.com:25433/x",
            "postgres://x@10.0.0.5:25433/x",
            "postgres://x@127.0.0.1:30000/x",
            "postgres://x@127.0.0.1/x",
            "postgres://x@127.0.0.1:port/x",
            "postgres://x@%2Fvar%2Frun%2Fpostgresql:25433/x",
            "postgres://u:p/x@127.0.0.1:25433/x",
            "mysql://x@127.0.0.1:25433/x",
            "postgres://x@127.0.0.1:25433/x?host=db.example.com",
            "postgres://x@127.0.0.1:25433/x?sslmode=disable&hostaddr=10.0.0.5",
            "postgres://x@127.0.0.1:25433/x?port=5432",
            "",
        ] {
            let problem = database_url_problem(url);
            assert!(problem.is_some(), "{url}");
            assert!(!problem.unwrap_or_default().contains("x@"), "{url}");
        }
    }

    #[test]
    fn a_query_without_a_redirecting_parameter_passes() {
        let url = "postgres://u@127.0.0.1:25433/d?sslmode=disable&application_name=hostile";
        assert_eq!(database_url_problem(url), None);
    }
}
