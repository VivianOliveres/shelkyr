"""Every endpoint the replayer touches must be Shelkyr's own, checked before the first call.

Shelkyr's stack publishes loopback ports in its own range only ("Isolation by design",
`.claude/rules/core/agent-conduct.md`): a standard port or a remote host is another
stack's, and the reset deletes the records of a topic, so it must never reach one.
"""

from collections.abc import Iterable
from urllib.parse import urlsplit

from psycopg import ProgrammingError
from psycopg.conninfo import conninfo_to_dict

from config import Config

# The shell copy is `PORT_MIN`/`PORT_MAX` in scripts/smoke-stack.sh; a unit test holds the two
# equal.
SHELKYR_PORTS = range(20000, 30000)
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_URL_SCHEMES = frozenset({"http", "https", "postgresql", "postgres"})


class ForeignEndpointError(RuntimeError):
    """An endpoint of the configuration is not one of Shelkyr's stack."""


def host_port_problem(host: str | None, port: int | None) -> str | None:
    """None for a loopback host with a port of Shelkyr's range, else what is wrong."""
    if host in LOOPBACK_HOSTS and port in SHELKYR_PORTS:
        return None
    return (
        f"{host}:{port} is not a loopback host with a port in "
        f"{SHELKYR_PORTS.start}-{SHELKYR_PORTS.stop - 1}"
    )


def _url_problem(url: str) -> str | None:
    """Only the host and port are ever shown: a database URL holds the password."""
    parts = urlsplit(url)
    if parts.scheme not in _URL_SCHEMES:
        return f"scheme '{parts.scheme}' is not a network endpoint ({sorted(_URL_SCHEMES)})"
    try:
        port = parts.port
    except ValueError:
        return f"{parts.hostname}: the port is not a number"
    return host_port_problem(parts.hostname, port)


def _servers_problem(servers: str) -> str:
    """A Kafka bootstrap list, `host:port[,host:port]`. Returns '' when every server is ours."""
    problems = [_url_problem(f"http://{server.strip()}") for server in servers.split(",")]
    return "; ".join(problem for problem in problems if problem)


def _libpq_problems(url: str) -> list[str] | None:
    """What libpq would connect to that is not Shelkyr's, as parameter names only.

    The URL is read as libpq reads it (a `host=` or `port=` query parameter overrides the
    authority part, several hosts are tried in turn), and no value of it is ever returned:
    with an unescaped `@` or `/` in the password, the "host" is a piece of the password.
    None: libpq cannot parse it.
    """
    try:
        params = conninfo_to_dict(url)
    except ProgrammingError:  # libpq's message quotes the string: it is not passed on
        return None
    # A missing host or port is libpq's default (a local socket, 5432): refused like a foreign one.
    hosts = _listed(params, "host")
    addresses = [address for address in _listed(params, "hostaddr") if address]
    ports = [int(port) if port.isdigit() else None for port in _listed(params, "port")]
    checks = {
        "a host that is not loopback": any(host not in LOOPBACK_HOSTS for host in hosts),
        "a hostaddr that is not loopback": any(a not in LOOPBACK_HOSTS for a in addresses),
        f"a port outside {SHELKYR_PORTS.start}-{SHELKYR_PORTS.stop - 1}": any(
            port not in SHELKYR_PORTS for port in ports
        ),
        "a service definition": "service" in params,
    }
    return [problem for problem, failed in checks.items() if failed]


def _listed(params: dict, key: str) -> list[str]:
    """A libpq parameter as its comma-separated values ([""] when absent)."""
    return str(params.get(key) or "").split(",")


def _database_problem(url: str | None) -> str | None:
    if url is None:
        return "not set"
    problems = _libpq_problems(url)
    if problems is None:
        return "libpq cannot parse it (value not shown: the URL holds the password)"
    if not problems:
        return None
    return (
        "libpq would use "
        + "; ".join(problems)
        + " (values not shown: the URL holds the password)"  # pragma: no mutate - error wording
    )


def _port_problem(port: str, url: str) -> str | None:
    """`url` is built from `port`: anything but digits could change its host or its path."""
    if not port.isdigit():
        return f"'{port}' is not a port number"
    return _url_problem(url)


def endpoint_problems(config: Config) -> list[str]:
    """One line per endpoint that is not Shelkyr's, named by its variable."""
    redirecting = {
        name: "set in the environment, it can send a connection elsewhere. Unset it"
        for name in config.redirecting_variables
    }
    found = redirecting | {
        "SHELKYR_KAFKA_BOOTSTRAP_SERVERS": _servers_problem(config.kafka_bootstrap_servers),
        "SHELKYR_SCHEMA_REGISTRY_URL": _url_problem(config.schema_registry_url),
        "SHELKYR_DATABASE_URL": _database_problem(config.database_url),
        "SHELKYR_MLFLOW_TRACKING_URI": _url_problem(config.mlflow_tracking_uri),
        "SHELKYR_S3_ENDPOINT_URL": _url_problem(config.s3_endpoint_url),
        "SHELKYR_ANOMALY_DETECTOR_PORT": _port_problem(
            config.anomaly_detector_port, config.anomaly_detector_url
        ),
        "SHELKYR_LLM_BASE_URL": _url_problem(config.llm_base_url),
    }
    return [f"{name}: {problem}" for name, problem in found.items() if problem]


def require_shelkyr_endpoints(config: Config) -> None:
    problems = endpoint_problems(config)
    if problems:
        raise ForeignEndpointError(
            "Refusing to replay: an endpoint is foreign. "  # pragma: no mutate - error wording
            "Fix infra-local/.env (names: .env.example):"  # pragma: no mutate - error wording
            + "".join(f"\n  {problem}" for problem in problems)
        )


def require_shelkyr_brokers(brokers: Iterable[tuple[str, int]]) -> None:
    """The brokers the cluster advertises: the producer writes to these, not to the bootstrap."""
    advertised = list(brokers)
    if not advertised:
        raise ForeignEndpointError(
            "The cluster advertises no broker: is Redpanda up?"  # pragma: no mutate - error wording
        )
    problems = [problem for host, port in advertised if (problem := host_port_problem(host, port))]
    if problems:
        raise ForeignEndpointError(
            "Refusing to replay, foreign broker: "  # pragma: no mutate - error wording
            + "; ".join(problems)
        )
