import re

import pytest
from replayer_bronze import REPO

from config import load_config
from replayer.isolation import (
    SHELKYR_PORTS,
    ForeignEndpointError,
    endpoint_problems,
    require_shelkyr_brokers,
    require_shelkyr_endpoints,
)

OWN = {"SHELKYR_DATABASE_URL": "postgresql://shelkyr_admin:invented-pw@127.0.0.1:25432/shelkyr"}


def test_shelkyr_ports_agree_with_the_shell_copy_of_the_smoke_test():
    script = (REPO / "scripts" / "smoke-stack.sh").read_text()

    match = re.search(r"readonly PORT_MIN=(\d+) PORT_MAX=(\d+)", script)

    assert match, "scripts/smoke-stack.sh no longer defines PORT_MIN and PORT_MAX"
    assert (int(match[1]), int(match[2])) == (SHELKYR_PORTS.start, SHELKYR_PORTS.stop - 1)


def test_endpoint_problems_with_the_default_endpoints_are_none():
    assert endpoint_problems(load_config(OWN)) == []


def test_require_shelkyr_endpoints_with_the_defaults_passes():
    require_shelkyr_endpoints(load_config(OWN))


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("SHELKYR_KAFKA_BOOTSTRAP_SERVERS", "127.0.0.1:9092"),
        ("SHELKYR_KAFKA_BOOTSTRAP_SERVERS", "127.0.0.1:29092,broker.example:29092"),
        ("SHELKYR_KAFKA_BOOTSTRAP_SERVERS", "127.0.0.1"),
        ("SHELKYR_SCHEMA_REGISTRY_URL", "http://127.0.0.1:8081"),
        ("SHELKYR_MLFLOW_TRACKING_URI", "http://10.0.0.5:25000"),
        ("SHELKYR_MLFLOW_TRACKING_URI", "file:///home/someone/mlruns"),
        ("SHELKYR_S3_ENDPOINT_URL", "http://127.0.0.1:9000"),
        ("SHELKYR_S3_ENDPOINT_URL", "http://127.0.0.1"),
        ("SHELKYR_DATABASE_URL", "postgresql://u:invented-pw@127.0.0.1:5432/shelkyr"),
        ("SHELKYR_DATABASE_URL", "postgresql://u:invented-pw@db.example:25432/shelkyr"),
        ("SHELKYR_DATABASE_URL", "postgresql://u:invented-pw@127.0.0.1:30000/shelkyr"),
        ("SHELKYR_LLM_BASE_URL", "http://127.0.0.1:8000/v1"),
        ("SHELKYR_LLM_BASE_URL", "https://api.example/v1"),
        ("SHELKYR_ANOMALY_DETECTOR_PORT", "8080"),
        ("SHELKYR_ANOMALY_DETECTOR_PORT", "30000"),
        ("SHELKYR_ANOMALY_DETECTOR_PORT", "28090@detector.example"),
        ("SHELKYR_ANOMALY_DETECTOR_PORT", "28090/elsewhere"),
        ("SHELKYR_ANOMALY_DETECTOR_PORT", ""),
    ],
)
def test_endpoint_problems_with_a_foreign_endpoint_name_its_variable(variable, value):
    problems = endpoint_problems(load_config(OWN | {variable: value}))

    assert len(problems) == 1
    assert problems[0].startswith(f"{variable}: ")


def test_endpoint_problems_with_localhost_and_ipv6_loopback_are_none():
    env = OWN | {
        "SHELKYR_KAFKA_BOOTSTRAP_SERVERS": "localhost:29092,[::1]:29093",
        "SHELKYR_SCHEMA_REGISTRY_URL": "http://localhost:20000",
        "SHELKYR_MLFLOW_TRACKING_URI": "https://127.0.0.1:29999",
    }

    assert endpoint_problems(load_config(env)) == []


def test_endpoint_problems_with_a_foreign_database_name_the_parameters_not_their_values():
    env = {"SHELKYR_DATABASE_URL": "postgresql://u:invented-pw@db.example:5432/other"}

    problems = endpoint_problems(load_config(env))

    assert problems == [
        "SHELKYR_DATABASE_URL: libpq would use a host that is not loopback; a port outside "
        "20000-29999 (values not shown: the URL holds the password)"
    ]


@pytest.mark.parametrize(
    ("query", "parameter"),
    [
        ("?host=db.example&port=25432", "a host that is not loopback"),
        ("?port=5432", "a port outside 20000-29999"),
        ("?hostaddr=10.1.1.1", "a hostaddr that is not loopback"),
        ("?service=other", "a service definition"),
        ("?host=/var/run/postgresql", "a host that is not loopback"),
    ],
)
def test_endpoint_problems_with_a_url_parameter_redirecting_libpq_refuse_it(query, parameter):
    url = f"postgresql://u:invented-pw@127.0.0.1:25432/shelkyr{query}"

    problems = endpoint_problems(load_config({"SHELKYR_DATABASE_URL": url}))

    assert len(problems) == 1
    assert problems[0].startswith(f"SHELKYR_DATABASE_URL: libpq would use {parameter}")


@pytest.mark.parametrize(
    "netloc",
    ["127.0.0.1:25432,10.0.0.1:25432", "127.0.0.1:25432,127.0.0.1:5432", "127.0.0.1"],
)
def test_endpoint_problems_with_one_of_several_hosts_or_ports_foreign_refuse_it(netloc):
    url = f"postgresql://u:invented-pw@{netloc}/shelkyr"

    assert len(endpoint_problems(load_config({"SHELKYR_DATABASE_URL": url}))) == 1


def test_endpoint_problems_with_several_loopback_hosts_accept_them():
    url = (
        "postgresql://u:invented-pw@127.0.0.1:25432,localhost:25433/shelkyr?hostaddr=127.0.0.1,::1"
    )

    assert endpoint_problems(load_config({"SHELKYR_DATABASE_URL": url})) == []


@pytest.mark.parametrize(
    "url",
    [
        "postgresql://user:Zq7@Xk9/Wv3@127.0.0.1:25432/shelkyr",  # unescaped @ and /
        "postgresql://user:Zq7/Xk9@Wv3@127.0.0.1:25432/shelkyr",
        "postgresql://user:Zq7Xk9Wv3@127.0.0.1:25432/shelkyr?port=Zq7Xk9Wv3",
        "postgresql://user:Zq7 Xk9'Wv3@127.0.0.1:25432/shelkyr?host='Zq7",
    ],
)
def test_endpoint_problems_never_show_a_fragment_of_the_password(url):
    problems = endpoint_problems(load_config({"SHELKYR_DATABASE_URL": url}))
    with pytest.raises(ForeignEndpointError) as raised:
        require_shelkyr_endpoints(load_config({"SHELKYR_DATABASE_URL": url}))

    assert problems
    shown = (" ".join(problems) + str(raised.value)).lower()  # a parsed host is lowercased
    assert not [fragment for fragment in ("zq7", "xk9", "wv3") if fragment in shown]


@pytest.mark.parametrize(
    "variable", ["PGHOST", "PGHOSTADDR", "PGPORT", "PGSERVICE", "HTTP_PROXY", "https_proxy"]
)
def test_endpoint_problems_with_a_redirecting_variable_set_name_it_not_its_value(variable):
    problems = endpoint_problems(load_config(OWN | {variable: "invented-elsewhere:5432"}))

    assert problems == [
        f"{variable}: set in the environment, it can send a connection elsewhere. Unset it"
    ]


def test_endpoint_problems_with_a_server_list_ending_in_a_comma_refuse_the_empty_entry():
    env = OWN | {"SHELKYR_KAFKA_BOOTSTRAP_SERVERS": "127.0.0.1:29092,"}

    assert len(endpoint_problems(load_config(env))) == 1


def test_endpoint_problems_with_a_database_url_libpq_cannot_parse_never_quote_it():
    env = {"SHELKYR_DATABASE_URL": "host='Zq7Xk9 port=25432"}

    assert endpoint_problems(load_config(env)) == [
        "SHELKYR_DATABASE_URL: libpq cannot parse it (value not shown: the URL holds the password)"
    ]


def test_endpoint_problems_without_database_url_name_the_variable():
    assert endpoint_problems(load_config({})) == ["SHELKYR_DATABASE_URL: not set"]


def test_require_shelkyr_endpoints_with_a_foreign_one_raises_with_every_problem():
    env = OWN | {
        "SHELKYR_KAFKA_BOOTSTRAP_SERVERS": "127.0.0.1:9092",
        "SHELKYR_MLFLOW_TRACKING_URI": "http://127.0.0.1:5000",
    }

    with pytest.raises(ForeignEndpointError) as raised:
        require_shelkyr_endpoints(load_config(env))

    assert "SHELKYR_KAFKA_BOOTSTRAP_SERVERS" in str(raised.value)
    assert "SHELKYR_MLFLOW_TRACKING_URI" in str(raised.value)
    assert "infra-local/.env" in str(raised.value)


def test_require_shelkyr_brokers_with_advertised_loopback_brokers_passes():
    require_shelkyr_brokers([("localhost", 29092), ("127.0.0.1", 29093)])


def test_require_shelkyr_brokers_with_a_foreign_advertised_broker_raises():
    with pytest.raises(ForeignEndpointError, match=r"redpanda:9092"):
        require_shelkyr_brokers([("localhost", 29092), ("redpanda", 9092)])


def test_require_shelkyr_brokers_without_any_broker_raises():
    with pytest.raises(ForeignEndpointError, match="no broker"):
        require_shelkyr_brokers([])


def test_endpoint_problems_with_two_foreign_bootstrap_servers_list_both():
    env = OWN | {"SHELKYR_KAFKA_BOOTSTRAP_SERVERS": "127.0.0.1:9092, broker.example:29092"}

    assert endpoint_problems(load_config(env)) == [
        "SHELKYR_KAFKA_BOOTSTRAP_SERVERS: 127.0.0.1:9092 is not a loopback host with a port in "
        "20000-29999; broker.example:29092 is not a loopback host with a port in 20000-29999"
    ]


def test_require_shelkyr_endpoints_lists_one_problem_per_line():
    env = OWN | {
        "SHELKYR_KAFKA_BOOTSTRAP_SERVERS": "127.0.0.1:9092",
        "SHELKYR_MLFLOW_TRACKING_URI": "http://127.0.0.1:5000",
    }

    with pytest.raises(ForeignEndpointError) as raised:
        require_shelkyr_endpoints(load_config(env))

    assert str(raised.value).splitlines()[1:] == [
        "  SHELKYR_KAFKA_BOOTSTRAP_SERVERS: 127.0.0.1:9092 is not a loopback host with a port "
        "in 20000-29999",
        "  SHELKYR_MLFLOW_TRACKING_URI: 127.0.0.1:5000 is not a loopback host with a port in "
        "20000-29999",
    ]


def test_require_shelkyr_brokers_with_two_foreign_brokers_names_both():
    with pytest.raises(ForeignEndpointError) as raised:
        require_shelkyr_brokers([("redpanda", 9092), ("localhost", 9092)])

    assert str(raised.value).endswith(
        "redpanda:9092 is not a loopback host with a port in 20000-29999; "
        "localhost:9092 is not a loopback host with a port in 20000-29999"
    )


def test_endpoint_problems_with_a_detector_port_that_is_not_a_number_name_it():
    problems = endpoint_problems(load_config(OWN | {"SHELKYR_ANOMALY_DETECTOR_PORT": "28090@x"}))

    assert problems == ["SHELKYR_ANOMALY_DETECTOR_PORT: '28090@x' is not a port number"]


def test_endpoint_problems_with_a_detector_port_out_of_the_range_name_it():
    problems = endpoint_problems(load_config(OWN | {"SHELKYR_ANOMALY_DETECTOR_PORT": "8080"}))

    assert problems == [
        "SHELKYR_ANOMALY_DETECTOR_PORT: 127.0.0.1:8080 is not a loopback host with a port in "
        "20000-29999"
    ]
