import dataclasses
import re

import pytest
from replayer_bronze import REPO

from config import load_config

SECRETS = {
    "SHELKYR_S3_ACCESS_KEY_ID": "invented-access-id",
    "SHELKYR_S3_SECRET_ACCESS_KEY": "invented-secret",
    "SHELKYR_DATABASE_URL": "postgresql://u:invented-db-password@127.0.0.1:25432/db",
}


def test_load_config_with_empty_environment_uses_defaults_and_no_credentials():
    config = load_config({})

    assert config.partition_timezone == "Asia/Shanghai"
    assert config.s3_endpoint_url == "http://127.0.0.1:29000"
    assert config.mlflow_tracking_uri == "http://127.0.0.1:25000"
    assert config.s3_secret_access_key is None  # secret-hygiene: allow - empty test environment
    assert config.kafka_bootstrap_servers == "127.0.0.1:29092"
    assert config.schema_registry_url == "http://127.0.0.1:28081"
    assert config.database_url is None  # secret-hygiene: allow - empty test environment
    assert config.llm_base_url == "http://127.0.0.1:28000/v1"


def test_load_config_with_environment_values_reads_them(tmp_path):
    env = {**SECRETS, "SHELKYR_S3_BUCKET": "lake", "SHELKYR_PIPELINE_LOCK_DIR": str(tmp_path)}

    config = load_config(env)

    assert (config.s3_bucket, config.lock_dir) == ("lake", tmp_path)
    assert config.s3_secret_access_key == "invented-secret"  # secret-hygiene: allow - invented
    invented = SECRETS["SHELKYR_DATABASE_URL"]
    assert config.database_url == invented  # secret-hygiene: allow - invented


def test_load_config_with_broker_values_reads_them():
    env = {
        "SHELKYR_KAFKA_BOOTSTRAP_SERVERS": "127.0.0.1:21092",
        "SHELKYR_SCHEMA_REGISTRY_URL": "http://127.0.0.1:21081",
    }

    config = load_config(env)

    assert (config.kafka_bootstrap_servers, config.schema_registry_url) == tuple(env.values())


def test_load_config_with_a_model_server_reads_it():
    assert load_config({"SHELKYR_LLM_BASE_URL": "http://127.0.0.1:28001/v1"}).llm_base_url == (
        "http://127.0.0.1:28001/v1"
    )


def test_load_config_records_the_names_of_redirecting_variables_never_their_values():
    env = {"PGHOSTADDR": "10.9.9.9", "HTTPS_PROXY": "http://proxy.invalid", "PGPORT": ""}

    config = load_config(env)

    assert config.redirecting_variables == ("PGHOSTADDR", "HTTPS_PROXY")
    assert "10.9.9.9" not in repr(config)


def test_config_repr_with_credentials_set_never_shows_them():
    shown = repr(load_config(SECRETS))

    assert "invented-access-id" not in shown
    assert "invented-secret" not in shown
    assert "invented-db-password" not in shown
    assert "s3_bucket" in shown


def test_config_assignment_after_load_is_refused():
    config = load_config({})

    with pytest.raises(dataclasses.FrozenInstanceError):
        config.s3_bucket = "other"  # type: ignore[misc]


def test_load_config_detector_port_defaults_to_the_value_of_the_env_example():
    example = (REPO / "infra-local" / ".env.example").read_text(encoding="utf-8")

    match = re.search(r"^SHELKYR_ANOMALY_DETECTOR_PORT=(\d+)$", example, re.MULTILINE)

    assert match, "infra-local/.env.example no longer sets SHELKYR_ANOMALY_DETECTOR_PORT"
    assert load_config({}).anomaly_detector_port == match[1]


def test_anomaly_detector_url_is_on_loopback_at_the_configured_port():
    config = load_config({"SHELKYR_ANOMALY_DETECTOR_PORT": "28091"})

    assert config.anomaly_detector_port == "28091"
    assert config.anomaly_detector_url == "http://127.0.0.1:28091"
