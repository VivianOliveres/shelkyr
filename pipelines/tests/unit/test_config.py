import dataclasses

import pytest

from config import load_config

SECRETS = {
    "SHELKYR_S3_ACCESS_KEY_ID": "invented-access-id",
    "SHELKYR_S3_SECRET_ACCESS_KEY": "invented-secret",
}


def test_load_config_with_empty_environment_uses_defaults_and_no_credentials():
    config = load_config({})

    assert config.partition_timezone == "Asia/Shanghai"
    assert config.s3_endpoint_url == "http://127.0.0.1:29000"
    assert config.mlflow_tracking_uri == "http://127.0.0.1:25000"
    assert config.s3_secret_access_key is None


def test_load_config_with_environment_values_reads_them(tmp_path):
    env = {**SECRETS, "SHELKYR_S3_BUCKET": "lake", "SHELKYR_PIPELINE_LOCK_DIR": str(tmp_path)}

    config = load_config(env)

    assert (config.s3_bucket, config.lock_dir) == ("lake", tmp_path)
    assert config.s3_secret_access_key == "invented-secret"


def test_config_repr_with_credentials_set_never_shows_them():
    shown = repr(load_config(SECRETS))

    assert "invented-access-id" not in shown
    assert "invented-secret" not in shown
    assert "s3_bucket" in shown


def test_config_assignment_after_load_is_refused():
    config = load_config({})

    with pytest.raises(dataclasses.FrozenInstanceError):
        config.s3_bucket = "other"  # type: ignore[misc]
