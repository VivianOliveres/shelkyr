"""Smoke test of the running stack, from the host, with the pipelines' own configuration.

Needs `just up` and the environment of `infra-local/.env` (`just smoke` loads it).
"""

import uuid

import fsspec
import mlflow
import pytest

from config import Config, get_config

pytestmark = pytest.mark.integration

SMOKE_PREFIX = "_smoke"
SMOKE_EXPERIMENT = "stack-smoke"


def _filesystem(config: Config, secret: str | None) -> fsspec.AbstractFileSystem:
    # skip_instance_cache: a cached instance would carry the credentials of an earlier call.
    return fsspec.filesystem(
        "s3",
        key=config.s3_access_key_id,
        secret=secret,
        endpoint_url=config.s3_endpoint_url,
        client_kwargs={"region_name": config.s3_region},
        skip_instance_cache=True,
    )


@pytest.fixture
def config() -> Config:
    config = get_config()
    # Names only: pytest prints every value of a failed assertion.
    present = {
        "SHELKYR_S3_ACCESS_KEY_ID": bool(config.s3_access_key_id),
        "SHELKYR_S3_SECRET_ACCESS_KEY": bool(config.s3_secret_access_key),
    }
    missing = [name for name, is_set in present.items() if not is_set]
    assert not missing, f"{missing} not set: load infra-local/.env"
    return config


def test_object_store_round_trip(config: Config) -> None:
    fs = _filesystem(config, config.s3_secret_access_key)
    key = f"{config.s3_bucket}/{SMOKE_PREFIX}/{uuid.uuid4().hex}"
    fs.pipe_file(key, b"probe")
    try:
        assert fs.cat_file(key) == b"probe"
    finally:
        fs.rm_file(key)
    assert not fs.exists(key)


def test_object_store_refuses_a_wrong_secret(config: Config) -> None:
    fs = _filesystem(config, "wrong-secret-key")
    with pytest.raises(PermissionError):
        fs.ls(config.s3_bucket)


def test_mlflow_logs_a_run_and_its_artifact(config: Config) -> None:
    """One run with one artifact exercises MLflow to Postgres and MLflow to the object store."""
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    mlflow.set_experiment(SMOKE_EXPERIMENT)
    with mlflow.start_run() as run:
        mlflow.log_param("probe", "1")
        mlflow.log_text("probe", "probe.txt")
    try:
        assert mlflow.get_run(run.info.run_id).data.params == {"probe": "1"}
        assert mlflow.artifacts.load_text(f"runs:/{run.info.run_id}/probe.txt") == "probe"
    finally:
        mlflow.delete_run(run.info.run_id)
