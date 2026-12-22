"""The one configuration object, read from the environment once per process.

The defaults are Shelkyr's own endpoints (`infra-local/.env.example`). They are never the
standard ports: another project on this machine serves an object store and MLflow there, and
a command run without the env file must not reach it.
"""

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

# Variables that send a connection elsewhere than the configured endpoint: libpq reads the
# PG* ones when the URL leaves a parameter out (PGHOSTADDR even when the host is set), and
# the HTTP clients route loopback through a proxy unless NO_PROXY says otherwise.
REDIRECTING_VARIABLES = (
    "PGHOST",
    "PGHOSTADDR",
    "PGPORT",
    "PGSERVICE",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)


@dataclass(frozen=True)
class Config:
    s3_endpoint_url: str
    s3_bucket: str
    s3_region: str
    # None when unset: only code that opens the object store needs them, and it names the
    # missing variable itself. repr=False keeps them out of logs and tracebacks.
    s3_access_key_id: str | None = field(repr=False)
    s3_secret_access_key: str | None = field(repr=False)
    partition_timezone: str
    lock_dir: Path
    mlflow_tracking_uri: str
    kafka_bootstrap_servers: str
    schema_registry_url: str
    # Holds the password, hence no default and repr=False; None when unset, and the code that
    # opens the database names the missing variable.
    database_url: str | None = field(repr=False)
    # As written in the environment: the isolation check names a value that is not a port.
    anomaly_detector_port: str
    # The OpenAI-compatible API of the LLM explainer's model server (`just llm-up`).
    llm_base_url: str
    # The names of the REDIRECTING_VARIABLES set in the environment; never their values.
    redirecting_variables: tuple[str, ...] = ()

    @property
    def anomaly_detector_url(self) -> str:
        """The detector's HTTP API: it binds 127.0.0.1 only (`service-anomaly-detector`)."""
        return f"http://127.0.0.1:{self.anomaly_detector_port}"


def load_config(env: Mapping[str, str]) -> Config:
    return Config(
        s3_endpoint_url=env.get("SHELKYR_S3_ENDPOINT_URL", "http://127.0.0.1:29000"),
        s3_bucket=env.get("SHELKYR_S3_BUCKET", "shelkyr"),
        s3_region=env.get("SHELKYR_S3_REGION", "us-east-1"),
        s3_access_key_id=env.get("SHELKYR_S3_ACCESS_KEY_ID"),
        s3_secret_access_key=env.get("SHELKYR_S3_SECRET_ACCESS_KEY"),
        partition_timezone=env.get("SHELKYR_PARTITION_TIMEZONE", "Asia/Shanghai"),
        lock_dir=Path(
            env.get("SHELKYR_PIPELINE_LOCK_DIR", "~/.local/state/shelkyr/locks")
        ).expanduser(),
        mlflow_tracking_uri=env.get("SHELKYR_MLFLOW_TRACKING_URI", "http://127.0.0.1:25000"),
        kafka_bootstrap_servers=env.get("SHELKYR_KAFKA_BOOTSTRAP_SERVERS", "127.0.0.1:29092"),
        schema_registry_url=env.get("SHELKYR_SCHEMA_REGISTRY_URL", "http://127.0.0.1:28081"),
        database_url=env.get("SHELKYR_DATABASE_URL"),
        anomaly_detector_port=env.get("SHELKYR_ANOMALY_DETECTOR_PORT", "28090"),
        llm_base_url=env.get("SHELKYR_LLM_BASE_URL", "http://127.0.0.1:28000/v1"),
        redirecting_variables=tuple(name for name in REDIRECTING_VARIABLES if env.get(name)),
    )


@cache
def get_config() -> Config:
    return load_config(os.environ)
