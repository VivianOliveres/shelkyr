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
    )


@cache
def get_config() -> Config:
    return load_config(os.environ)
