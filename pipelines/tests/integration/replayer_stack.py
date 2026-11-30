"""Shared helpers of the replayer's integration tests: the checked configuration, the bronze
counts of a window, and the removal of what a test's replays created."""

import mlflow
import psycopg

from config import Config, get_config
from replayer.isolation import require_shelkyr_endpoints
from replayer.publish import plan_window, window_counts
from replayer.window import ReplayWindow
from storage.s3_client import S3Client


def checked_config() -> Config:
    """The process configuration, with its secrets present and every endpoint Shelkyr's."""
    config = get_config()
    # Names only: pytest prints every value of a failed assertion.
    present = {
        "SHELKYR_DATABASE_URL": bool(config.database_url),
        "SHELKYR_S3_ACCESS_KEY_ID": bool(config.s3_access_key_id),
        "SHELKYR_S3_SECRET_ACCESS_KEY": bool(config.s3_secret_access_key),
    }
    missing = [name for name, is_set in present.items() if not is_set]
    assert not missing, f"{missing} not set: run through `just test-integration`"
    # Before any client exists, the cleanup included: it deletes rows and runs.
    require_shelkyr_endpoints(config)
    return config


def bronze_counts(config: Config, window: ReplayWindow) -> dict[str, int]:
    s3 = S3Client.from_config(config)
    return window_counts(s3, plan_window(s3, window), window)


def remove_created(config: Config, run_ids: list[str], experiment_id: str | None) -> None:
    """The MLflow runs, `detection` rows and `replay_run` rows of `run_ids`, and the
    `experiment` row when the test created it (None: it existed before the test, and stays).
    Nothing else. The endpoints were checked by `checked_config`."""
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    for run_id in run_ids:
        mlflow.delete_run(run_id)
    with psycopg.connect(config.database_url or "", autocommit=True) as db:
        # Before their runs: the composite foreign key refers to replay_run.
        db.execute("DELETE FROM detection WHERE replay_run_id = ANY(%s)", (run_ids,))
        db.execute("DELETE FROM replay_run WHERE replay_run_id = ANY(%s)", (run_ids,))
        if experiment_id is not None:
            db.execute("DELETE FROM experiment WHERE experiment_id = %s", (experiment_id,))
