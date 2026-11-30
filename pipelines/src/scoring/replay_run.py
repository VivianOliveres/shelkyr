"""Step 6 of a replay, the score: the detections a replay run wrote, scored against the labels
with `scoring.detection`, and logged to the run's own MLflow run (`rca-evaluation` rule 14;
the replay run id is the MLflow run id).

Logged: the scoring parameters (`scoring.*`), the UTC+8 days the window overlaps
(`replayed_days`), the metrics (`detection.*`), one tag `undefined.<metric>` per metric
without a value, with the reason, the tag `MISSING_LABEL_DAYS_TAG` when a day only the
detection windows reach has no labels partition (its incidents would be read as none), and
the matching as the artifact `MATCHING_ARTIFACT`.
The role of a day (train, tuning, eval) is not logged: no assignment exists yet.
"""

from datetime import date
from typing import Any

import mlflow

from replayer.window import ReplayWindow
from scoring.detection import (
    Detection,
    DetectionScore,
    matching_record,
    score_detections,
    scoring_params,
)
from scoring.labels import read_incidents
from storage.s3_client import S3Client
from utils.logging import get_logger

logger = get_logger(__name__)

MATCHING_ARTIFACT = "scoring/matching.json"
MISSING_LABEL_DAYS_TAG = "scoring.label_days_missing"
# Every row of one replay run (the primary key serves it); the scoring orders them itself.
_SELECT_DETECTIONS = """
    SELECT sequence, detected_at, stage, component FROM detection
    WHERE replay_run_id = %s ORDER BY sequence
"""


class ScoringRunMismatchError(RuntimeError):
    """The active MLflow run is not the replay run being scored."""


def read_detections(db: Any, replay_run_id: str) -> list[Detection]:
    """The `detection` rows of one replay run, by sequence. `db`: a psycopg connection."""
    rows = db.execute(_SELECT_DETECTIONS, (replay_run_id,)).fetchall()
    return [Detection(*row) for row in rows]


def score_replay_run(
    db: Any, s3: S3Client, replay_run_id: str, window: ReplayWindow
) -> DetectionScore:
    """Score one replay run and log it to its MLflow run, which must be the active one."""
    active = mlflow.active_run()
    if active is None or active.info.run_id != replay_run_id:
        found = None if active is None else active.info.run_id
        raise ScoringRunMismatchError(
            f"Scoring replay run {replay_run_id} with active MLflow run {found}. Expected the "
            "replay run's own MLflow run to be active"  # pragma: no mutate - error wording
        )
    incidents, missing_days = read_incidents(s3, window)
    detections = read_detections(db, replay_run_id)
    score = score_detections(incidents, detections, window)
    log_score(score, missing_days)
    metrics = score.metrics
    logger.info(
        "Replay run %s scored: %d/%d incident(s) detected, %d detection(s): %d match(es), "
        "%d duplicate(s), %d false positive(s)",
        replay_run_id,
        metrics["detection.incidents_detected"],
        metrics["detection.incidents"],
        metrics["detection.detections"],
        metrics["detection.matches"],
        metrics["detection.duplicates"],
        metrics["detection.false_positives"],
    )
    return score


def log_score(score: DetectionScore, missing_label_days: list[date]) -> None:
    """To the active MLflow run: parameters, days, metrics, undefined metrics, the label days
    missing, the matching."""
    days = ",".join(str(day) for day in score.window.days())
    mlflow.log_params({**scoring_params(), "replayed_days": days})
    mlflow.log_metrics(score.metrics)
    if score.undefined:
        mlflow.set_tags({f"undefined.{name}": why for name, why in score.undefined.items()})
    if missing_label_days:
        missing = ",".join(str(day) for day in missing_label_days)
        mlflow.set_tags({MISSING_LABEL_DAYS_TAG: missing})
    mlflow.log_dict(matching_record(score), MATCHING_ARTIFACT)
