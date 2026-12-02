"""Step 6 of a replay, the score: the detections a replay run wrote, scored against the labels
and the exclusions of the unlabelled failures (`scoring.exclusions`) with `scoring.detection`,
and logged to the run's own MLflow run (`rca-evaluation` rule 14; the replay run id is the
MLflow run id). The rows read must be exactly the ones the services
under test reported committed (`detections` of their status, `replayer.wait`): another
count means a second writer on the run or rows not yet committed, and the run fails before
anything is scored. Also the check the replayer runs before anything is
touched (`check_replay_window`): a scored window must not cut a detection window, a
scenario's window must hold the scenario's expected incident count, or the catalogue and the
labels disagree (regenerate it with `just scenarios`), and the exclusion file must be valid.

Logged: the scoring parameters (`scoring.*`, the exclusions' version included), the UTC+8
days the window overlaps (`replayed_days`), the metrics (`detection.*`), one tag
`undefined.<metric>` per metric without a value, with the reason, the tag
`MISSING_LABEL_DAYS_TAG` when a day only the detection windows reach has no labels
partition (its incidents would be read as none), and the matching as the artifact
`MATCHING_ARTIFACT`.
The role of a day (train, tuning, eval) is not logged: no assignment exists yet. It will be
looked up here from the replayed days, or from the scenario's day.
"""

from datetime import date
from typing import Any

import mlflow

from replayer.window import ReplayWindow
from scoring.detection import (
    Detection,
    DetectionScore,
    Incident,
    incidents_inside,
    matching_record,
    require_whole_detection_windows,
    score_detections,
    scoring_params,
)
from scoring.exclusions import exclusions_path, read_exclusions
from scoring.labels import read_incidents, require_labelled_dataset_days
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


class ExpectedIncidentsError(RuntimeError):
    """A scenario's run holds another number of incidents than the catalogue says."""


class DetectionCountError(RuntimeError):
    """The `detection` rows of a run are not the ones its services reported committed."""


def check_replay_window(s3: S3Client, window: ReplayWindow, expected_incidents: int) -> None:
    """Read only, run before the reset of a scored run, on its scenario's window and expected
    incident count. Raises as `read_scenario_incidents`, and `ExclusionFileError` for an
    invalid exclusion file; returns nothing, so no label value reaches the replayer."""
    read_scenario_incidents(s3, window, expected_incidents)
    read_exclusions(exclusions_path())


def read_scenario_incidents(
    s3: S3Client, window: ReplayWindow, expected_incidents: int
) -> list[Incident]:
    """The incidents a scenario's window scores, earliest first, checked as before a replay.
    Raises:

    - `MissingPartitionError` when a day only the detection windows reach is a dataset day
      with no labels partition: an incident there could be cut by the window unseen;
    - `CutWindowError` when `window` cuts an incident's detection window;
    - `ExpectedIncidentsError` when a scenario's window holds another count than expected.
    """
    incidents, missing = read_incidents(s3, window)
    require_labelled_dataset_days(s3, missing)
    require_whole_detection_windows(incidents, window)
    inside = incidents_inside(incidents, window)
    require_expected_incidents(len(inside), expected_incidents, window)
    return inside


def read_detections(db: Any, replay_run_id: str) -> list[Detection]:
    """The `detection` rows of one replay run, by sequence. `db`: a psycopg connection."""
    rows = db.execute(_SELECT_DETECTIONS, (replay_run_id,)).fetchall()
    return [Detection(*row) for row in rows]


def score_replay_run(  # noqa: PLR0913 - the clients are bound once by the replayer's entry point
    db: Any,
    s3: S3Client,
    replay_run_id: str,
    window: ReplayWindow,
    expected_incidents: int,
    reported_detections: int,
) -> DetectionScore:
    """Score one replay run and log it to its MLflow run, which must be the active one.
    `window` and `expected_incidents`: those of the run's scenario (a scored run replays one).
    `reported_detections`: the rows its services reported committed, which must be the rows
    read."""
    active = mlflow.active_run()
    if active is None or active.info.run_id != replay_run_id:
        found = None if active is None else active.info.run_id
        raise ScoringRunMismatchError(
            f"Scoring replay run {replay_run_id} with active MLflow run {found}. Expected the "
            "replay run's own MLflow run to be active"  # pragma: no mutate - error wording
        )
    incidents, missing_days = read_incidents(s3, window)
    detections = read_detections(db, replay_run_id)
    if len(detections) != reported_detections:
        raise DetectionCountError(
            f"{len(detections)} detection row(s) for replay run {replay_run_id}, its services "
            f"reported {reported_detections} committed. Expected the same rows: another "
            "writer on this run, or rows not committed "  # pragma: no mutate - error wording
            "when the run was reported done"  # pragma: no mutate - error wording
        )
    score = score_detections(incidents, detections, window, read_exclusions(exclusions_path()))
    # Checked before the reset too: here it catches labels rewritten during the replay.
    require_expected_incidents(
        int(score.metrics["detection.incidents"]), expected_incidents, window
    )
    log_score(score, missing_days)
    metrics = score.metrics
    logger.info(
        "Replay run %s scored: %d/%d incident(s) detected, %d detection(s): %d match(es), "
        "%d duplicate(s), %d false positive(s), %d excluded",
        replay_run_id,
        metrics["detection.incidents_detected"],
        metrics["detection.incidents"],
        metrics["detection.detections"],
        metrics["detection.matches"],
        metrics["detection.duplicates"],
        metrics["detection.false_positives"],
        metrics["detection.excluded"],
    )
    return score


def require_expected_incidents(found: int, expected: int, window: ReplayWindow) -> None:
    """The one check of a scenario's count: raises `ExpectedIncidentsError` unless `found`, the
    incidents scored in `window`, is `expected`."""
    if found != expected:
        raise ExpectedIncidentsError(
            f"{found} incident(s) in [{window.start}, {window.end}), the scenario expects "
            f"{expected}. Expected the catalogue to match the labels: "
            "regenerate it with `just scenarios`"  # pragma: no mutate - error wording
        )


def log_score(score: DetectionScore, missing_label_days: list[date]) -> None:
    """To the active MLflow run: parameters, days, metrics, undefined metrics, the label days
    missing, the matching."""
    days = ",".join(str(day) for day in score.window.days())
    mlflow.log_params({**scoring_params(score.exclusions_version), "replayed_days": days})
    mlflow.log_metrics(score.metrics)
    if score.undefined:
        mlflow.set_tags({f"undefined.{name}": why for name, why in score.undefined.items()})
    if missing_label_days:
        missing = ",".join(str(day) for day in missing_label_days)
        mlflow.set_tags({MISSING_LABEL_DAYS_TAG: missing})
    mlflow.log_dict(matching_record(score), MATCHING_ARTIFACT)
