"""The label reader of the scoring: the incidents that can bear on a replayed window.

The only code that reads the labels dataset to score (`rca-evaluation` rule 2). The
replayer's publishing code never imports this module: `test_replayer_labels_guard.py`.

The labels are partitioned by the UTC+8 day of their t0. The days the window overlaps must
be there: a missing one raises, since "no partition" is not "no incident". The days only
reached by the detection windows around it (an incident up to `WINDOW_AFTER_T0` before the
start, or `WINDOW_BEFORE_T0` after the end) may be absent, as the days around the dataset
are; each one missing is returned to the caller, which tags the run with it, since an
incident there would be read as none.

t0 is `event_time`, the instant normalisation derived once from the source `timestamp`.
"""

from datetime import date

from replayer.window import ReplayWindow
from scoring.detection import WINDOW_AFTER_T0, WINDOW_BEFORE_T0, Incident
from steps.normalize_bank import LABELS, RawBank
from storage.datasets import BANK_EVENT_TIME
from storage.paths import iter_days
from storage.s3_client import MissingPartitionError, S3Client
from utils.logging import get_logger

logger = get_logger(__name__)


def dataset_days(s3: S3Client) -> list[date]:
    """The days of the dataset: the telemetry directories of the raw copy."""
    return RawBank(s3).directories


def require_labelled_dataset_days(s3: S3Client, missing: list[date]) -> None:
    """Raise `MissingPartitionError` when a day of `missing` (margin days without a labels
    partition) is a dataset day: an incident there could be cut by a window unseen. A day
    outside the dataset has no telemetry, so no incident, and stays allowed."""
    unlabelled = sorted(set(missing) & set(dataset_days(s3)))
    if unlabelled:
        raise MissingPartitionError(
            f"{LABELS}: no partition for {[str(day) for day in unlabelled]}, a dataset day the "
            "detection windows around the replayed window reach. "  # pragma: no mutate - wording
            "Expected the labels normalised for every dataset day"  # pragma: no mutate - wording
        )


def label_days(window: ReplayWindow) -> tuple[list[date], list[date]]:
    """The day partitions to read: those the window overlaps, then those only its detection
    windows reach."""
    required = window.days()
    reach = ReplayWindow(window.start - WINDOW_AFTER_T0, window.end + WINDOW_BEFORE_T0)
    return required, [day for day in reach.days() if day not in required]


def read_incidents(s3: S3Client, window: ReplayWindow) -> tuple[list[Incident], list[date]]:
    """Every incident of the day partitions around `window` (`label_days`), and the margin
    days with no partition, read as no incident."""
    required, margin = label_days(window)
    frame, missing = s3.read_days(LABELS, [*required, *margin], allow_missing=True)
    absent = [day for day in missing if day in required]
    if absent:
        raise MissingPartitionError(
            f"{LABELS}: no partition for {[str(day) for day in absent]}, a day of the replayed "
            "window. Expected the labels normalised "  # pragma: no mutate - error wording
            "for every replayed day"  # pragma: no mutate - error wording
        )
    if missing:
        logger.warning(
            "%s: no partition for %s, a day only the detection windows reach: read as no incident",
            LABELS,
            [str(day) for day in missing],
        )
    rows = frame.select(BANK_EVENT_TIME, "component", "reason").iter_rows()
    incidents = [Incident(t0, component, reason) for t0, component, reason in rows]
    logger.info(
        "%s: %d incident(s) read from %d partition(s)",
        LABELS,
        len(incidents),
        len(required) + len(margin) - len(missing),
    )
    return incidents, missing


def read_dataset_incidents(s3: S3Client, days: list[date]) -> list[Incident]:
    """Every incident of the dataset: the labels partitions of every day from the first of
    `days` to the last, those between them allowed missing (no telemetry, so no incident
    is expected there: a scenario derivation refuses one found off `days`)."""
    span = list(iter_days(min(days), max(days)))
    frame, missing = s3.read_days(LABELS, span, allow_missing=True)
    absent = [day for day in missing if day in days]
    if absent:
        raise MissingPartitionError(
            f"{LABELS}: no partition for {[str(day) for day in absent]}, a dataset day. "
            "Expected the labels normalised for every dataset day"  # pragma: no mutate - wording
        )
    rows = frame.select(BANK_EVENT_TIME, "component", "reason").iter_rows()
    return [Incident(t0, component, reason) for t0, component, reason in rows]
