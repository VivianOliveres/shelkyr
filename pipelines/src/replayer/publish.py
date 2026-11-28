"""Read a window of `bronze/Bank/` and publish it row by row, in the order of the stream.

The order is `available_time`, then the signal (`contract.SIGNALS`), then the natural key of
the signal's dataset: a total order, so two replays of a window publish the same messages.

Memory is bounded by time, not by the window: the window is cut into slices of
`SLICE_WIDTH`, and a slice reads, from the day partitions it overlaps, only its own rows of
each signal (the filter is pushed into the Parquet scan; the files are sorted by available
time, so row groups outside the slice are skipped). The four sorted slices are merged
lazily. Only the datasets of `contract.SIGNALS` are read, all under `bronze/Bank/`: the
labels are outside it and this module never names them.
"""

import heapq
import time
from collections.abc import Callable, Iterable, Iterator
from datetime import UTC, date, datetime, timedelta
from operator import itemgetter

import polars as pl

from replayer.contract import SIGNALS, Row, RunIds, signal_columns, signal_message
from replayer.window import ReplayWindow
from storage.datasets import BANK_AVAILABLE_TIME, BANK_EVENT_TIME, get_spec
from storage.s3_client import S3Client
from utils.logging import get_logger

logger = get_logger(__name__)

PROGRESS_EVERY = 1_000_000
# Ten minutes of a busy day is about 100,000 rows over the four signals.
SLICE_WIDTH = timedelta(minutes=10)
# Below this lead the pacer does not sleep: a sleep per message would cost more than it paces.
_MIN_SLEEP_S = 0.005

# signal -> day partition -> its parquet keys
Plan = dict[str, dict[date, list[str]]]


def plan_window(s3: S3Client, window: ReplayWindow) -> Plan:
    """The files of every partition the window overlaps. A missing partition raises here,
    before anything is published."""
    return {
        signal: s3.partition_keys(dataset, window.days()) for signal, dataset in SIGNALS.items()
    }


def _keys(plan: Plan, signal: str, window: ReplayWindow) -> list[str]:
    return [key for day in window.days() for key in plan[signal][day]]


def _in_window(window: ReplayWindow) -> pl.Expr:
    # The window's bounds are UTC, the zone of the column: the scan prunes row groups on them.
    available = pl.col(BANK_AVAILABLE_TIME)
    return (available >= window.start) & (available < window.end)


def window_counts(s3: S3Client, plan: Plan, window: ReplayWindow) -> dict[str, int]:
    """Rows per signal in the window, counted by one aggregate scan: the control total."""
    counts = {}
    for signal, dataset in SIGNALS.items():
        scan = s3.scan_parquet(_keys(plan, signal, window), dataset=dataset)
        counts[signal] = scan.filter(_in_window(window)).select(pl.len()).collect().item()
    return counts


def _read_slice(s3: S3Client, plan: Plan, signal: str, part: ReplayWindow) -> pl.DataFrame:
    dataset = SIGNALS[signal]
    return (
        s3.scan_parquet(_keys(plan, signal, part), dataset=dataset)
        .filter(_in_window(part))
        # The files are in this order already; the sort makes the stream's order a property
        # of this code, not of how bronze was written.
        .sort(get_spec(dataset).sort_key)
        .select(
            pl.col(BANK_AVAILABLE_TIME).dt.epoch("ms"),
            pl.col(BANK_EVENT_TIME).dt.epoch("ms"),
            *signal_columns(signal),
        )
        .collect()
    )


def _tagged(signal: str, frame: pl.DataFrame) -> Iterator[Row]:
    for available_ms, event_ms, *values in frame.iter_rows():
        yield available_ms, event_ms, signal, tuple(values)


def iter_rows(
    s3: S3Client, plan: Plan, window: ReplayWindow, width: timedelta = SLICE_WIDTH
) -> Iterator[Row]:
    """Every row of the window, in the order of the stream, one slice in memory at a time."""
    for part in window.slices(width):
        streams = [_tagged(signal, _read_slice(s3, plan, signal, part)) for signal in SIGNALS]
        # On equal available times, heapq.merge yields from the earlier stream first: the
        # streams are in the order of SIGNALS, and each one is sorted by its natural key.
        yield from heapq.merge(*streams, key=itemgetter(0))


class Pacer:
    """Holds the publication of a row until `available_time / speed` of wall time has passed
    since the origin. No speed: as fast as the broker accepts. The speed never changes what
    is published, only when."""

    def __init__(
        self,
        speed: float | None,
        origin_ms: int,
        monotonic: Callable[[], float] | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        if speed is not None and speed <= 0:
            raise ValueError(f"Replay speed {speed}: expected a positive factor")
        self._speed = speed
        self._origin_ms = origin_ms
        # Looked up at construction, not at definition: a test can replace the module's clock.
        self._monotonic = monotonic or time.monotonic
        self._sleep = sleep or time.sleep
        # No speed: no pacing, so the clock is never read and the origin never used.
        self._wall_origin = (
            self._monotonic()
            if speed is not None
            else 0.0  # pragma: no mutate - never read without a speed
        )

    def wait_for(self, available_ms: int) -> None:
        if self._speed is None:
            return
        due = self._wall_origin + (available_ms - self._origin_ms) / 1000 / self._speed
        lead = due - self._monotonic()
        if lead > _MIN_SLEEP_S:
            self._sleep(lead)


def publish_rows(
    rows: Iterable[Row], ids: RunIds, emit: Callable[[dict], None], pacer: Pacer
) -> dict[str, int]:
    """Emit one message per row, each at its pace. Returns the messages emitted per signal."""
    counts = dict.fromkeys(SIGNALS, 0)
    for sent, row in enumerate(rows, start=1):
        available_ms, _, signal, _ = row
        pacer.wait_for(available_ms)
        emit(signal_message(ids, row))
        counts[signal] += 1
        if sent % PROGRESS_EVERY == 0:
            logger.info(
                "%d messages published, replay clock at %s",  # pragma: no mutate - log wording
                sent,
                datetime.fromtimestamp(available_ms / 1000, UTC),
            )
    return counts
