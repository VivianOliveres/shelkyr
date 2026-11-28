"""The window of a replay: `[start, end)` on available time, as aware instants."""

import argparse
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

from storage.paths import iter_days, partition_date

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
MILLISECOND = timedelta(milliseconds=1)


def parse_instant(text: str) -> datetime:
    """An argparse type: an ISO 8601 instant WITH its UTC offset (precision: `ReplayWindow`).

    A naive value is refused: the dataset's days are UTC+8 and its timestamps UTC, so a
    wall time without an offset names two instants eight hours apart.
    """
    try:
        moment = datetime.fromisoformat(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"Invalid instant '{text}'. Expected ISO 8601 with an offset, "
            "e.g. 2021-03-04T10:00:00+08:00"  # pragma: no mutate - error wording
        ) from error
    # fromisoformat gives a fixed offset or nothing: no tzinfo is a naive value.
    if moment.tzinfo is None:
        raise argparse.ArgumentTypeError(
            f"Instant '{text}' has no UTC offset, so it is ambiguous. Add one: "
            f"'{text}+08:00' for the dataset's wall time, '{text}Z' for UTC"
        )
    return moment.astimezone(UTC)


@dataclass(frozen=True)
class ReplayWindow:
    """Rows with `start <= available_time < end` are replayed. Bounds are kept in UTC."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        if self.start.tzinfo is None or self.end.tzinfo is None:
            raise ValueError(
                f"Window {self.start} to {self.end}: expected aware instants, got a naive one"
            )
        finer = [bound for bound in (self.start, self.end) if bound.microsecond % 1000]
        if finer:
            raise ValueError(
                f"Window bound {finer[0]} is finer than the millisecond, the unit of bronze. "
                "Expected whole milliseconds"  # pragma: no mutate - error wording
            )
        # In UTC, the zone of bronze: Polars refuses to prune row groups on a literal of
        # another zone.
        object.__setattr__(self, "start", self.start.astimezone(UTC))
        object.__setattr__(self, "end", self.end.astimezone(UTC))
        if self.end <= self.start:
            raise ValueError(
                f"Window end {self.end} is not after its start {self.start}. Expected start < end"
            )

    @property
    def start_ms(self) -> int:
        return (self.start - _EPOCH) // MILLISECOND

    @property
    def end_ms(self) -> int:
        return (self.end - _EPOCH) // MILLISECOND

    def days(self) -> list[date]:
        """The day partitions the window overlaps: its end is excluded."""
        return list(iter_days(partition_date(self.start), partition_date(self.end - MILLISECOND)))

    def slices(self, width: timedelta) -> Iterator["ReplayWindow"]:
        """Consecutive sub-windows of `width` from the start, the last one cut at the end."""
        if width <= timedelta(0):
            raise ValueError(f"Slice width {width}: expected a positive duration")
        start = self.start
        while start < self.end:
            end = min(start + width, self.end)
            yield ReplayWindow(start, end)
            start = end
