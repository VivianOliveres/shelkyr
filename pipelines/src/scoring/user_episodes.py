"""Episodes where the system is clearly failing for its users, read on the business KPIs
(`metric_app`) of the train days: the second measurement of `scoring.train_profile`.

Offline and label-aware, like `scoring.visibility`: it describes, it decides nothing.

The definitions, fixed before any episode was listed (2026-12-02):

- A service fails in a minute (the minute of its row's event time) when its success rate
  `sr` is below `EpisodeRule.sr_below` percent or its mean response time `mrt` is at least
  `EpisodeRule.mrt_at_least` ms (60,000 ms is the value the timeouts of the dataset show).
- A minute qualifies when at least `min_services` services fail in it. A minute without a
  row of a service is not a failure of that service: a minute without any row is silence,
  never a failure, and is reported apart (`silences`).
- An episode is a run of qualifying minutes with holes of at most `max_hole` minutes
  (a flicker does not split one failure in two), kept when it holds at least `min_minutes`
  qualifying minutes. It starts at its first qualifying minute and ends at the end of its
  last one.
- `STRICT` and `LOOSE` are listed side by side, neither chosen.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

import polars as pl

from scoring.detection import Incident

_MINUTE = timedelta(minutes=1)
SILENCE_MIN = timedelta(minutes=5)
# The traffic an episode is compared with: this long on each side of it.
SURROUNDING = timedelta(minutes=30)

# The columns of the business KPI frame read here (bronze `metric_app`).
EVENT, SERVICE = "event_time", "tc"


@dataclass(frozen=True)
class EpisodeRule:
    name: str
    sr_below: float  # percent
    mrt_at_least: float  # ms
    min_services: int  # of the 11 services, in the same minute
    min_minutes: int  # qualifying minutes in an episode
    max_hole: int = 2  # non-qualifying minutes allowed between two qualifying ones


STRICT = EpisodeRule("strict", sr_below=50.0, mrt_at_least=30_000.0, min_services=6, min_minutes=5)
LOOSE = EpisodeRule("loose", sr_below=90.0, mrt_at_least=10_000.0, min_services=3, min_minutes=3)
RULES = (STRICT, LOOSE)


@dataclass(frozen=True)
class Episode:
    rule: str
    start: datetime
    end: datetime  # excluded: the end of the last qualifying minute
    qualifying_minutes: int
    max_services: int  # the most services failing in one minute
    services: int  # the services failing in at least one qualifying minute
    worst_sr: float  # over every row of the episode
    max_mrt: float
    requests: int  # `cnt` summed over every row of the episode
    expected_requests: float | None  # the surrounding traffic per minute x the duration

    @property
    def minutes(self) -> float:
        return (self.end - self.start) / _MINUTE

    @property
    def request_ratio(self) -> float | None:
        if not self.expected_requests:
            return None
        return self.requests / self.expected_requests


def _with_minute(app: pl.DataFrame) -> pl.DataFrame:
    return app.with_columns(pl.col(EVENT).dt.truncate("1m").alias("minute"))


def service_fails(rule: EpisodeRule) -> pl.Expr:
    """True for a row whose service fails under `rule`."""
    return (pl.col("sr") < rule.sr_below) | (pl.col("mrt") >= rule.mrt_at_least)


def qualifying_minutes(app: pl.DataFrame, rule: EpisodeRule) -> pl.DataFrame:
    """`minute` and `failing` (the count of failing services) for every qualifying minute."""
    return (
        _with_minute(app)
        .filter(service_fails(rule))
        .group_by("minute")
        .agg(pl.col(SERVICE).n_unique().alias("failing"))
        .filter(pl.col("failing") >= rule.min_services)
        .sort("minute")
    )


def _expected_requests(rows: pl.DataFrame, start: datetime, end: datetime) -> float | None:
    around = rows.filter(
        pl.col("minute").is_between(start - SURROUNDING, start, closed="left")
        | pl.col("minute").is_between(end, end + SURROUNDING, closed="left")
    )
    if around.is_empty():
        return None
    per_minute = around.group_by("minute").agg(pl.col("cnt").sum()).select(pl.col("cnt").mean())
    return float(per_minute.item()) * ((end - start) / _MINUTE)


def _episode(rows: pl.DataFrame, run: pl.DataFrame, rule: EpisodeRule) -> Episode:
    bounds = run.select(
        pl.col("minute").min().alias("start"), pl.col("minute").max(), pl.col("failing").max()
    )
    start, last, most = bounds.row(0)
    end = last + _MINUTE
    inside = rows.filter(pl.col("minute").is_between(start, end, closed="left"))
    failing = inside.filter(service_fails(rule), pl.col("minute").is_in(run["minute"].implode()))
    worst_sr, max_mrt, requests = inside.select(
        pl.col("sr").min(), pl.col("mrt").max(), pl.col("cnt").sum()
    ).row(0)
    return Episode(
        rule=rule.name,
        start=start,
        end=end,
        qualifying_minutes=run.height,
        max_services=most,
        services=failing[SERVICE].n_unique(),
        worst_sr=worst_sr,
        max_mrt=max_mrt,
        requests=requests,
        expected_requests=_expected_requests(rows, start, end),
    )


def find_episodes(app: pl.DataFrame, rule: EpisodeRule) -> list[Episode]:
    """Every episode of `app` (business KPI rows: `event_time`, `tc`, `sr`, `mrt`, `cnt`)
    under `rule`, in time order."""
    minutes = qualifying_minutes(app, rule)
    if minutes.is_empty():
        return []
    longest_step = _MINUTE * (rule.max_hole + 1)
    runs = minutes.with_columns(
        (pl.col("minute").diff() > longest_step).fill_null(False).cum_sum().alias("run")
    )
    rows = _with_minute(app)
    episodes = [
        _episode(rows, run, rule)
        for run in runs.partition_by("run", maintain_order=True)
        if run.height >= rule.min_minutes
    ]
    return sorted(episodes, key=lambda episode: episode.start)


def silences(app: pl.DataFrame) -> list[tuple[datetime, datetime]]:
    """The runs of at least `SILENCE_MIN` minutes without a row of any service, between the
    first and the last minute of `app`, as `[start, end)`."""
    present = _with_minute(app)["minute"].unique().sort().to_list()
    return [
        (before + _MINUTE, after)
        for before, after in zip(present, present[1:], strict=False)
        if after - before - _MINUTE >= SILENCE_MIN
    ]


def overlapping_incidents(
    start: datetime, end: datetime, incidents: Sequence[Incident]
) -> list[Incident]:
    """The incidents whose detection window shares an instant with `[start, end)`."""
    return [i for i in incidents if i.window_start < end and i.window_end >= start]


def nearest_incidents(
    start: datetime, end: datetime, incidents: Sequence[Incident]
) -> tuple[Incident | None, Incident | None]:
    """The latest incident with t0 before `start`, and the earliest with t0 at or after `end`."""
    before = [i for i in incidents if i.t0 < start]
    after = [i for i in incidents if i.t0 >= end]
    return (
        max(before, key=lambda i: i.t0, default=None),
        min(after, key=lambda i: i.t0, default=None),
    )


def covered(
    day: tuple[datetime, datetime], intervals: Sequence[tuple[datetime, datetime]]
) -> timedelta:
    """How much of `day` (`[start, end)`) the union of `intervals` covers."""
    day_start, day_end = day
    clipped = sorted(
        (max(lo, day_start), min(hi, day_end))
        for lo, hi in intervals
        if lo < day_end and hi > day_start
    )
    total = timedelta(0)
    current: tuple[datetime, datetime] | None = None
    for lo, hi in clipped:
        if current is not None and lo <= current[1]:
            current = (current[0], max(current[1], hi))
            continue
        if current is not None:
            total += current[1] - current[0]
        current = (lo, hi)
    if current is not None:
        total += current[1] - current[0]
    return total
