"""The cases of `just episode-evidence` (`scoring.episode_evidence`): the unlabelled
user-facing episodes and what precedes and follows them.

The owner decided (`.claude/decisions/evaluation.md`, 2026-12-02, "A detection during an
unlabelled user-facing failure is left out of the score") that every episode of the two rules
of `scoring.user_episodes` that the labels do not explain gets an exclusion window, set by hand
from what precedes and follows it, on all ten days. Reading the business KPIs and the
telemetry of the tuning and eval days for this is the owner's grant of that entry; nothing is
scored here. This command writes the evidence and a mechanical first proposal per case; the
windows are set by hand from it and reviewed by the owner before any file is committed.

Offline and label-aware, on the scoring side because only scoring code reads the labels
(`rca-evaluation` rule 2); no component under test reads what it writes.

Definitions, fixed on 2026-12-02 from the normal minutes of the train days (where per-service
`mrt` and `cnt`, and even their system totals against a 3-hour reference, move by a factor of
3 in 10 to 25% of the minutes, while a service's `sr` drops by 10 points in 0.2%):

- A case: the episodes of both rules that share a minute form one case, `strict` when one of
  them is strict. Cases whose wider spans overlap or touch are merged into one.
- Explained: every episode of the case lies inside the union of the labelled detection
  windows. An explained case gets no exclusion and is listed apart.
- The reference of a case: the `REFERENCE` before its scan (which starts `SCAN` before its
  first episode), the minutes of labelled windows and of any episode taken out. With fewer
  than `MIN_REFERENCE_MINUTES` minutes, only the absolute test below applies.
- A minute is off when one service fails the loose rule's per-service test, or one service's
  `sr` is `SR_DROP` points or more under its reference median, or the system's median `mrt`
  or total `cnt` is `LEVEL_FACTOR` times its reference median or a `LEVEL_FACTOR`-th of it
  (`level_ratio`). A minute without any row is never off: silence is not failure.
- The wider span: the case's rule span extended before and after through off minutes, with
  holes of at most `SPAN_MAX_HOLE` minutes, within the scan (`extend`).
- A telemetry series (`TELEMETRY`) is off in a minute when its value is `LEVEL_FACTOR` times
  its reference median or a `LEVEL_FACTOR`-th of it; its span around the rule span is
  extended the same way, holes up to `TELEMETRY_MAX_HOLE` (container metrics are sampled
  every one to two minutes).
- The mechanical proposal (`proposal_of`): from `START_MARGIN` before the wider span to
  `ALLOWANCE` after it, minus every labelled detection window (`exclusion_pieces`).

Reads: the labels of every dataset day (`scoring.labels`); bronze `metric_app` one day at a
time with `DAY_MARGIN` around it; per case, a few container series, log lines and spans over
its reference and scan only, lazily, the projection and the time filter pushed down.
Writes nothing: `scoring.episode_evidence` writes the files.

"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

import polars as pl

from scoring.day_roles import DAY_ROLES
from scoring.detection import WINDOW_AFTER_T0, WINDOW_BEFORE_T0, Incident
from scoring.user_episodes import (
    EVENT,
    LOOSE,
    RULES,
    SERVICE,
    STRICT,
    Episode,
    covered,
    find_episodes,
    service_fails,
    silences,
)
from storage.datasets import BANK_AVAILABLE_TIME
from storage.paths import iter_days, partition_bounds, partition_date, partition_timezone
from storage.s3_client import S3Client
from utils.logging import get_logger

logger = get_logger(__name__)

DAYS = tuple(sorted(DAY_ROLES))
APP = "bronze_bank_metric_app"
CONTAINER = "bronze_bank_metric_container"
LOG = "bronze_bank_log_service"
TRACE = "bronze_bank_trace_span"
# Read around each day: an episode crossing midnight, the reference of one just after it.
DAY_MARGIN = timedelta(hours=3)
SCAN = timedelta(minutes=30)
REFERENCE = timedelta(minutes=30)
MIN_REFERENCE_MINUTES = 10
SR_DROP = 10.0  # percentage points under the service's reference median
LEVEL_FACTOR = 5.0
SPAN_MAX_HOLE = 1
TELEMETRY_MAX_HOLE = 2
# How far from a case a labelled incident is listed with it.
NEIGHBOUR = timedelta(minutes=30)
# A business KPI row's timestamp may mark the start or the end of its minute
# (`docs/bank-dataset.md`): the failure may begin a minute before its first off minute, the
# margin the detection window takes before t0.
START_MARGIN = WINDOW_BEFORE_T0
# The reaction time left to a detector after the system is back: the one the detection window
# leaves it after t0, so an unlabelled failure is not judged on a shorter fuse than a labelled one.
ALLOWANCE = WINDOW_AFTER_T0
_MINUTE = timedelta(minutes=1)
MINUTE = "minute"

Interval = tuple[datetime, datetime]  # [start, end)


@dataclass(frozen=True)
class Rows:
    """The rows of a bronze dataset to read: those `keep` keeps, `columns` beside the event time."""

    dataset: str
    keep: pl.Expr
    columns: tuple[str, ...]


@dataclass(frozen=True)
class Series:
    """One telemetry series: its rows, and its value per minute."""

    name: str
    rows: Rows
    value: pl.Expr


APP_ROWS = Rows(APP, pl.lit(True), (SERVICE, "sr", "mrt", "cnt"))


def _container(name: str, component: pl.Expr, kpi: pl.Expr) -> Series:
    return Series(name, Rows(CONTAINER, component & kpi, ("value",)), pl.col("value").mean())


def _logs(name: str, log_names: Sequence[str]) -> Series:
    return Series(name, Rows(LOG, pl.col("log_name").is_in(list(log_names)), ()), pl.len())


_TOMCAT = pl.col("cmdb_id").str.starts_with("Tomcat")
_MYSQL_KPI = "Mysql-MySQL_3306_"
TELEMETRY: tuple[Series, ...] = (
    _container(
        "tomcat_busy_threads",
        _TOMCAT,
        pl.col("kpi_name").str.ends_with("CurrentThreadsBusyThreadInfo"),
    ),
    *(
        _container(
            f"{component.lower()}_{label}",
            pl.col("cmdb_id") == component,
            pl.col("kpi_name") == f"{_MYSQL_KPI}{kpi}",
        )
        for component in ("Mysql01", "Mysql02")
        for label, kpi in (
            ("threads_running", "ThreadsRunning"),
            ("row_lock_time", "Innodb Row Lock Time"),
        )
    ),
    _logs("access_log_lines", ("apache_access_log", "localhost_access_log")),
    _logs("tomcat_service_log_lines", ("catalina", "localhost")),
    _logs("mysql_log_lines", ("error", "slow")),
    Series("spans", Rows(TRACE, pl.lit(True), ()), pl.len()),
    Series(
        "span_p90_ms", Rows(TRACE, pl.lit(True), ("duration",)), pl.col("duration").quantile(0.9)
    ),
)


@dataclass(frozen=True)
class Level:
    """The reference of a case: per-service `sr` medians, the system's `mrt` and `cnt`."""

    services: pl.DataFrame  # `tc`, `sr_reference`
    mrt: float | None
    cnt: float | None
    minutes: int  # reference minutes with a row


@dataclass(frozen=True)
class KpiEvidence:
    episodes: tuple[Episode, ...]
    scan: Interval
    level: Level
    minutes: pl.DataFrame  # one row per minute of the scan (`minute_evidence`)
    span: Interval  # the wider span

    @property
    def start(self) -> datetime:
        return min(episode.start for episode in self.episodes)

    @property
    def end(self) -> datetime:
        return max(episode.end for episode in self.episodes)

    @property
    def category(self) -> str:
        strict = any(episode.rule == STRICT.name for episode in self.episodes)
        return STRICT.name if strict else LOOSE.name

    def rule_bounds(self, rule: str) -> Interval | None:
        mine = [episode for episode in self.episodes if episode.rule == rule]
        if not mine:
            return None
        return min(e.start for e in mine), max(e.end for e in mine)


@dataclass(frozen=True)
class Case:
    day: date
    kpi: KpiEvidence
    explained: bool
    telemetry: pl.DataFrame  # `minute` and one column per series of `TELEMETRY`
    telemetry_spans: list[dict]
    neighbours: list[dict]
    proposal: Interval
    pieces: list[Interval]  # the proposal minus the labelled detection windows

    @property
    def name(self) -> str:
        return case_name(self.kpi.start)


def case_name(start: datetime) -> str:
    """`2021-03-04-1010`: the UTC+8 day and minute of the case's first episode."""
    return start.astimezone(partition_timezone()).strftime("%Y-%m-%d-%H%M")


def owner_day(moment: datetime) -> date | None:
    """The dataset day that reports an episode starting at `moment`: its own day, or the next
    one when its own is not a dataset day (03-09's rows begin at 23:59 on 03-08)."""
    day = partition_date(moment)
    if day in DAY_ROLES:
        return day
    following = day + timedelta(days=1)
    return following if following in DAY_ROLES else None


def read_rows(s3: S3Client, rows: Rows, window: Interval) -> pl.DataFrame:
    """The `rows` available in `window`, from the dataset days' partitions it reaches, one at a
    time, lazily. A missing partition of a dataset day raises
    `MissingPartitionError`; a day outside the dataset has none and is skipped."""
    start, end = (_utc(moment) for moment in window)
    reached = iter_days(partition_date(start), partition_date(end - timedelta(milliseconds=1)))
    days = [day for day in reached if day in DAY_ROLES]
    keys = s3.partition_keys(rows.dataset, days)
    available = pl.col(BANK_AVAILABLE_TIME)
    frames = [
        s3.scan_parquet(keys[day], dataset=rows.dataset)
        .filter(available >= start, available < end)
        .filter(rows.keep)
        .select(EVENT, *rows.columns)
        .collect()
        for day in days
        if keys[day]
    ]
    if not frames:
        return pl.DataFrame(schema={EVENT: pl.Datetime("ms", "UTC")})
    return pl.concat(frames)


def group_overlapping(episodes: Sequence[Episode]) -> list[tuple[Episode, ...]]:
    """The episodes, in time order, grouped when they share a minute."""
    groups: list[list[Episode]] = []
    for episode in sorted(episodes, key=lambda e: (e.start, e.end, e.rule)):
        if groups and episode.start < max(e.end for e in groups[-1]):
            groups[-1].append(episode)
        else:
            groups.append([episode])
    return [tuple(group) for group in groups]


def extend(off: Sequence[datetime], core: Interval, max_hole: int, scan: Interval) -> Interval:
    """`core` extended before and after through the minutes of `off`, with holes of at most
    `max_hole` minutes, never beyond `scan`."""
    step = _MINUTE * (max_hole + 1)
    start, end = core
    for minute in sorted((m for m in off if scan[0] <= m < start), reverse=True):
        if start - minute > step:
            break
        start = minute
    for minute in sorted(m for m in off if end <= m < scan[1]):
        if minute - (end - _MINUTE) > step:
            break
        end = minute + _MINUTE
    return start, end


def _minute(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.with_columns(pl.col(EVENT).dt.truncate("1m").alias(MINUTE))


def _utc(moment: datetime) -> datetime:
    """Polars compares instants of one time zone only: the frames are in UTC."""
    return moment.astimezone(UTC)


def within(interval: Interval) -> pl.Expr:
    """True for the rows whose `minute` is in `interval`, `[start, end)`."""
    return pl.col(MINUTE).is_between(_utc(interval[0]), _utc(interval[1]), closed="left")


def _outside(quiet: Sequence[Interval]) -> pl.Expr:
    if not quiet:
        return pl.lit(True)
    inside = [pl.col(MINUTE).is_between(_utc(lo), _utc(hi)) for lo, hi in quiet]
    return ~pl.any_horizontal(inside)


def per_minute(app: pl.DataFrame) -> pl.DataFrame:
    """The system per minute: services with a row, total `cnt`, `sr` and `mrt`, and how many
    services fail under each rule's per-service test."""
    return (
        _minute(app)
        .group_by(MINUTE)
        .agg(
            pl.col(SERVICE).n_unique().alias("services"),
            pl.col("cnt").sum(),
            pl.col("sr").min().alias("sr_min"),
            pl.col("sr").median().alias("sr_median"),
            pl.col("mrt").median().alias("mrt_median"),
            pl.col("mrt").max().alias("mrt_max"),
            service_fails(STRICT).sum().alias("strict_failing"),
            service_fails(LOOSE).sum().alias("loose_failing"),
        )
        .sort(MINUTE)
    )


def reference_level(app: pl.DataFrame, reference: Interval, quiet: Sequence[Interval]) -> Level:
    """The level of `reference`, its minutes in `quiet` taken out."""
    rows = _minute(app).filter(within(reference), _outside(quiet))
    system = per_minute(rows)
    if system.height < MIN_REFERENCE_MINUTES:
        empty = pl.DataFrame(schema={SERVICE: pl.String, "sr_reference": pl.Float64})
        return Level(empty, None, None, system.height)
    services = rows.group_by(SERVICE).agg(pl.col("sr").median().alias("sr_reference"))
    mrt, cnt = system.select(pl.col("mrt_median").median(), pl.col("cnt").median()).row(0)
    return Level(services, float(mrt), float(cnt), system.height)


def level_ratio(value: pl.Expr, reference: float | None) -> pl.Expr:
    """`(value + 1) / (reference + 1)`, null without a reference: a count of 0 has a ratio."""
    if reference is None:
        return pl.lit(None, dtype=pl.Float64)
    return (value.cast(pl.Float64) + 1.0) / (reference + 1.0)


def off_level(ratio: pl.Expr) -> pl.Expr:
    return (ratio >= LEVEL_FACTOR) | (ratio <= 1.0 / LEVEL_FACTOR)


def minute_grid(interval: Interval) -> pl.DataFrame:
    start, end = (_utc(moment) for moment in interval)
    grid = pl.datetime_range(
        start, end - _MINUTE, "1m", time_unit="ms", time_zone="UTC", eager=True
    )
    return pl.DataFrame({MINUTE: grid})


def minute_evidence(app: pl.DataFrame, scan: Interval, level: Level) -> pl.DataFrame:
    """One row per minute of `scan`: `per_minute`, the services `SR_DROP` under their reference,
    the `mrt` and `cnt` ratios to the reference, and whether the minute is off."""
    rows = _minute(app).filter(within(scan))
    drops = (
        rows.join(level.services, on=SERVICE, how="inner", validate="m:1")
        .group_by(MINUTE)
        .agg((pl.col("sr") <= pl.col("sr_reference") - SR_DROP).sum().alias("sr_drop_services"))
    )
    minutes = (
        minute_grid(scan)
        .join(per_minute(rows), on=MINUTE, how="left", validate="1:1")
        .join(drops, on=MINUTE, how="left", validate="1:1")
        .with_columns(
            pl.col("services").fill_null(0),
            mrt_ratio=level_ratio(pl.col("mrt_median"), level.mrt),
            cnt_ratio=level_ratio(pl.col("cnt"), level.cnt),
        )
    )
    off = (
        (pl.col("loose_failing") > 0)
        | (pl.col("sr_drop_services") > 0)
        | off_level(pl.col("mrt_ratio"))
        | off_level(pl.col("cnt_ratio"))
    )
    return minutes.with_columns(off.fill_null(False).alias("off"))


@dataclass(frozen=True)
class Context:
    """What every case of a day is read against."""

    app: pl.DataFrame  # the day's business KPI rows, with `DAY_MARGIN`
    quiet: tuple[Interval, ...]  # labelled detection windows and every episode, out of references


def kpi_evidence(episodes: Sequence[Episode], context: Context) -> KpiEvidence:
    """The minutes around `episodes` and their wider span."""
    start = min(episode.start for episode in episodes)
    end = max(episode.end for episode in episodes)
    scan = (start - SCAN, end + SCAN)
    level = reference_level(context.app, (scan[0] - REFERENCE, scan[0]), context.quiet)
    minutes = minute_evidence(context.app, scan, level)
    off = minutes.filter(pl.col("off"))[MINUTE].to_list()
    span = extend(off, (start, end), SPAN_MAX_HOLE, scan)
    return KpiEvidence(tuple(episodes), scan, level, minutes, span)


def build_cases(episodes: Sequence[Episode], context: Context) -> list[KpiEvidence]:
    """The cases of `episodes`: grouped when they share a minute, then merged while the wider
    spans of two neighbours overlap or touch."""
    merged: list[KpiEvidence] = []
    for group in group_overlapping(episodes):
        current = kpi_evidence(group, context)
        while merged and merged[-1].span[1] >= current.span[0]:
            previous = merged.pop()
            current = kpi_evidence(previous.episodes + current.episodes, context)
        merged.append(current)
    return merged


def proposal_of(span: Interval) -> Interval:
    """The mechanical exclusion of a wider span: `START_MARGIN` before it, `ALLOWANCE` after."""
    return span[0] - START_MARGIN, span[1] + ALLOWANCE


def is_explained(episodes: Sequence[Episode], incidents: Sequence[Incident]) -> bool:
    """True when every episode lies inside the union of the labelled detection windows."""
    windows = [(i.window_start, i.window_end) for i in incidents]
    return all(covered((e.start, e.end), windows) == e.end - e.start for e in episodes)


def exclusion_pieces(proposal: Interval, incidents: Sequence[Incident]) -> list[Interval]:
    """`proposal` minus every labelled detection window: the labelled window wins."""
    pieces = [proposal]
    for incident in sorted(incidents):
        lo, hi = incident.window_start, incident.window_end
        cut = []
        for start, end in pieces:
            if hi < start or lo >= end:
                cut.append((start, end))
                continue
            if start < lo:
                cut.append((start, lo))
            if hi < end:
                cut.append((hi, end))
        pieces = cut
    return [piece for piece in pieces if piece[1] > piece[0]]


def _overlap(window: tuple[datetime, datetime], interval: Interval) -> Interval | None:
    start, end = max(window[0], interval[0]), min(window[1], interval[1])
    return (start, end) if start < end else None


def neighbours(evidence: KpiEvidence, incidents: Sequence[Incident]) -> list[dict]:
    """The incidents whose detection window comes within `NEIGHBOUR` of the wider span, with
    the exact overlap of their window with the rule span and the wider span."""
    reach = (evidence.span[0] - NEIGHBOUR, evidence.span[1] + NEIGHBOUR)
    rows = []
    for incident in sorted(incidents):
        window = (incident.window_start, incident.window_end)
        if window[0] >= reach[1] or window[1] < reach[0]:
            continue
        rows.append(
            {
                "incident": incident,
                "rule_overlap": _overlap(window, (evidence.start, evidence.end)),
                "span_overlap": _overlap(window, evidence.span),
                "gap_before_min": (evidence.span[0] - window[1]) / _MINUTE,
                "gap_after_min": (window[0] - evidence.span[1]) / _MINUTE,
            }
        )
    return rows


def series_minutes(s3: S3Client, series: Series, window: Interval) -> pl.DataFrame:
    """`minute` and the series' value per minute of event time, over `window`."""
    rows = read_rows(s3, series.rows, window)
    if rows.is_empty():
        return pl.DataFrame(schema={MINUTE: pl.Datetime("ms", "UTC"), series.name: pl.Float64})
    return (
        _minute(rows)
        .filter(within(window))
        .group_by(MINUTE)
        .agg(series.value.cast(pl.Float64).alias(series.name))
    )


def telemetry_span(
    values: pl.DataFrame, series: str, evidence: KpiEvidence, quiet: Sequence[Interval]
) -> dict:
    """The series' reference median and the share of its reference minutes that are off (its
    noise), its off minutes before, inside and after the wider span, and its own span: the rule
    span extended through its off minutes. Onset and recovery are None when no off minute lies
    in that span."""
    reference = (evidence.scan[0] - REFERENCE, evidence.scan[0])
    base = values.filter(within(reference), _outside(quiet), pl.col(series).is_not_null())
    median = base.select(pl.col(series).median()).item() if base.height else None
    ratio = level_ratio(pl.col(series), median)
    noise = base.select(off_level(ratio).mean()).item() if base.height else None
    scan = values.filter(within(evidence.scan)).with_columns(off_level(ratio).alias("off"))
    off = scan.filter(pl.col("off"))[MINUTE].to_list()
    start, end = extend(off, (evidence.start, evidence.end), TELEMETRY_MAX_HOLE, evidence.scan)
    connected = any(start <= minute < end for minute in off)
    lo, hi = evidence.span
    return {
        "series": series,
        "reference_median": median,
        "reference_off_share": noise,
        "off_before": sum(1 for minute in off if minute < lo),
        "off_inside": sum(1 for minute in off if lo <= minute < hi),
        "off_after": sum(1 for minute in off if minute >= hi),
        "onset": start if connected else None,
        "recovery": end if connected else None,
        "lead_min": (lo - start) / _MINUTE if connected else None,
        "lag_min": (end - hi) / _MINUTE if connected else None,
    }


def telemetry_evidence(
    s3: S3Client, evidence: KpiEvidence, quiet: Sequence[Interval]
) -> tuple[pl.DataFrame, list[dict]]:
    """Every series of `TELEMETRY` per minute over the case's reference and scan, and its span."""
    window = (evidence.scan[0] - REFERENCE, evidence.scan[1])
    values = minute_grid(window)
    for series in TELEMETRY:
        frame = series_minutes(s3, series, window)
        values = values.join(frame, on=MINUTE, how="left", validate="1:1")
    spans = [telemetry_span(values, series.name, evidence, quiet) for series in TELEMETRY]
    return values, spans


def episodes_of(app: pl.DataFrame) -> list[Episode]:
    return [episode for rule in RULES for episode in find_episodes(app, rule)]


def day_cases(
    s3: S3Client, day: date, incidents: Sequence[Incident]
) -> tuple[list[Case], list[Interval]]:
    """The cases of `day` and its silences."""
    lo, hi = partition_bounds(day)
    app = read_rows(s3, APP_ROWS, (lo - DAY_MARGIN, hi + DAY_MARGIN))
    every = episodes_of(app)
    windows = [(i.window_start, i.window_end) for i in incidents]
    context = Context(app, (*windows, *((e.start, e.end) for e in every)))
    mine = [episode for episode in every if owner_day(episode.start) == day]
    cases = []
    for evidence in build_cases(mine, context):
        values, spans = telemetry_evidence(s3, evidence, context.quiet)
        proposal = proposal_of(evidence.span)
        cases.append(
            Case(
                day=day,
                kpi=evidence,
                explained=is_explained(evidence.episodes, incidents),
                telemetry=values,
                telemetry_spans=spans,
                neighbours=neighbours(evidence, incidents),
                proposal=proposal,
                pieces=exclusion_pieces(proposal, incidents),
            )
        )
    logger.info("%s: %d episode(s), %d case(s)", day, len(mine), len(cases))
    quiet_day = [(start, end) for start, end in silences(app) if owner_day(start) == day]
    return cases, quiet_day
