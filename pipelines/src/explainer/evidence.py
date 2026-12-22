"""The evidence pack of the LLM explainer (`.claude/decisions/architecture.md`, 2026-12-22, "The
LLM explainer is one call over evidence that code selects..."): what code selects and writes
from the `Telemetry` of one trigger, deterministic, a bounded number of lines, each with an id.

`build_pack(telemetry, trigger_time, calibration)` reads what the rules explainer reads, the rows
of `[T - LOOKBACK, R]`, and nothing else. It knows no server and no prompt.

- `FAMILIES`: per component, its families with a calibrated `p` (`explainer.calibration`), the
  most unusual first, with how far over the highest 1% of the quiet periods the score is. From
  `evidence-v2` on, the families over `ORDINARY_P` are only named, after "not unusual:".
- `SERIES`: the `MAX_SERIES` most unusual series, at most `MAX_SERIES_PER_FAMILY` of one family
  of one component, minute by minute. Unusual is against the QUIET PERIODS of the train days,
  not the last hour. The calibration holds its controls per family, not per series: a series
  is judged against its family's, so the first series shown of a family is the one that made
  its score, and a series whose ordinary swings its family's controls know (one CPU core) has
  a high p and stays out. Its usual range is its 5th to 95th percentile over the hour before
  the trigger's lead.
- `CALLS`: per component whose inbound calls the traces measure, the calls slowed by at least
  `SLOWED_BY_MS` over the median of that hour, per minute: how many, and the spread of their
  gaps (the caller's time minus the callee's).
- `LOGS`: the `MAX_TEMPLATES` log templates whose number of lines after the trigger's lead is
  the furthest from that hour's rate, minute by minute.

**Times** are minutes relative to the trigger: minute m runs from m to m + 1 minutes after it.
A KPI's reading stands in the minute it was read in. A series counted from the logs or the traces
has one point per minute of the CLOCK, known at its end: it stands in the minute it covers, the
one that holds its middle when the trigger is not on a whole minute (`_with_minute`). Calls and
log templates are counted in whole minutes only: the one the read limit starts is not shown.
No date, no time of day and no identifier of the trigger is written: in a log line every digit
but the class of an HTTP status is masked, and so are the names of months and days; in the name
of a metric, numbers of three digits or more (ports). `require_no_date` checks it on what is sent.

**What is left out is said**: a section whose bound was reached, or that could not be measured,
has a note (`Pack.notes`).

**A component is a field, never a word of a text**, so that `Pack.renamed` can exchange the names
over a whole pack: the check that the answers follow the data (`swapped_components`).
"""

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from enum import StrEnum

import polars as pl

from explainer.calibration import (
    MIN_REFERENCE_POINTS,
    REFERENCE_SPAN,
    TRIGGER_LEAD,
    Calibration,
    series_scores,
    wait_seconds,
    window_scores,
)
from explainer.families import family_points
from explainer.telemetry import TIME, Telemetry, instant
from ml.rule_features import MINUTE, RULE_BY_NAME, inbound_call_gaps
from scoring.root_cause import COMPONENTS


class EvidenceVersion(StrEnum):
    """Of what `build_pack` selects and how it writes it: a change of either is a new version (a
    test pins the text of an invented pack in each), and a prompt names the one it reads."""

    V1 = "evidence-v1"
    # Names the ordinary families without their p: nine in ten of those written, and a p of 1
    # was read as its opposite, "an unusual OutOfMemoryError log", on several train triggers.
    V2 = "evidence-v2"


# Over this p a family is ordinary: one quiet period in ten moves as much. A convention, not fitted.
ORDINARY_P = 0.10
FIRST_MINUTE = -15  # the first minute shown; a candidate starts no earlier
MAX_SERIES = 30
MAX_SERIES_PER_FAMILY = 3
MAX_TEMPLATES = 16
MAX_LINES = 100  # of a whole pack, a reviewer's lines included
TEMPLATE_CHARS = 160
USUAL_QUANTILES = (0.05, 0.95)
# A hop of the local network takes about 1 ms: a tenth of a second is not its ordinary delay.
SLOWED_BY_MS = 100.0
GAPS_LISTED = 5  # the slowed gaps of one minute written one by one, up to this many
# A template is shown when its count is this many standard deviations from the usual rate's.
CHANGED_BY = 3.0
MAX_EXCESS_SHOWN = 100.0
NOT_MEASURED = f"not measured: under {MIN_REFERENCE_POINTS} minutes read before the alert"


class Section(StrEnum):
    FAMILIES = "families"
    SERIES = "series"
    CALLS = "slowed inbound calls"
    LOGS = "log templates"
    RULES = "detector rules"  # a reviewer's only
    PROPOSALS = "proposals"  # a reviewer's only


class EvidenceTooLargeError(ValueError):
    """A pack of more than `MAX_LINES` lines: refused, never cut."""


class DateInPromptError(ValueError):
    """A date or a time of day in a text to send: a model could place the incident by it."""


@dataclass(frozen=True)
class Line:
    line_id: str  # `E<rank in the pack, from 1>`
    section: Section
    component: str
    text: str

    def render(self) -> str:
        return f"{self.line_id} {self.component}: {self.text}"


@dataclass(frozen=True)
class Pack:
    lines: tuple[Line, ...]
    last_minute: int  # the minute the read limit falls in, or starts
    notes: tuple[tuple[Section, str], ...] = ()  # what a section leaves out, or why it is empty

    @property
    def component_of(self) -> dict[str, str]:
        """The component of each line, by line id."""
        return {line.line_id: line.component for line in self.lines}

    def with_lines(self, added: Iterable[tuple[Section, str, str]]) -> "Pack":
        """The pack with (section, component, text) lines after its own. Raises
        `EvidenceTooLargeError` for more than `MAX_LINES` lines in all."""
        first = len(self.lines) + 1
        lines = [Line(f"E{rank}", *of) for rank, of in enumerate(added, start=first)]
        whole = (*self.lines, *lines)
        if len(whole) > MAX_LINES:
            raise EvidenceTooLargeError(
                f"{len(whole)} evidence lines. Expected at most {MAX_LINES}: a pack is never cut"
            )
        return replace(self, lines=whole)

    def renamed(self, names: Mapping[str, str]) -> "Pack":
        """The pack with each component under another name. Raises `ValueError` when a text
        names a component: it would keep the old one."""
        for line in self.lines:
            if named := [component for component in COMPONENTS if component in line.text]:
                raise ValueError(
                    f"Line {line.line_id} names {named} in its text. Expected a component in "
                    "the line's own field only"
                )
        lines = [replace(line, component=names[line.component]) for line in self.lines]
        return replace(self, lines=tuple(lines))


def build_pack(
    telemetry: Telemetry,
    trigger_time: datetime,
    calibration: Calibration,
    version: EvidenceVersion,
) -> Pack:
    """The pack of a trigger from `telemetry`, read up to its end, the read limit (the module
    docstring). Raises `ValueError` for a wait `calibration` was not fitted at."""
    wait_s = wait_seconds(trigger_time, telemetry.end)
    points = family_points(telemetry, calibration.counters)
    families = calibration.judge(window_scores(points, trigger_time, telemetry.end), wait_s)
    series = calibration.judge(series_scores(points, trigger_time, telemetry.end), wait_s)
    chosen = _chosen(series)
    timed = _with_minute(points, telemetry.container, trigger_time)
    log_lines, changed = _log_lines(telemetry, trigger_time)
    notes = []
    if chosen.height < series.height:
        shown = f"the {chosen.height} most unusual of {series.height} series"
        notes.append(
            (Section.SERIES, f"{shown}, at most {MAX_SERIES_PER_FAMILY} per kind and component")
        )
    if _reference_minutes(telemetry, trigger_time) < MIN_REFERENCE_POINTS:
        notes += [(section, NOT_MEASURED) for section in (Section.CALLS, Section.LOGS)]
    elif len(log_lines) < changed:
        notes.append((Section.LOGS, f"the {len(log_lines)} that changed most, of {changed}"))
    return Pack((), minutes_after(trigger_time, telemetry.end), tuple(notes)).with_lines(
        [
            *_family_lines(families, version),
            *_series_lines(chosen, timed, trigger_time, calibration.counters),
            *_call_lines(telemetry, trigger_time),
            *log_lines,
        ]
    )


def minutes_after(trigger_time: datetime, moment: datetime) -> int:
    """The minute of `moment`: 0 from the trigger to 60 s after it, -1 the 60 s before."""
    return (moment - trigger_time) // MINUTE


def _minute(trigger_time: datetime, at: pl.Expr | None = None) -> pl.Expr:
    """`minutes_after` of `at`, by default the column of that name."""
    elapsed = ((pl.col("at") if at is None else at) - instant(trigger_time)).dt.total_milliseconds()
    return elapsed.floordiv(60_000).cast(pl.Int64).alias("minute")


def _with_minute(
    points: pl.DataFrame, container: pl.DataFrame, trigger_time: datetime
) -> pl.DataFrame:
    """`points` (`explainer.families`) with the `minute` each stands for. A KPI of `container`
    is a reading at its time. Any other series counts a minute of the clock, and its point is
    stamped at the end of it: its middle says which minute relative to the trigger shares the
    most with it, all of it when the trigger is on a whole minute."""
    at = pl.col("at")
    is_kpi = pl.col("series").is_in(container["kpi_name"].unique().to_list())
    stands_at = pl.when(is_kpi).then(at).otherwise(at - MINUTE / 2)
    return points.with_columns(_minute(trigger_time, stands_at))


def _reference_minutes(telemetry: Telemetry, trigger_time: datetime) -> float:
    """The minutes of the reference hour that `telemetry` was read over."""
    start = max(trigger_time - REFERENCE_SPAN, telemetry.start)
    return (trigger_time - TRIGGER_LEAD - start) / MINUTE


def _in_reference(trigger_time: datetime) -> pl.Expr:
    """`at` in the hour the calibration's scores take as the reference."""
    start, end = trigger_time - REFERENCE_SPAN, trigger_time - TRIGGER_LEAD
    return pl.col("at").is_between(instant(start), instant(end), closed="both")


# --- How unusual each family is -----------------------------------------------------------


def _family_lines(judged: pl.DataFrame, version: EvidenceVersion) -> list[tuple[Section, str, str]]:
    """One line per component with a family, the component of the rarest family first."""
    write = _every_family if version is EvidenceVersion.V1 else _unusual_families
    order = judged.sort(
        "p", "excess", "component", "family", descending=[False, True, False, False]
    )
    lines = []
    for (component,), own in order.group_by(["component"], maintain_order=True):
        families = list(own.select("family", "p", "excess").iter_rows())
        lines.append((Section.FAMILIES, str(component), write(families)))
    return lines


def _every_family(families: Sequence[tuple[str, float, float]]) -> str:
    """The (family, p, excess) of a component, each with its p."""
    return ", ".join(f"{family} {_unusual(p, excess)}" for family, p, excess in families)


def _unusual_families(families: Sequence[tuple[str, float, float]]) -> str:
    """The same, the ordinary ones only named, by name: their order would give their p away."""
    unusual = [of for of in families if of[1] <= ORDINARY_P]
    ordinary = sorted(family for family, p, _ in families if p > ORDINARY_P)
    named = [f"not unusual: {', '.join(ordinary)}"] if ordinary else []
    return "; ".join([_every_family(unusual), *named] if unusual else named)


def _unusual(p: float, excess: float) -> str:
    """The p, and over 1 the excess: the score over the quiet periods' 99th percentile."""
    if excess <= 1:
        return f"p={p:.3f}"
    shown = f"x{excess:.1f}" if excess <= MAX_EXCESS_SHOWN else f"x>{MAX_EXCESS_SHOWN:.0f}"
    return f"p={p:.3f} {shown}"


# --- The most unusual series, minute by minute ----------------------------------------------

# What a series measures, by the first needle its name contains: known from the names and the
# value ranges of the train days (scratch `llm-v1/units.py`, 2026-12-22). No entry: not known.
UNITS: tuple[tuple[str, str], ...] = (
    ("SingleCpuUtil", "% of one core used"),
    ("SingleCpuidle", "% of one core idle"),
    ("CPUCpuUtil", "% of CPU used"),
    ("CPUidleutil", "% of CPU idle"),
    ("CPUSysTime", "% of CPU, system"),
    ("CPUUserTime", "% of CPU, user"),
    ("JVM_CPULoad", "% of CPU used by the JVM"),
    ("CPU_CPULoad", "load average"),
    ("FSCapacity", "% of the filesystem used"),
    ("FSInodeUsedPercent", "% of the inodes used"),
    ("FSAvailableSpace", "MB free"),
    ("FSUsedSpace", "MB used"),
    ("DSKReadWrite", "disk read plus write"),
    ("NoCacheMemPerc", "% of memory used, cache left out"),
    ("MEMUsedMemPerc", "% of memory used, cache included"),
    ("MEMFreeMem", "MB free"),
    ("CacheMem", "MB of cache"),
    ("UserMem", "MB used"),
    ("SwapUsedPercent", "% of swap used"),
    ("NoHeapMemoryUsed", "bytes, JVM memory outside the heap"),
    ("HeapMemoryUsed", "bytes of heap used"),
    ("HeapMemoryUsage", "% of heap used"),
    ("JVMFreeMemory", "bytes of heap free"),
    ("JVMUsedMemory", "bytes of heap used"),
    ("JVMTotalMemory", "bytes of heap"),
    ("JVMMemoryUsedPercent", "% of heap used"),
    ("JVM_Uptime", "seconds since the JVM started"),
    ("NETPackets", "packets/s"),
    ("TotalTcpConnNum", "TCP connections"),
    ("inbound_gap", "ms, mean over the inbound calls of the caller's time minus the callee's"),
    ("tier_share", "share of its tier's calls, 0 to 1"),
    ("access_log_share", "share of its tier's access-log lines, 0 to 1"),
    ("_non2xx", "error responses/min"),
    ("gc_heap_after_k", "kB of heap left after a GC"),
    ("full_gc", "full GCs/min"),
    ("slow_query_time", "s, mean time of the slow queries"),
    ("_lines", "lines/min"),
)


def _unit(series: str, counter: bool) -> str:
    unit = next((unit for needle, unit in UNITS if needle in series), "")
    return ", ".join(part for part in (unit, "change per second" if counter else "") if part)


def _chosen(judged: pl.DataFrame) -> pl.DataFrame:
    """The series shown of `judged` (`Calibration.judge` of the series' scores), in order."""
    keys = ["component", "family", "series"]
    order = judged.sort("p", "excess", *keys, descending=[False, True, False, False, False])
    rank = pl.int_range(pl.len()).over("component", "family")
    return order.filter(rank < MAX_SERIES_PER_FAMILY).head(MAX_SERIES)


def _series_lines(
    chosen: pl.DataFrame, timed: pl.DataFrame, trigger_time: datetime, counters: pl.DataFrame
) -> list[tuple[Section, str, str]]:
    """One line per series of `chosen`, in its order: the mean of its points of each minute, from
    `timed` (`_with_minute`)."""
    keys = ["component", "family", "series"]
    # dataset-io: allow - a semi join adds no row
    own = timed.join(chosen.select(keys), on=keys, how="semi")
    low, high = (pl.col("value").quantile(q, "nearest") for q in USUAL_QUANTILES)
    usual = own.filter(_in_reference(trigger_time)).group_by(keys)
    ranges = {
        tuple(of): (float(a), float(b))
        for *of, a, b in usual.agg(low.alias("low"), high.alias("high")).iter_rows()
    }
    shown = own.filter(pl.col("minute") >= FIRST_MINUTE).group_by(*keys, "minute")
    values: dict[tuple[str, ...], list[tuple[int, float]]] = {}
    for *of, minute, value in shown.agg(pl.col("value").mean()).sort("minute").iter_rows():
        values.setdefault(tuple(of), []).append((minute, value))
    is_counter = set(counters.select("component", "series").iter_rows())
    lines = []
    for *of, _score, p, excess in chosen.iter_rows():
        component, family, series = of
        unit = _unit(series, (component, series) in is_counter)
        name = f"{masked_name(series)} [{unit}]" if unit else masked_name(series)
        usual_low, usual_high = map(number, ranges[tuple(of)])
        text = (
            f"{family} {name} {_unusual(p, excess)} usual {usual_low} to {usual_high} | "
            f"{_by_minute(values[tuple(of)])}"
        )
        lines.append((Section.SERIES, component, text))
    return lines


def masked_name(series: str) -> str:
    """The name of a series, its ports masked."""
    return re.sub(r"\d{3,}", "#", series)


def number(value: float) -> str:
    """Four significant digits; from ten thousand on, with k, M or G."""
    for scale, suffix in ((1e9, "G"), (1e6, "M"), (1e4, "k")):
        if abs(value) >= scale:
            return f"{value / (1e3 if suffix == 'k' else scale):.4g}{suffix}"
    return f"{value:.4g}"


def _by_minute(values: Sequence[tuple[int, float]]) -> str:
    return " ".join(f"{minute}={number(value)}" for minute, value in values)


# --- The slowed inbound calls ---------------------------------------------------------------


def _call_lines(telemetry: Telemetry, trigger_time: datetime) -> list[tuple[Section, str, str]]:
    """One line per callee component of the inbound gap (`ml.rule_features`) with calls in the
    reference hour, in the order of the closed list: its usual calls, over every minute of that
    hour, then each whole minute shown with a slowed one, then the minutes without any call: a
    minute named by neither had calls, none slowed."""
    minutes = _reference_minutes(telemetry, trigger_time)
    if minutes < MIN_REFERENCE_POINTS:
        return []
    types = RULE_BY_NAME["inbound_gap_high"].types
    calls = inbound_call_gaps(telemetry.spans).with_columns(
        pl.col("at").cast(TIME), _minute(trigger_time)
    )
    window = range(
        max(FIRST_MINUTE, -minutes_after(telemetry.start, trigger_time)),
        minutes_after(trigger_time, telemetry.end),
    )
    reference = calls.filter(_in_reference(trigger_time))
    lines = []
    for component in COMPONENTS:
        if not component.startswith(types):
            continue
        before = reference.filter(pl.col("component") == component)
        if before.is_empty():
            continue
        median = float(before["gap"].median())  # type: ignore[arg-type]
        slowed = pl.col("gap") >= median + SLOWED_BY_MS
        shown = calls.filter(
            (pl.col("component") == component)
            & pl.col("minute").is_between(window.start, window.stop - 1)
        )
        head = (
            f"usual {number(before.height / minutes)} calls/min, gap {number(median)} ms, "
            f"{number(before.filter(slowed).height / minutes)} slowed/min"
        )
        parts = _slowed_minutes(shown, slowed) or ["no slowed call"]
        if silent := sorted(set(window) - set(shown["minute"])):
            parts.append(f"no call at all in {_runs(silent)}")
        lines.append((Section.CALLS, component, " | ".join([head, *parts])))
    return lines


def _runs(minutes: Sequence[int]) -> str:
    """The sorted `minutes`, each run of consecutive ones as `first to last`."""
    runs: list[list[int]] = []
    for minute in minutes:
        if runs and minute == runs[-1][-1] + 1:
            runs[-1].append(minute)
        else:
            runs.append([minute])
    return ", ".join(str(r[0]) if len(r) == 1 else f"{r[0]} to {r[-1]}" for r in runs)


def _slowed_minutes(calls: pl.DataFrame, slowed: pl.Expr) -> list[str]:
    """Each minute of `calls` with a slowed one: their number out of all, and their gaps."""
    gaps = pl.col("gap").filter(slowed).sort().alias("gaps")
    per_minute = calls.group_by("minute").agg(pl.len().alias("calls"), gaps).sort("minute")
    return [
        f"{minute}: {len(of_minute)} of {of} slowed, gaps ms {_gaps(of_minute)}"
        for minute, of, of_minute in per_minute.iter_rows()
        if of_minute
    ]


def _gaps(gaps: Sequence[float]) -> str:
    """The sorted `gaps`: each, up to `GAPS_LISTED`; beyond, their spread (nearest ranks)."""
    if len(gaps) <= GAPS_LISTED:
        return ", ".join(f"{gap:.0f}" for gap in gaps)
    low, mid, high = (gaps[round(q * (len(gaps) - 1))] for q in (0.1, 0.5, 0.9))
    return f"min {gaps[0]:.0f}, 10% {low:.0f}, median {mid:.0f}, 90% {high:.0f}, max {gaps[-1]:.0f}"


# --- The log templates whose rate changed -----------------------------------------------------

_MONTHS = (
    "Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|"
    "Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
)
_DAYS = (
    "Mon(?:day)?|Tue(?:s(?:day)?)?|Wed(?:nesday)?|Thu(?:rs(?:day)?)?|Fri(?:day)?|"
    "Sat(?:urday)?|Sun(?:day)?"
)
_STATUS = r'HTTP/1\.\d"? ([1-5])\d\d'


def template(value: pl.Expr) -> pl.Expr:
    """A log line as its template: numbers, long hexadecimal ids and names of months and days
    masked, an HTTP status kept as its class (`status 5xx`), `<` replaced so that no line can
    close the block of the evidence, cut at `TEMPLATE_CHARS` with an ellipsis."""
    status = value.str.extract(_STATUS, 1)
    masked = (
        value.str.replace_all(r"\b(?:0x)?[0-9a-fA-F]{12,}\b", "#")
        .str.replace_all(r"\d+", "#")
        .str.replace_all(rf"\b(?:{_MONTHS}|{_DAYS})\b", "#")
        .str.replace_all("<", "(", literal=True)
        .str.replace_all(r"\s+", " ")
        .str.strip_chars()
    )
    cut = (
        pl.when(masked.str.len_chars() > TEMPLATE_CHARS)
        .then(masked.str.slice(0, TEMPLATE_CHARS) + "...")
        .otherwise(masked)
    )
    return pl.when(status.is_null()).then(cut).otherwise("status " + status + "xx " + cut)


def _log_lines(
    telemetry: Telemetry, trigger_time: datetime
) -> tuple[list[tuple[Section, str, str]], int]:
    """One line per template shown, the most changed first, and how many changed. Only whole
    minutes are counted: the one the read limit starts is not."""
    end = minutes_after(trigger_time, telemetry.end)
    start = max(
        minutes_after(trigger_time, trigger_time - REFERENCE_SPAN),
        -minutes_after(telemetry.start, trigger_time),  # the first whole minute read
    )
    lead = minutes_after(trigger_time, trigger_time - TRIGGER_LEAD)
    before = lead - start  # the minutes of the reference: start to lead - 1
    after = end - lead
    if before < MIN_REFERENCE_POINTS or after < 1:
        return [], 0
    keys = ["component", "log", "template"]
    counts = (
        telemetry.logs.select(
            pl.col("cmdb_id").alias("component"),
            pl.col("log_name").alias("log"),
            template(pl.col("value")).alias("template"),
            pl.col("available_time").cast(TIME).alias("at"),
        )
        .with_columns(_minute(trigger_time))
        .filter(pl.col("minute").is_between(start, end - 1) & pl.col("template").is_not_null())
        .group_by(*keys, "minute")
        .len("lines")
    )
    lines_of = pl.col("lines").cast(pl.Float64)
    in_reference = pl.col("minute") < lead
    # A minute without a line has no row: the mean and the variance count it as 0.
    mean = lines_of.filter(in_reference).sum() / before
    variance = (lines_of**2).filter(in_reference).sum() / before - mean**2
    now = lines_of.filter(~in_reference).sum()
    noise = pl.max_horizontal(variance * after, mean * after, pl.lit(1.0)).sqrt()
    changed = (
        counts.group_by(keys)
        .agg(mean.alias("usual"), ((now - mean * after) / noise).alias("change"))
        .filter(pl.col("change").abs() >= CHANGED_BY)
        .sort(pl.col("change").abs(), *keys, descending=[True, False, False, False])
    )
    top = changed.head(MAX_TEMPLATES)
    seen: dict[tuple[str, ...], dict[int, int]] = {}
    # dataset-io: allow - a semi join adds no row
    for *of, minute, lines in counts.join(top, on=keys, how="semi").iter_rows():
        seen.setdefault(tuple(of), {})[minute] = lines
    minutes = range(max(start, FIRST_MINUTE), end)
    lines_shown = [
        (
            Section.LOGS,
            of[0],
            f'{of[1]} "{of[2]}" usual {number(usual)} lines/min | '
            + _by_minute([(m, seen[tuple(of)].get(m, 0)) for m in minutes]),
        )
        for *of, usual, _change in top.iter_rows()
    ]
    return lines_shown, changed.height


# --- What is sent carries no date; the names exchanged ------------------------------------------

_DATES = (
    r"(?<!\d)(?:19|20)\d\d[-/.]\d\d?[-/.]\d\d?(?!\d)",
    r"(?<!\d)20[12]\d(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?!\d)",  # 20210304
    r"(?<![\d:])\d\d?:\d\d(?!\d)",
    rf"(?<!\d)\d\d?[-/\s]+(?:{_MONTHS})\b",
    rf"\b(?:{_MONTHS})[-/\s]+\d\d?(?!\d)",
    rf"\b(?:{_DAYS})\b",
    r"(?<!\d)1[56]\d{8}(?:\d{3})?(?!\d)",  # an epoch of 2017 to 2023, seconds or milliseconds
)


def require_no_date(text: str) -> None:
    """Raise `DateInPromptError` when `text` holds a date (year, month and day in numbers, with or
    without separators; a day beside the name of a month), the name of a day of the week, a time
    of day (hours and minutes at least) or an epoch. Names in English, their first letter a
    capital. Not seen: a day and a month in numbers without the year, a month or a year alone."""
    for pattern in _DATES:
        if found := re.search(pattern, text):
            raise DateInPromptError(
                f"{found.group()!r} in a text to send. Expected minutes relative to the trigger"
            )


def swapped_components() -> dict[str, str]:
    """Each component under the name of the next one of its type, the last under the first's:
    no component keeps its name, and every type keeps its members."""
    members: dict[str, list[str]] = {}
    for component in COMPONENTS:
        members.setdefault(component.rstrip("0123456789"), []).append(component)
    return {
        name: names[(rank + 1) % len(names)]
        for names in members.values()
        for rank, name in enumerate(names)
    }
