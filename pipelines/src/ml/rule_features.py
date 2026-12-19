"""The rule table of the detector (`.claude/decisions/architecture.md`, 2026-12-16, "The
detector becomes a rule table per component type, its levels fitted on the normal period of
the train days"): what each rule reads, its per-minute readings and its decisions.

Two readers: the fit of the levels on train days (`steps.fit_rule_levels`), and the parity
fixture the Rust service is built against
(`service-anomaly-detector/tests/fixtures/rule_levels.json`, written by
`generate_rule_levels.py` beside it). The decisions are computed here only for that fixture:
the service decides. Frames in, frames out: this module reads nothing, never the labels.

Every time is the available time (`available_time`, UTC, Datetime in ms), the replay clock.

- A component's type is its `cmdb_id` without its trailing ASCII digits (`Tomcat01` is a
  `Tomcat`); a rule reads the components of its `types`.
- A KPI rule reads the `metric_container` rows whose `kpi_name` ends with its `series`
  (the suffix); one series per (component, kpi_name). A non-finite value is not a point. A
  reading is a point, at its available time (a container metric's event time); a point
  whose time is not after its series' last reading is not a reading (`robust_z.rs`).
- A trace rule reads the spans. A client span has a `span_id` that is not all ASCII digits;
  a root has `parent_id == span_id`; a server span is a root or a span whose `parent_id`
  is not all ASCII digits; a callee span is a server span that is not a root
  (`TraceSpan::is_client`, `is_root`, `is_server`, `is_callee` in `message.rs`).
  - Inbound gap (`trace:inbound_gap`): a call is a callee span and the client span whose
    `span_id` is its `parent_id`, their available times at most `PAIRING_MINUTES` apart
    (either order); its gap is the client span's `duration` minus the callee span's, in
    ms, and it counts for the callee's component, whatever the caller (itself included), in
    the UTC minute of the later of the two available times. A minute with at least
    `MIN_CALLS` calls gives a reading: the mean of their gaps (`edge_gap.rs` pairs the same
    calls and buckets them the same way, per edge).
  - Tier share (`trace:tier_share`): the server spans of the members of a tier (`TIERS`),
    counted in the UTC minute of their available time. A minute whose members hold at
    least `MIN_TIER_SPANS` of them gives one reading per member: its spans over the tier's,
    0 for a member without any (`tier_share.rs`).
  A trace reading is at the end of its minute, the clock that judges it.
- Statistic: a value rule reads its readings as they are; a rise rule reads, at each
  reading at t, its value minus the lowest reading of its series with time in
  `[t - RISE_WITHIN_MINUTES, t)`, none without an earlier reading in those minutes
  (`rise.rs`).
- Level: a fitted rule's level is its series' row of the normal state; a rule the table marks
  not `fitted` has one level for every series, the experiment's static level
  (`[detector.rule_levels.static_levels]`), and a row of the normal state for it is never
  read. A rule firing above may have a floor, an experiment parameter
  (`[detector.rule_levels.floors]`), never a fitted value: it then compares with the larger
  of its level and its floor (`.claude/decisions/architecture.md`, 2026-12-17).
- Decision: a value rule decides at a reading when that reading and the `READINGS - 1`
  readings of its series before it are all at or above its level (`above`) or at or below
  it (`below`), whatever the time between them; it decides again at each reading while it
  holds. A rise rule decides at a reading whose rise is at or above its level. A series
  without a level decides nothing.
- Restart silence (`restart_silence_minutes` of the experiment, none without it): a restart
  is a point of a container KPI whose name ends with `RESTART_SERIES`, on any component, lower
  than the previous point of its series (the points as a KPI rule reads them: finite, the
  first of equal times). A decision of a rule marked `silent_after_restart`, at t, is dropped
  when its component has a restart at r with `r <= t < r + restart_silence_minutes`: a
  restart and a decision at one time, the restart counts first, whatever their order in the
  stream. Only the decision is dropped: the reading still counts in its series.
- A series is read by one rule: on a type, no two rules share a series
  (`tests/unit/test_ml_rule_features.py`).

The log share drop (`[detector.log_share_drop]`, `LogShareDrop`) is not a rule of the table:
no level is fitted. The lines of `log_name` of each of its `components` are counted in the
UTC minute of their available time; a minute whose components hold at least `min_lines` of
them gives one reading per component at its end: its lines over theirs, 0 for a component
without a line. A reading at t decides when it and the `hold_readings - 1` readings of its
series before it are all at or under `level`, and the readings of the series with time in
`[s - prior_minutes, s)`, s the time of the first of those, are at least
`min_prior_readings` with a median (the mean of the two middle values of an even count) at
or above `prior_level`: a component that was taking its part and stops, not one out of the
pool for long. It decides again at each reading while that holds.

The rise rules (`[detector.rise]`, `Rise`) are not rules of the table either: no level is
fitted, each has its own `rise_min` (`rise.rs`). A container point of a KPI whose name ends
with a rule's `suffix`, of any component, decides its component when its value minus the
lowest point of its series with time in `[t - within_minutes, t)` is at or above
`rise_min`; none without an earlier point in those minutes. Its points are read as a KPI
rule's (finite, the first of equal times). The suffixes of two rules never overlap, so a KPI
name is read by one rule at most. Their parity fixture:
`service-anomaly-detector/tests/fixtures/rises.json`, written by `generate_rises.py` beside it.

`DetectorRules.of_section` reads all of it from an experiment's `[detector]` section, refusing
one whose readings, rules or tiers are not the ones this module computes.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any

import polars as pl

# The normal state of the levels: its kind and the payload of its rows (`steps.fit_rule_levels`
# writes them, the service and the explainer read them).
LEVEL_KIND = "rule_level"
LEVEL_PAYLOAD = "rule_level.v1"
READINGS = 3  # "for 3 readings": the reading and the two before it
RISE_WITHIN_MINUTES = 5  # the 5 minutes of `rise.rs`
# The parameters of the trace features: those of the edge gap and the tier share of the
# detector, held equal to its experiment by `test_ml_rule_features.py`.
MIN_CALLS = 10
PAIRING_MINUTES = 10
MIN_TIER_SPANS = 20
TIERS: dict[str, tuple[str, ...]] = {
    "MG": ("MG01", "MG02"),
    "Tomcat": ("Tomcat01", "Tomcat02", "Tomcat03", "Tomcat04"),
}
TRACE_PREFIX = "trace:"
# The KPI-name suffix of a JVM's uptime: a point lower than the previous one is a restart.
RESTART_SERIES = "JVM_Uptime"
LOG_SHARE_DROP = "log_share_drop"
LOG_SHARE_PREFIX = "log_share:"
INBOUND_GAP = f"{TRACE_PREFIX}inbound_gap"
TIER_SHARE = f"{TRACE_PREFIX}tier_share"
ALL_TYPES = ("IG", "MG", "Mysql", "Redis", "Tomcat", "apache")

MINUTE = timedelta(minutes=1)
TIME = pl.Datetime("ms", "UTC")
# The readings of every rule: one row per reading, sorted by rule, component, series, at.
READINGS_SCHEMA = pl.Schema(
    {
        "rule": pl.String,
        "component": pl.String,
        "series": pl.String,
        "at": TIME,
        "value": pl.Float64,
    }
)
_DIGITS = r"^[0-9]+$"


class Statistic(StrEnum):
    VALUE = "value"
    RISE = "rise"


class Direction(StrEnum):
    ABOVE = "above"
    BELOW = "below"


@dataclass(frozen=True)
class Rule:
    """One rule of the table. `series`: the KPI-name suffix of a KPI rule, the series name of
    a trace rule (`TRACE_PREFIX`). `pooled_types`: the types, among `types`, on which the
    rule's level is fitted once for the type, on the pooled normal readings of its members
    (`steps.fit_rule_levels`); a fit concern only, the detector reads one level per series.
    `fitted`: false for a rule whose level is the experiment's static level, never fitted.
    `silent_after_restart`: its decisions are dropped after a restart of their component."""

    name: str
    family: str
    series: str
    types: tuple[str, ...]
    statistic: Statistic
    direction: Direction
    pooled_types: tuple[str, ...] = ()
    fitted: bool = True
    silent_after_restart: bool = False

    @property
    def reads_traces(self) -> bool:
        return self.series.startswith(TRACE_PREFIX)


RULES: tuple[Rule, ...] = (
    Rule(
        "cpu_high",
        "cpu",
        "CPU_CPU_CPUCpuUtil",
        tuple(kind for kind in ALL_TYPES if kind != "IG"),
        Statistic.VALUE,
        Direction.ABOVE,
    ),
    Rule(
        "jvm_cpu_high",
        "cpu",
        "JVM_JVM_CPULoad",
        ("IG", "MG"),
        Statistic.VALUE,
        Direction.ABOVE,
        pooled_types=("IG",),
    ),
    Rule(
        "inbound_gap_high",
        "network",
        INBOUND_GAP,
        ("MG", "Tomcat"),
        Statistic.VALUE,
        Direction.ABOVE,
    ),
    # A static level: MG02's fitted level was 0 and hid an incident (2026-12-17, rule-levels-v4).
    Rule(
        "tier_share_low",
        "network",
        TIER_SHARE,
        ("MG", "Tomcat"),
        Statistic.VALUE,
        Direction.BELOW,
        fitted=False,
    ),
    Rule(
        "memory_rise",
        "memory",
        "MEMORY_MEMORY_NoCacheMemPerc",
        ALL_TYPES,
        Statistic.RISE,
        Direction.ABOVE,
        silent_after_restart=True,
    ),
    Rule(
        "nonheap_rise",
        "memory",
        "JVM_Memory_NoHeapMemoryUsed",
        ("IG", "MG"),
        Statistic.RISE,
        Direction.ABOVE,
        silent_after_restart=True,
    ),
    # On IG in place of `cpu_high`: total CPU also counts disk waits; the two IG are twins
    # behind the Apaches (`.claude/decisions/architecture.md`, 2026-12-17).
    Rule(
        "user_cpu_high",
        "cpu",
        "CPU_CPU_CPUUserTime",
        ("IG",),
        Statistic.VALUE,
        Direction.ABOVE,
        pooled_types=("IG",),
    ),
)
RULE_BY_NAME = {rule.name: rule for rule in RULES}
FITTED_RULES = tuple(rule for rule in RULES if rule.fitted)
KPI_RULES = tuple(rule for rule in RULES if not rule.reads_traces)


def component_type(component: pl.Expr) -> pl.Expr:
    """The type of a component: its `cmdb_id` without its trailing ASCII digits."""
    return component.str.replace(r"[0-9]+$", "")


def _of_types(types: tuple[str, ...]) -> pl.Expr:
    return component_type(pl.col("cmdb_id")).is_in(types)


def kpi_filter() -> pl.Expr:
    """The container rows some KPI rule reads: to push down into a scan."""
    return pl.any_horizontal(
        _of_types(rule.types) & pl.col("kpi_name").str.ends_with(rule.series) for rule in KPI_RULES
    )


def kpi_readings(points: pl.DataFrame) -> pl.DataFrame:
    """The readings of the KPI rules from container rows (`cmdb_id`, `kpi_name`, `value`,
    `available_time`): `READINGS_SCHEMA`. A row a rule does not read is ignored."""
    finite = points.filter(pl.col("value").is_finite())
    frames = [
        finite.filter(_of_types(rule.types) & pl.col("kpi_name").str.ends_with(rule.series)).select(
            pl.lit(rule.name).alias("rule"),
            pl.col("cmdb_id").alias("component"),
            pl.col("kpi_name").alias("series"),
            pl.col("available_time").cast(TIME).alias("at"),
            pl.col("value").cast(pl.Float64),
        )
        for rule in KPI_RULES
    ]
    readings = pl.concat(frames).sort("rule", "component", "series", "at", maintain_order=True)
    # A point not after its series' last reading is no reading: the first of equal times.
    return readings.unique(["rule", "component", "series", "at"], keep="first", maintain_order=True)


def _is_number(column: str) -> pl.Expr:
    return pl.col(column).str.contains(_DIGITS)


def span_filter() -> pl.Expr:
    """The spans some trace rule may read: a client span (a possible caller), a callee span
    of the inbound gap's types, a server span of a tier member. To push down into a scan:
    the features of the spans kept equal those of all."""
    server = (pl.col("parent_id") == pl.col("span_id")) | ~_is_number("parent_id")
    callee_types = RULE_BY_NAME["inbound_gap_high"].types
    members = [member for names in TIERS.values() for member in names]
    return (
        ~_is_number("span_id")
        | (server & _of_types(callee_types))
        | (server & pl.col("cmdb_id").is_in(members))
    )


def _spans(spans: pl.DataFrame) -> pl.DataFrame:
    return spans.select(
        "cmdb_id", "span_id", "parent_id", "duration", pl.col("available_time").cast(TIME)
    ).with_columns(
        (pl.col("parent_id") == pl.col("span_id")).alias("root"),
        (~_is_number("parent_id")).alias("parent_client"),
    )


def inbound_call_gaps(spans: pl.DataFrame) -> pl.DataFrame:
    """One row per call to a callee component of the inbound gap rule: `component`, `at` (the
    available time of the later of its two spans) and `gap`, the client span's duration minus
    the callee's, in ms."""
    rule = RULE_BY_NAME["inbound_gap_high"]
    frame = _spans(spans)
    clients = frame.filter(~_is_number("span_id")).select(
        pl.col("span_id").alias("parent_id"),
        pl.col("duration").alias("client_duration"),
        pl.col("available_time").alias("client_at"),
    )
    callees = frame.filter(pl.col("parent_client") & ~pl.col("root") & _of_types(rule.types))
    calls = callees.join(clients, on="parent_id", how="inner", validate="m:1").filter(
        (pl.col("available_time") - pl.col("client_at")).abs()
        <= pl.duration(minutes=PAIRING_MINUTES)
    )
    return calls.select(
        pl.col("cmdb_id").alias("component"),
        pl.max_horizontal("available_time", "client_at").alias("at"),
        (pl.col("client_duration") - pl.col("duration")).cast(pl.Float64).alias("gap"),
    )


def inbound_calls(spans: pl.DataFrame) -> pl.DataFrame:
    """Per callee component of the inbound gap rule and minute (`minute`, its start) with a
    call: `calls` and `gap`, the mean gap in ms."""
    return (
        inbound_call_gaps(spans)
        .group_by("component", pl.col("at").dt.truncate("1m").alias("minute"))
        .agg(pl.len().cast(pl.UInt32).alias("calls"), pl.col("gap").mean())
        .sort("component", "minute")
    )


def tier_spans(spans: pl.DataFrame) -> pl.DataFrame:
    """Per tier, member and minute (`minute`, its start) with a server span of a member:
    the member's server spans `spans` (0 when none) and the tier's `tier_spans`."""
    frame = _spans(spans).filter(pl.col("root") | pl.col("parent_client"))
    members = pl.DataFrame(
        [(tier, member) for tier, names in TIERS.items() for member in names],
        schema={"tier": pl.String, "component": pl.String},
        orient="row",
    )
    counts = (
        frame.group_by(
            pl.col("cmdb_id").alias("component"),
            pl.col("available_time").dt.truncate("1m").alias("minute"),
        )
        .agg(pl.len().cast(pl.UInt32).alias("spans"))
        .join(members, on="component", how="inner", validate="m:1")
    )
    grid = (
        counts.select("tier", "minute")
        .unique()
        .join(members, on="tier", how="inner", validate="m:m")
    )
    return (
        grid.join(counts, on=["tier", "component", "minute"], how="left", validate="1:1")
        .with_columns(pl.col("spans").fill_null(0))
        .with_columns(pl.col("spans").sum().over("tier", "minute").alias("tier_spans"))
        .select("tier", "component", "minute", "spans", "tier_spans")
        .sort("tier", "component", "minute")
    )


def trace_readings(spans: pl.DataFrame) -> pl.DataFrame:
    """The readings of the trace rules from spans (`cmdb_id`, `span_id`, `parent_id`,
    `duration`, `available_time`): `READINGS_SCHEMA`, at the end of each minute."""
    gaps = inbound_calls(spans).filter(pl.col("calls") >= MIN_CALLS)
    shares = tier_spans(spans).filter(pl.col("tier_spans") >= MIN_TIER_SPANS)
    frames = [
        gaps.select(
            pl.lit("inbound_gap_high").alias("rule"),
            "component",
            pl.lit(INBOUND_GAP).alias("series"),
            (pl.col("minute") + MINUTE).alias("at"),
            pl.col("gap").alias("value"),
        ),
        shares.select(
            pl.lit("tier_share_low").alias("rule"),
            "component",
            pl.lit(TIER_SHARE).alias("series"),
            (pl.col("minute") + MINUTE).alias("at"),
            (pl.col("spans") / pl.col("tier_spans")).alias("value"),
        ),
    ]
    return pl.concat(frames).cast(READINGS_SCHEMA).sort("rule", "component", "series", "at")


def statistics(readings: pl.DataFrame) -> pl.DataFrame:
    """`readings` (`READINGS_SCHEMA`, sorted) with `statistic`: the value of a value rule,
    the rise of a rise rule (null without an earlier reading within `RISE_WITHIN_MINUTES`)."""
    rise_rules = [rule.name for rule in RULES if rule.statistic is Statistic.RISE]
    lowest = (
        pl.col("value")
        .rolling_min_by("at", timedelta(minutes=RISE_WITHIN_MINUTES), closed="left")
        .over("rule", "component", "series")
    )
    return readings.with_columns(
        pl.when(pl.col("rule").is_in(rise_rules))
        .then(pl.col("value") - lowest)
        .otherwise(pl.col("value"))
        .alias("statistic")
    )


def check_floors(floors: Mapping[str, float]) -> None:
    """Raise `ValueError` naming a floor of a rule the table does not hold or of a rule that
    fires below its level, where a floor under which nothing fires has no meaning."""
    for name in floors:
        rule = RULE_BY_NAME.get(name)
        if rule is None or rule.direction is not Direction.ABOVE:
            above = [rule.name for rule in RULES if rule.direction is Direction.ABOVE]
            raise ValueError(
                f"Floor of rule {name!r}. Expected a rule firing above, one of {above}"
            )


def check_static_levels(static_levels: Mapping[str, float]) -> None:
    """Raise `ValueError` naming a static level of a rule that is fitted or that the table does
    not hold, or a level that is not a finite number at or above 0."""
    static = [rule.name for rule in RULES if not rule.fitted]
    for name, level in static_levels.items():
        rule = RULE_BY_NAME.get(name)
        if rule is None or rule.fitted:
            raise ValueError(f"Static level of rule {name!r}. Expected one of {static}")
        if not math.isfinite(level) or level < 0:
            raise ValueError(
                f"Static level {level!r} of rule {name!r}. Expected a finite number at or above 0"
            )


@dataclass(frozen=True)
class RuleSettings:
    """What an experiment sets on the rule table beside the levels, never fitted:
    `[detector.rule_levels]`'s `floors` and `static_levels` tables, by rule name, and
    `restart_silence_minutes`, None for no silence. Checked when built (`ValueError`)."""

    floors: Mapping[str, float] = field(default_factory=dict)
    static_levels: Mapping[str, float] = field(default_factory=dict)
    restart_silence_minutes: int | None = None

    def __post_init__(self) -> None:
        check_floors(self.floors)
        check_static_levels(self.static_levels)
        minutes = self.restart_silence_minutes
        if minutes is not None and (type(minutes) is not int or minutes < 1):
            raise ValueError(
                f"Restart silence of {minutes!r} minutes. Expected an integer of at least 1"
            )


def restarts(points: pl.DataFrame) -> pl.DataFrame:
    """The restarts in container rows (`cmdb_id`, `kpi_name`, `value`, `available_time`):
    `component`, `series`, `at`, one row per point of a `RESTART_SERIES` series lower than its
    series' previous point, sorted by component and time."""
    uptime = (
        points.filter(
            pl.col("value").is_finite() & pl.col("kpi_name").str.ends_with(RESTART_SERIES)
        )
        .select(
            pl.col("cmdb_id").alias("component"),
            pl.col("kpi_name").alias("series"),
            pl.col("available_time").cast(TIME).alias("at"),
            pl.col("value").cast(pl.Float64),
        )
        .sort("component", "series", "at", maintain_order=True)
        .unique(["component", "series", "at"], keep="first", maintain_order=True)
    )
    lower = pl.col("value") < pl.col("value").shift(1).over("component", "series")
    return uptime.filter(lower).select("component", "series", "at").sort("component", "at")


def _level(rule: Rule, settings: RuleSettings) -> pl.Expr | None:
    """What `rule` compares with on a row of its readings joined to their level: its series'
    level, or its static level; floored. None for a static rule without a static level."""
    if rule.fitted:
        level = pl.col("level")
    elif rule.name in settings.static_levels:
        level = pl.lit(settings.static_levels[rule.name], pl.Float64)
    else:
        return None
    floor = settings.floors.get(rule.name)
    return level if floor is None else level.clip(lower_bound=floor)


def _unsilenced(decided: pl.DataFrame, restart_points: pl.DataFrame, minutes: int) -> pl.DataFrame:
    """`decided` without the decisions within `minutes` of their component's last restart at
    or before them (`restarts`' frame)."""
    restart_at = restart_points.select("component", pl.col("at").alias("restart"))
    # The last restart at or before each decision, of its component; an equal time matches.
    last = decided.sort("at").join_asof(  # dataset-io: allow - an as-of join takes no validate
        restart_at.sort("restart"),
        left_on="at",
        right_on="restart",
        by="component",
        strategy="backward",
        # Both sorted by time, so by time within each component: polars cannot check it.
        check_sortedness=False,
    )
    recent = pl.col("at") - pl.col("restart") < pl.duration(minutes=minutes)
    return last.filter(~recent.fill_null(False)).drop("restart")


def decisions(
    readings: pl.DataFrame,
    levels: pl.DataFrame,
    settings: RuleSettings,
    restart_points: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """The decisions of every rule: `rule`, `family`, `component`, `series`, `at`, one row per
    reading that decides. `readings`: `READINGS_SCHEMA`, sorted. `levels`: `component`,
    `series`, `level`, one row per series; a series of a fitted rule without one decides
    nothing, a row of a static rule is not read. `settings`: the experiment's floors, static
    levels and restart silence. `restart_points`: `restarts`' frame, none when None."""
    stats = statistics(readings)
    silence = settings.restart_silence_minutes
    frames = []
    for rule in RULES:
        level = _level(rule, settings)
        if level is None:
            continue
        of_rule = stats.filter(pl.col("rule") == rule.name)
        if rule.fitted:
            of_rule = of_rule.join(
                levels.select("component", "series", "level"),
                on=["component", "series"],
                how="inner",
                validate="m:1",
            )
        of_rule = of_rule.sort("component", "series", "at")
        if rule.direction is Direction.ABOVE:
            beyond = pl.col("statistic") >= level
        else:
            beyond = pl.col("statistic") <= level
        if rule.statistic is Statistic.VALUE:
            held = beyond.cast(pl.UInt32).rolling_sum(READINGS).over("component", "series")
            beyond = held == READINGS
        decided = of_rule.filter(beyond.fill_null(False)).select(
            "rule", pl.lit(rule.family).alias("family"), "component", "series", "at"
        )
        if rule.silent_after_restart and silence is not None and restart_points is not None:
            decided = _unsilenced(decided, restart_points, silence)
        frames.append(decided)
    return pl.concat(frames).sort("at", "rule", "component", "series")


@dataclass(frozen=True)
class LogShareDrop:
    """The log share drop of an experiment, `[detector.log_share_drop]` (the module docstring).
    Checked when built (`ValueError`)."""

    family: str
    log_name: str
    components: tuple[str, ...]
    min_lines: int
    level: float
    hold_readings: int
    prior_minutes: int
    prior_level: float
    min_prior_readings: int

    def __post_init__(self) -> None:
        counts = {
            "min_lines": self.min_lines,
            "hold_readings": self.hold_readings,
            "prior_minutes": self.prior_minutes,
            "min_prior_readings": self.min_prior_readings,
        }
        problems = [
            f"{key} {value!r}, expected an integer of at least 1"
            for key, value in counts.items()
            if type(value) is not int or value < 1
        ]
        if not self.family or not self.log_name:
            problems.append("family and log_name must not be empty")
        if len(set(self.components)) != len(self.components) or len(self.components) < 2:
            problems.append(f"components {self.components!r}, expected 2 or more distinct names")
        if not 0 <= self.level < self.prior_level <= 1:
            problems.append(
                f"level {self.level!r} and prior_level {self.prior_level!r}, "
                "expected 0 <= level < prior_level <= 1"
            )
        if not problems and self.min_prior_readings > self.prior_minutes:
            problems.append("min_prior_readings above prior_minutes, expected at most")
        if problems:
            raise ValueError(f"log_share_drop: {'; '.join(problems)}")

    @property
    def series(self) -> str:
        return f"{LOG_SHARE_PREFIX}{self.log_name}"


def log_share_lines(logs: pl.DataFrame, drop: LogShareDrop) -> pl.DataFrame:
    """Per component of `drop` and minute (`minute`, its start) in which one of them has a line
    of its log: the component's `lines` (0 when none) and theirs, `total_lines`. `logs`: rows
    of `bronze_bank_log_service` (`cmdb_id`, `log_name`, `available_time`)."""
    counts = (
        logs.filter(
            (pl.col("log_name") == drop.log_name) & pl.col("cmdb_id").is_in(drop.components)
        )
        .group_by(
            pl.col("cmdb_id").alias("component"),
            pl.col("available_time").cast(TIME).dt.truncate("1m").alias("minute"),
        )
        .agg(pl.len().cast(pl.UInt32).alias("lines"))
    )
    grid = (
        counts.select("minute")
        .unique()
        .join(pl.DataFrame({"component": list(drop.components)}), how="cross")
    )
    return (
        grid.join(counts, on=["component", "minute"], how="left", validate="1:1")
        .with_columns(pl.col("lines").fill_null(0))
        .with_columns(pl.col("lines").sum().over("minute").alias("total_lines"))
        .select("component", "minute", "lines", "total_lines")
        .sort("component", "minute")
    )


def log_share_readings(logs: pl.DataFrame, drop: LogShareDrop) -> pl.DataFrame:
    """The readings of the log share drop: `READINGS_SCHEMA`, rule `LOG_SHARE_DROP`, series
    `drop.series`, at the end of each minute with at least `drop.min_lines` lines."""
    return (
        log_share_lines(logs, drop)
        .filter(pl.col("total_lines") >= drop.min_lines)
        .select(
            pl.lit(LOG_SHARE_DROP).alias("rule"),
            "component",
            pl.lit(drop.series).alias("series"),
            (pl.col("minute") + MINUTE).alias("at"),
            (pl.col("lines") / pl.col("total_lines")).alias("value"),
        )
        .cast(READINGS_SCHEMA)
        .sort("rule", "component", "series", "at")
    )


def log_share_decisions(readings: pl.DataFrame, drop: LogShareDrop) -> pl.DataFrame:
    """The decisions of the log share drop on its `readings` (`log_share_readings`): `rule`,
    `family`, `component`, `series`, `at`, one row per reading that decides."""
    window = timedelta(minutes=drop.prior_minutes)
    series = ("component", "series")
    counted = pl.col("value").is_not_null().cast(pl.UInt32)
    # The prior of the first of the readings held: `hold_readings - 1` readings back.
    back = drop.hold_readings - 1
    framed = (
        readings.sort(*series, "at")
        .with_columns(
            (pl.col("value") <= drop.level)
            .cast(pl.UInt32)
            .rolling_sum(drop.hold_readings)
            .over(*series)
            .alias("held"),
            pl.col("value")
            .rolling_median_by("at", window, closed="left")
            .over(*series)
            .alias("prior"),
            counted.rolling_sum_by("at", window, closed="left").over(*series).alias("priors"),
        )
        .with_columns(pl.col("prior", "priors").shift(back).over(*series))
    )
    decides = (
        (pl.col("held") == drop.hold_readings)
        & (pl.col("priors") >= drop.min_prior_readings)
        & (pl.col("prior") >= drop.prior_level)
    )
    return (
        framed.filter(decides.fill_null(False))
        .select("rule", pl.lit(drop.family).alias("family"), "component", "series", "at")
        .sort("at", "component")
    )


LOG_COUNT_DROP = "log_count_drop"
LOG_COUNT_KEYS = (
    "family",
    "log_name",
    "components",
    "ratio",
    "min_reference",
    "window_minutes",
    "min_points",
)
LOG_COUNT_GATE_KEYS = ("log_name", "components", "ratio")


def _exact_keys(
    table: object, keys: tuple[str, ...], optional: tuple[str, ...], name: str
) -> Mapping[str, Any]:
    """`table` as a mapping of `keys` and maybe `optional`, nothing else (`ValueError`)."""
    if not isinstance(table, Mapping):
        raise ValueError(f"{name} = {table!r}: expected a table")
    unknown = sorted(set(table) - set(keys) - set(optional))
    missing = sorted(set(keys) - set(table))
    if unknown or missing:
        raise ValueError(
            f"{name}: unknown {[f'{name}.{key}' for key in unknown]}, missing {missing}. "
            f"Expected the keys {list(keys)}, and optionally {list(optional)}"
        )
    return table


def _names_problems(log_name: object, components: tuple[object, ...]) -> list[str]:
    problems = []
    if type(log_name) is not str or not log_name:
        problems.append(f"log_name {log_name!r}, expected a non-empty string")
    names = all(type(name) is str and name for name in components)
    if not components or not names or len(set(components)) != len(components):
        problems.append(f"components {components!r}, expected names, each once, at least one")
    return problems


def _ratio_problems(ratio: object) -> list[str]:
    if type(ratio) not in (int, float) or not 0 < ratio < 1:  # type: ignore[operator]
        return [f"ratio {ratio!r}, expected a number above 0 and under 1"]
    return []


@dataclass(frozen=True)
class LogCountGate:
    """The gate of the log count drop, `[detector.log_count_drop.gate]` (the module
    docstring). Checked when built (`ValueError`), as `log_count_drop.rs` checks it."""

    log_name: str
    components: tuple[str, ...]
    ratio: float

    def __post_init__(self) -> None:
        problems = _names_problems(self.log_name, self.components) + _ratio_problems(self.ratio)
        if problems:
            raise ValueError(f"log_count_drop.gate: {'; '.join(problems)}")


@dataclass(frozen=True)
class LogCountDrop:
    """The log count drop of an experiment, `[detector.log_count_drop]` (the module
    docstring). Checked when built (`ValueError`), as `log_count_drop.rs` checks it."""

    family: str
    log_name: str
    components: tuple[str, ...]
    ratio: float
    min_reference: float
    window_minutes: int
    min_points: int
    gate: LogCountGate | None = None

    def __post_init__(self) -> None:
        problems = _names_problems(self.log_name, self.components) + _ratio_problems(self.ratio)
        if type(self.family) is not str or not self.family:
            problems.append(f"family {self.family!r}, expected a non-empty string")
        reference = self.min_reference
        if type(reference) not in (int, float) or not math.isfinite(reference) or reference <= 0:
            problems.append(f"min_reference {reference!r}, expected a number above 0")
        counts = (("window_minutes", self.window_minutes), ("min_points", self.min_points))
        for key, value in counts:
            if type(value) is not int or value < 1:
                problems.append(f"{key} {value!r}, expected an integer of at least 1")
        if not problems and self.min_points > self.window_minutes:
            problems.append(f"min_points {self.min_points}, expected at most window_minutes")
        if problems:
            raise ValueError(f"log_count_drop: {'; '.join(problems)}")

    @property
    def series(self) -> str:
        return f"log_count:{self.log_name}"

    @classmethod
    def of_table(cls, table: object) -> "LogCountDrop":
        """From `[detector.log_count_drop]`; `ValueError` naming a key or a value refused."""
        rule = _exact_keys(table, LOG_COUNT_KEYS, ("gate",), "log_count_drop")
        gate = None
        if "gate" in rule:
            raw = _exact_keys(rule["gate"], LOG_COUNT_GATE_KEYS, (), "log_count_drop.gate")
            gate = LogCountGate(raw["log_name"], tuple(raw["components"]), raw["ratio"])
        return cls(
            family=rule["family"],
            log_name=rule["log_name"],
            components=tuple(rule["components"]),
            ratio=rule["ratio"],
            min_reference=rule["min_reference"],
            window_minutes=rule["window_minutes"],
            min_points=rule["min_points"],
            gate=gate,
        )


def judged_minutes(read: tuple[datetime, datetime]) -> pl.Series:
    """The minutes (their starts) the log count drop judges on what was read in `read`
    (start, end): from the minute of the start, each whose end is at or before the end."""
    start, end = (moment.astimezone(UTC) for moment in read)
    first = start.replace(second=0, microsecond=0)
    last = (end - MINUTE).replace(second=0, microsecond=0)
    if last < first:
        return pl.Series("minute", [], dtype=TIME)
    minutes = pl.datetime_range(first, last, "1m", time_unit="ms", time_zone="UTC", eager=True)
    return minutes.alias("minute")


def _per_minute(rows: pl.DataFrame, keys: pl.DataFrame, name: str) -> pl.DataFrame:
    """`name`: the rows of each (key columns, minute) of `keys`, 0 where none."""
    on = keys.columns
    counts = rows.group_by(*on).agg(pl.len().cast(pl.Float64).alias(name))
    return (
        keys.join(counts, on=on, how="left", validate="1:1")
        .with_columns(pl.col(name).fill_null(0.0))
        .sort(on)
    )


def _reference(column: str, over: str | None, drop: LogCountDrop) -> pl.Expr:
    """The median of `column` in the window of judged minutes before each minute, null short
    of `min_points` of them; the frame sorted by `over` then minute."""
    median = (
        pl.col(column)
        .shift(1)
        .rolling_median(window_size=drop.window_minutes, min_samples=drop.min_points)
    )
    return median.over(over) if over else median


def _minute_of() -> pl.Expr:
    return pl.col("available_time").cast(TIME).dt.truncate("1m").alias("minute")


def _gate_stopped(
    logs: pl.DataFrame, spans: pl.DataFrame, drop: LogCountDrop, minutes: pl.Series
) -> pl.DataFrame:
    """`minute`, `stopped`: whether the gate finds the log collection stopped in the minute."""
    gate = drop.gate
    keys = pl.DataFrame({"minute": minutes})
    if gate is None:
        return keys.with_columns(pl.lit(False).alias("stopped"))
    lines = logs.filter(
        (pl.col("log_name") == gate.log_name) & pl.col("cmdb_id").is_in(gate.components)
    ).select(_minute_of())
    server = (pl.col("parent_id") == pl.col("span_id")) | ~_is_number("parent_id")
    served = spans.filter(server & pl.col("cmdb_id").is_in(gate.components)).select(_minute_of())
    quotients = []
    for name, rows in (("lines", lines), ("spans", served)):
        counted = _per_minute(rows, keys, name).with_columns(
            _reference(name, None, drop).alias("median")
        )
        quotient = pl.when(pl.col("median") > 0).then(pl.col(name) / pl.col("median"))
        quotients.append(counted.select("minute", quotient.alias(f"{name}_quotient")))
    both = quotients[0].join(quotients[1], on="minute", how="inner", validate="1:1")
    stopped = pl.col("lines_quotient") < gate.ratio * pl.col("spans_quotient")
    return both.select("minute", stopped.fill_null(False).alias("stopped"))


def log_count_decisions(
    logs: pl.DataFrame, spans: pl.DataFrame, drop: LogCountDrop, read: tuple[datetime, datetime]
) -> pl.DataFrame:
    """The decisions of the log count drop on what was read in `read` (start, end): `rule`,
    `family`, `component`, `series`, `at` (the end of the minute judged). `logs`: rows of
    `bronze_bank_log_service` (`cmdb_id`, `log_name`, `available_time`); `spans`: of
    `bronze_bank_trace_span` (`cmdb_id`, `span_id`, `parent_id`, `available_time`)."""
    minutes = judged_minutes(read)
    keys = pl.DataFrame({"component": list(drop.components)}).join(
        pl.DataFrame({"minute": minutes}), how="cross"
    )
    lines = logs.filter(
        (pl.col("log_name") == drop.log_name) & pl.col("cmdb_id").is_in(drop.components)
    ).select(pl.col("cmdb_id").alias("component"), _minute_of())
    counted = _per_minute(lines, keys, "count").with_columns(
        _reference("count", "component", drop).alias("median")
    )
    low = (pl.col("median") >= drop.min_reference) & (
        pl.col("count") <= drop.ratio * pl.col("median")
    )
    judged = counted.join(
        _gate_stopped(logs, spans, drop, minutes), on="minute", how="left", validate="m:1"
    )
    return (
        judged.filter(low.fill_null(False) & ~pl.col("stopped"))
        .select(
            pl.lit(LOG_COUNT_DROP).alias("rule"),
            pl.lit(drop.family).alias("family"),
            "component",
            pl.lit(drop.series).alias("series"),
            (pl.col("minute") + MINUTE).alias("at"),
        )
        .sort("at", "component")
    )


RISE_KEYS = ("family", "suffix", "rise_min", "within_minutes")


@dataclass(frozen=True)
class Rise:
    """One rise rule of an experiment, a table of `[detector.rise]` (the module docstring).
    Checked when built (`ValueError`), as `rise.rs` checks it."""

    family: str
    suffix: str
    rise_min: float
    within_minutes: int

    def __post_init__(self) -> None:
        problems = [
            f"{key} {value!r}, expected a non-empty string"
            for key, value in (("family", self.family), ("suffix", self.suffix))
            if type(value) is not str or not value
        ]
        number = type(self.rise_min) in (int, float)
        if not number or not math.isfinite(self.rise_min) or self.rise_min <= 0:
            problems.append(f"rise_min {self.rise_min!r}, expected a number above 0")
        if type(self.within_minutes) is not int or self.within_minutes < 1:
            problems.append(
                f"within_minutes {self.within_minutes!r}, expected an integer of at least 1"
            )
        if problems:
            raise ValueError(f"rise: {'; '.join(problems)}")

    @property
    def name(self) -> str:
        """The rule's name in a decision: its family's, so that two rules never share it."""
        return f"{self.family}_rise"

    def overlaps(self, other: "Rise") -> bool:
        """Whether a KPI name could end with both suffixes: one ends with the other."""
        return self.suffix.endswith(other.suffix) or other.suffix.endswith(self.suffix)


def rises_of(section: object) -> tuple[Rise, ...]:
    """The rise rules of `[detector.rise]`: one table or an array of tables, not empty, each
    with exactly the keys of `RISE_KEYS`; two rules of one family or of overlapping suffixes
    are refused (`ValueError`), as `rise.rs` refuses them."""
    tables = [section] if isinstance(section, Mapping) else section
    if not isinstance(tables, list) or not tables:
        raise ValueError(f"rise {section!r}: expected a table or a non-empty array of tables")
    rules: list[Rise] = []
    for table in tables:
        if not isinstance(table, Mapping) or sorted(table) != sorted(RISE_KEYS):
            raise ValueError(f"rise {table!r}: expected a table of exactly {list(RISE_KEYS)}")
        rule = Rise(**table)
        if any(earlier.family == rule.family for earlier in rules):
            raise ValueError(f"rise.family {rule.family!r} twice: expected one rule per family")
        clash = next((earlier for earlier in rules if rule.overlaps(earlier)), None)
        if clash is not None:
            raise ValueError(
                f"rise.suffix {rule.suffix!r} and {clash.suffix!r}: one ends with the other, "
                "expected suffixes of which none ends with another"
            )
        rules.append(rule)
    return tuple(rules)


def rise_points(points: pl.DataFrame, rise: Rise) -> pl.DataFrame:
    """The points `rise` reads in container rows (`cmdb_id`, `kpi_name`, `value`,
    `available_time`): `component`, `series`, `at`, `value`, finite, the first of equal times,
    sorted by component, series and time."""
    return (
        points.filter(pl.col("value").is_finite() & pl.col("kpi_name").str.ends_with(rise.suffix))
        .select(
            pl.col("cmdb_id").alias("component"),
            pl.col("kpi_name").alias("series"),
            pl.col("available_time").cast(TIME).alias("at"),
            pl.col("value").cast(pl.Float64),
        )
        .sort("component", "series", "at", maintain_order=True)
        .unique(["component", "series", "at"], keep="first", maintain_order=True)
    )


def rise_decisions(points: pl.DataFrame, rises: Sequence[Rise]) -> pl.DataFrame:
    """The decisions of the rise rules on container rows (`cmdb_id`, `kpi_name`, `value`,
    `available_time`): `rule` (`Rise.name`), `family`, `component`, `series`, `at` and `rise`,
    one row per point that decides, sorted by time, rule, component and series."""
    frames = []
    for rise in rises:
        series = rise_points(points, rise)
        lowest = (
            pl.col("value")
            .rolling_min_by("at", timedelta(minutes=rise.within_minutes), closed="left")
            .over("component", "series")
        )
        frames.append(
            series.with_columns((pl.col("value") - lowest).alias("rise"))
            .filter(pl.col("rise") >= rise.rise_min)
            .select(
                pl.lit(rise.name).alias("rule"),
                pl.lit(rise.family).alias("family"),
                "component",
                "series",
                "at",
                "rise",
            )
        )
    schema = pl.Schema(
        {
            "rule": pl.String,
            "family": pl.String,
            "component": pl.String,
            "series": pl.String,
            "at": TIME,
            "rise": pl.Float64,
        }
    )
    if not frames:
        return pl.DataFrame(schema=schema)
    return pl.concat(frames).cast(schema).sort("at", "rule", "component", "series")


def _drop_args(drop: Mapping[str, Any]) -> dict[str, Any]:
    """`[detector.log_share_drop]` as the arguments of `LogShareDrop`."""
    return {**drop, "components": tuple(drop["components"])}


# The `[detector]` keys of a `robust_z` experiment that set no rule this module computes: the
# grouping of decisions into episodes, and the z families' settings (refused unless empty).
EPISODE_KEYS = frozenset(
    {
        "algorithm",
        "z_min",
        "agreeing_series",
        "agreement_minutes",
        "window_minutes",
        "min_history_minutes",
        "min_points",
        "quiet_minutes",
        "episode_key",
        "families",
    }
)
RULE_KEYS = frozenset({"rule_levels", "rise", "log_share_drop", "log_count_drop"})


def _check_section(detector: Mapping[str, Any]) -> None:
    """`ValueError` naming a key of `[detector]` whose rules have no form here."""
    unknown = sorted(set(detector) - EPISODE_KEYS - RULE_KEYS)
    if unknown:
        raise ValueError(
            f"detector.{unknown[0]}: a section without a form in ml.rule_features "
            f"(unknown: {unknown}). Expected only {sorted(EPISODE_KEYS | RULE_KEYS)}"
        )
    if detector.get("algorithm") != "robust_z":
        raise ValueError(f"detector.algorithm = {detector.get('algorithm')!r}. Expected 'robust_z'")
    if detector.get("families"):
        raise ValueError(
            f"detector.families = {detector['families']!r}: z families have no form in "
            "ml.rule_features. Expected an empty table"
        )


def _check_gate_spans(drop: "LogCountDrop | None") -> None:
    """The server spans of the gate's components are spans `span_filter` keeps."""
    if drop is None or drop.gate is None:
        return
    members = {member for names in TIERS.values() for member in names}
    outside = sorted(set(drop.gate.components) - members)
    if outside:
        raise ValueError(
            f"log_count_drop.gate.components holds {outside}. Expected members of a tier "
            f"({sorted(members)}), whose server spans the evidence reader keeps"
        )


@dataclass(frozen=True)
class DetectorRules:
    """What an experiment's `[detector]` section sets for the rules this module computes:
    the normal state of the levels, the settings, the rise rules, the log share drop and the
    log count drop (None without one)."""

    normal_state: str
    settings: RuleSettings
    rises: tuple[Rise, ...]
    log_share_drop: LogShareDrop | None
    log_count_drop: "LogCountDrop | None" = None

    @classmethod
    def of_section(cls, detector: Mapping[str, Any]) -> "DetectorRules":
        """Read from `[detector]`; `ValueError` naming the key when the section holds rules
        without a form here, or sets readings, a rise window, call or tier parameters or
        tiers other than this module's: they are constants here, the values the levels were
        fitted with."""
        _check_section(detector)
        table = detector["rule_levels"]
        expected = {
            "rules": [rule.name for rule in RULES],
            "hold_readings": READINGS,
            "rise_within_minutes": RISE_WITHIN_MINUTES,
            "min_calls": MIN_CALLS,
            "pairing_minutes": PAIRING_MINUTES,
            "min_tier_spans": MIN_TIER_SPANS,
            "tiers": {tier: list(members) for tier, members in TIERS.items()},
        }
        for key, value in expected.items():
            if table.get(key) != value:
                raise ValueError(
                    f"rule_levels.{key} = {table.get(key)!r}. Expected {value!r}, the value of "
                    "ml.rule_features"
                )
        drop = detector.get("log_share_drop")
        count_drop = detector.get("log_count_drop")
        count = None if count_drop is None else LogCountDrop.of_table(count_drop)
        _check_gate_spans(count)
        return cls(
            normal_state=table["normal_state"],
            settings=RuleSettings(
                floors=table.get("floors", {}),
                static_levels=table.get("static_levels", {}),
                restart_silence_minutes=table.get("restart_silence_minutes"),
            ),
            rises=rises_of(detector["rise"]) if "rise" in detector else (),
            log_share_drop=(None if drop is None else LogShareDrop(**_drop_args(drop))),
            log_count_drop=count,
        )
