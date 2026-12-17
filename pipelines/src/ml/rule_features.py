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
- Decision: a value rule decides at a reading when that reading and the `READINGS - 1`
  readings of its series before it are all at or above its level (`above`) or at or below
  it (`below`), whatever the time between them; it decides again at each reading while it
  holds. A rise rule decides at a reading whose rise is at or above its level. A series
  without a level decides nothing. A rule firing above may have a floor, an experiment
  parameter (`[detector.rule_levels.floors]`), never a fitted value: it then compares with
  the larger of its series' level and its floor.
- A series is read by one rule: on a type, no two rules share a series
  (`tests/unit/test_ml_rule_features.py`).
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timedelta
from enum import StrEnum

import polars as pl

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
    (`steps.fit_rule_levels`); a fit concern only, the detector reads one level per series."""

    name: str
    family: str
    series: str
    types: tuple[str, ...]
    statistic: Statistic
    direction: Direction
    pooled_types: tuple[str, ...] = ()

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
    Rule(
        "tier_share_low", "network", TIER_SHARE, ("MG", "Tomcat"), Statistic.VALUE, Direction.BELOW
    ),
    Rule(
        "memory_rise",
        "memory",
        "MEMORY_MEMORY_NoCacheMemPerc",
        ALL_TYPES,
        Statistic.RISE,
        Direction.ABOVE,
    ),
    Rule(
        "nonheap_rise",
        "memory",
        "JVM_Memory_NoHeapMemoryUsed",
        ("IG", "MG"),
        Statistic.RISE,
        Direction.ABOVE,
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


def inbound_calls(spans: pl.DataFrame) -> pl.DataFrame:
    """Per callee component of the inbound gap rule and minute (`minute`, its start) with a
    call: `calls` and `gap`, the mean gap in ms."""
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
    return (
        calls.group_by(
            pl.col("cmdb_id").alias("component"),
            pl.max_horizontal("available_time", "client_at").dt.truncate("1m").alias("minute"),
        )
        .agg(
            pl.len().cast(pl.UInt32).alias("calls"),
            (pl.col("client_duration") - pl.col("duration")).mean().alias("gap"),
        )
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


def decisions(
    readings: pl.DataFrame, levels: pl.DataFrame, floors: Mapping[str, float]
) -> pl.DataFrame:
    """The decisions of every rule: `rule`, `family`, `component`, `series`, `at`, one row per
    reading that decides. `readings`: `READINGS_SCHEMA`, sorted. `levels`: `component`,
    `series`, `level`, one row per series; a series without one decides nothing. `floors`: by
    rule name, an experiment's floor (`check_floors`); a floored rule compares with the larger
    of its series' level and its floor."""
    check_floors(floors)
    keyed = (
        statistics(readings)
        .join(
            levels.select("component", "series", "level"),
            on=["component", "series"],
            how="inner",
            validate="m:1",
        )
        .sort("rule", "component", "series", "at")
    )
    frames = []
    for rule in RULES:
        of_rule = keyed.filter(pl.col("rule") == rule.name)
        if rule.direction is Direction.ABOVE:
            floor = floors.get(rule.name)
            level = pl.col("level") if floor is None else pl.col("level").clip(lower_bound=floor)
            beyond = pl.col("statistic") >= level
        else:
            beyond = pl.col("statistic") <= pl.col("level")
        if rule.statistic is Statistic.VALUE:
            held = beyond.cast(pl.UInt32).rolling_sum(READINGS).over("component", "series")
            beyond = held == READINGS
        frames.append(
            of_rule.filter(beyond.fill_null(False)).select(
                "rule", pl.lit(rule.family).alias("family"), "component", "series", "at"
            )
        )
    return pl.concat(frames).sort("at", "rule", "component", "series")
