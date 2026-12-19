"""The rules explainer (`.claude/decisions/architecture.md`, 2026-12-18, "The first explainer
ranks components by the detector's rule decisions, then by calibrated cause families, and
names the reason from a fixed rule table"), behind the `Explainer` contract of
`scoring.supplied_trigger`: asked at a trigger time T with a read limit R, it reads the
telemetry available in `[T - LOOKBACK, R]` (`explainer.telemetry`) and nothing else, keeps
nothing from one call to the next, and gives `CANDIDATES` ranked candidates, each inside the
closed lists of `scoring.root_cause`, at the time T (`rules-v3`: at its onset estimate, below).

Evidence of each component of the closed list, at (T, R):
- its rules: the rules of the frozen detector (`DETECTOR_EXPERIMENT`, the rule table, the two
  rises and the log share drop of `ml.rule_features`, with its normal state of levels) that
  decided on it in `(T - TRIGGER_LEAD, R]`; none in the `FAMILIES` variant;
- its families: per cause family (`explainer.families`), how unusual the window is against
  the controls (`explainer.calibration`): `p` and `excess`.
Packet loss against latency is split by one symptom: an Apache's non-2xx lines abnormal
(`apache_errors`).

Ranking (`ranked`): components with a rule first; then by their rarest cause family (lowest
`p`), then the largest excess of their cause families, then the name. A symptom family never
ranks its own component.

Reason (`reason_of`): the first line of `RULE_REASONS` whose rules the component holds, else
its rarest family's line in `FAMILY_REASONS`, else the most frequent reason; each line gives
a likeliest and a second reason. The two splitters: heap signs (a non-heap rise, or the heap,
GC or OOM family abnormal) turn a JVM CPU load into an OOM; Apache errors turn a network
latency into a packet loss.

Candidates: `Design.D1`, the first component with its likeliest reason, then with its second
one, then the second component with its likeliest; `Design.D2`, the first three components
with their likeliest reasons.

Versions (`Version`, `VERSIONS`): everything above is `rules-v1`. `rules-v2`
(`.claude/decisions/architecture.md`, 2026-12-18, "The explainer waits 300 s and gives the
first component twice; `rules-v2` fixes two rules before the eval days") changes two things
and nothing else, both from the train-day study of 2026-12-18 (scratch `rules-v2/`):
- A rule whose run started over `Version.standing_after` before the trigger counts for
  nothing (`standing_rules`): neither the rank nor the reason. A run is the rule's decisions
  on one component, split where two consecutive ones are the detector's quiet period apart or
  more, as the detector opens a new episode. The component can still rank by its families.
- The network line's split: lost packets are retransmitted after timeouts that double, so
  the calls they slow are slowed by amounts far apart; a delay slows every call by about the
  same. On a component with at least `LossSplit.min_slow_calls` inbound calls slower than
  `LossSplit.slow_gap_ms` (`slow_call_spreads`), a q90 / q10 of their gaps at or over
  `LossSplit.spread` is a loss and under it a latency; without them, the Apache errors as in
  v1 (`loss_signs`).

`rules-v3` (`.claude/decisions/architecture.md`, 2026-12-19, "`rules-v3` estimates the onset of
the incident, states it as the candidate's time and reads from it") is `rules-v2` plus an
estimate of the onset, from the train-day study of 2026-12-19 (scratch `rules-v3/`), chosen
with the tuning days in view (its design followed the tuning days' end-to-end misses):
- The evidence of `rules-v2` at (T, R) names the first component. Its onset (`_onset`) is
  the earliest start of the held runs of its rules counted in `(T - TRIGGER_LEAD, R]`
  (`rule_onset`): a rule that decides after N readings beyond its level, from the first of
  them; a rise, from the first reading over the latest lowest point of the window it is
  measured from; a reading that stands at the end of the minute it counts, from that minute's
  start (`Holding`). Never after T, never over `Version.onset_within` before it; T when the
  first component has no rule.
- The evidence is then read again with the onset O for the trigger: the rules, the families,
  the slow calls and the standing test in `(O - TRIGGER_LEAD, O + wait]` and the families'
  reference before it, as at a trigger at O; the read limit stays R = T + wait, and O + wait
  is at most R. Every candidate's time is O.
- A known limit: read again from O, the evidence can rank first another component than the
  one whose onset O is; the candidates are then that ranking's, still at O. It happened on
  none of the 84 train triggers (43 at t0, 41 detections matched; 2026-12-19).

Every value of a version is written in its definition (`V2`, `V3`), not in a constant a later
version could share: a test pins them.
"""

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from enum import StrEnum
from typing import Any

import polars as pl

from explainer.calibration import (
    P_ABNORMAL,
    REFERENCE_SPAN,
    TRIGGER_LEAD,
    Calibration,
    hand_values,
    wait_seconds,
    window_scores,
)
from explainer.families import CAUSE_FAMILIES, Family, family_points
from explainer.telemetry import TIME, Telemetry, instant, read_telemetry
from ml.rule_features import (
    LOG_COUNT_DROP,
    LOG_SHARE_DROP,
    MINUTE,
    READINGS,
    RISE_WITHIN_MINUTES,
    RULE_BY_NAME,
    DetectorRules,
    Statistic,
    decisions,
    inbound_call_gaps,
    judged_minutes,
    kpi_filter,
    kpi_readings,
    log_count_decisions,
    log_share_decisions,
    log_share_readings,
    restarts,
    rise_decisions,
    rise_points,
    span_filter,
    trace_readings,
)
from scoring.root_cause import CANDIDATES, COMPONENTS, REASONS, Candidate
from storage.s3_client import S3Client

# The detector whose rule decisions are evidence: the frozen one (2026-12-17).
DETECTOR_EXPERIMENT = "rule-levels-v4"
# How far before a trigger the explainer reads: the reference hour of the families before the
# trigger's lead, and the history of the rules (`history_needed`), with room.
LOOKBACK = timedelta(hours=2)

CPU = "high CPU usage"
MEMORY = "high memory usage"
DISK_IO = "high disk I/O read usage"
DISK_SPACE = "high disk space usage"
JVM_CPU = "high JVM CPU load"
OOM = "JVM Out of Memory (OOM) Heap"
LATENCY = "network latency"
LOSS = "network packet loss"
if {CPU, MEMORY, DISK_IO, DISK_SPACE, JVM_CPU, OOM, LATENCY, LOSS} != set(REASONS):
    raise ImportError("The reasons of the rule table are not the closed list of root_cause")

JVM_TYPES = ("IG", "MG", "Tomcat")
JVM_CPU_TYPES = RULE_BY_NAME["jvm_cpu_high"].types  # the types with a JVM CPU load series
HEAP_FAMILIES = (Family.HEAP, Family.GC_LOG, Family.OOM_LOG)

Reasons = tuple[str, str]  # the likeliest, then the second


class Source(StrEnum):
    """What ranks the components: the detector's rule decisions then the families, or the
    families alone (a variant that owes nothing to the detector's history)."""

    RULES = "rules"
    FAMILIES = "families"


class Design(StrEnum):
    D1 = "D1"
    D2 = "D2"


@dataclass(frozen=True)
class ComponentEvidence:
    """Of one component at one (trigger, read limit): the rules that decided on it, the `p`
    and `excess` of each of its cause families with controls, and the q90 / q10 of its slow
    inbound calls (None: too few slow calls, or not read)."""

    component: str
    rules: frozenset[str] = frozenset()
    p: Mapping[str, float] = field(default_factory=dict)
    excess: Mapping[str, float] = field(default_factory=dict)
    slow_call_spread: float | None = None

    @property
    def kind(self) -> str:
        return self.component.rstrip("0123456789")

    def abnormal(self, family: Family) -> bool:
        return self.p.get(family.value, 1.0) <= P_ABNORMAL

    @property
    def min_p(self) -> float:
        return min(self.p.values(), default=1.0)

    @property
    def max_excess(self) -> float:
        return max(self.excess.values(), default=0.0)

    @property
    def top_family(self) -> str | None:
        """The rarest family: lowest p, then largest excess, then name."""
        return min(self.p, key=lambda f: (self.p[f], -self.excess.get(f, 0.0), f), default=None)

    @property
    def heap_signs(self) -> bool:
        return "nonheap_rise" in self.rules or any(map(self.abnormal, HEAP_FAMILIES))


def _jvm_load(evidence: ComponentEvidence, loss: bool) -> Reasons:
    return (OOM, JVM_CPU) if evidence.heap_signs else (JVM_CPU, OOM)


def _memory(evidence: ComponentEvidence, loss: bool) -> Reasons:
    return MEMORY, OOM if evidence.kind in JVM_TYPES else CPU


def _memory_rise(evidence: ComponentEvidence, loss: bool) -> Reasons:
    gc_or_oom = evidence.abnormal(Family.GC_LOG) or evidence.abnormal(Family.OOM_LOG)
    if evidence.kind == "Tomcat" and gc_or_oom:
        return OOM, MEMORY
    return _memory(evidence, loss)


def _cpu(evidence: ComponentEvidence, loss: bool) -> Reasons:
    return CPU, JVM_CPU if evidence.kind in JVM_CPU_TYPES else MEMORY


def _network(evidence: ComponentEvidence, loss: bool) -> Reasons:
    """`loss`: the signs of lost packets of the version (`loss_signs`)."""
    return (LOSS, LATENCY) if loss else (LATENCY, LOSS)


def _fixed(reasons: Reasons) -> Callable[[ComponentEvidence, bool], Reasons]:
    return lambda evidence, loss: reasons


# The second argument: whether the component shows signs of lost packets (`loss_signs`).
ReasonRule = Callable[[ComponentEvidence, bool], Reasons]
# The rule table: the first line whose rules the component holds names its reasons.
RULE_REASONS: tuple[tuple[frozenset[str], ReasonRule], ...] = (
    (frozenset({"disk_space_rise"}), _fixed((DISK_SPACE, DISK_IO))),
    (frozenset({"disk_io_rise"}), _fixed((DISK_IO, DISK_SPACE))),
    (frozenset({"jvm_cpu_high"}), _jvm_load),
    (frozenset({"nonheap_rise"}), _fixed((OOM, MEMORY))),
    (frozenset({"memory_rise"}), _memory_rise),
    (frozenset({"cpu_high", "user_cpu_high"}), _cpu),
    (
        frozenset({"inbound_gap_high", "tier_share_low", LOG_SHARE_DROP, LOG_COUNT_DROP}),
        _network,
    ),
)
# Without a rule: the line of the component's rarest cause family.
FAMILY_REASONS: dict[Family, ReasonRule] = {
    Family.JVM_CPU: _jvm_load,
    Family.HEAP: _fixed((OOM, MEMORY)),
    Family.GC_LOG: _fixed((OOM, MEMORY)),
    Family.OOM_LOG: _fixed((OOM, MEMORY)),
    Family.JVM_RESTART: _fixed((OOM, MEMORY)),
    Family.MEMORY: _memory,
    Family.DISK_SPACE: _fixed((DISK_SPACE, DISK_IO)),
    Family.DISK_IO: _fixed((DISK_IO, DISK_SPACE)),
    Family.TRACE_GAP: _network,
    Family.TRACE_SHARE: _network,
    Family.LOG_SHARE: _network,
    Family.NET_KPI: _network,
}
# Anything else (application KPIs, MySQL and catalina logs, no evidence): the most frequent.
DEFAULT_REASONS: Reasons = (CPU, MEMORY)


def reason_of(evidence: ComponentEvidence, loss: bool) -> Reasons:
    """The likeliest and the second reason of a component (the module docstring); `loss`,
    its signs of lost packets (`loss_signs`)."""
    for rules, rule in RULE_REASONS:
        if evidence.rules & rules:
            return rule(evidence, loss)
    top = evidence.top_family
    rule = FAMILY_REASONS.get(Family(top)) if top is not None else None
    return rule(evidence, loss) if rule is not None else DEFAULT_REASONS


@dataclass(frozen=True)
class LossSplit:
    """The split of the network line by the slowed inbound calls (the module docstring)."""

    slow_gap_ms: float  # a call slower than this is slow
    min_slow_calls: int  # fewer slow calls give no spread
    spread: float  # a q90 / q10 of the slow calls at or over this is a loss


@dataclass(frozen=True)
class Version:
    """What separates the passes of the rules explainer (the module docstring); None: the
    change is not made. `tuning_in_view`: the version was chosen with the tuning days in view,
    so its number on them is a chosen one."""

    name: str
    standing_after: timedelta | None  # a rule whose run started longer before counts for nothing
    loss_split: LossSplit | None
    tuning_in_view: bool
    # The onset is estimated and read from, at most this long before the trigger.
    onset_within: timedelta | None = None


V1 = Version("rules-v1", None, None, tuning_in_view=False)
# From the train days (scratch `rules-v2/`, 2026-12-18), then measured once on the tuning days.
V2 = Version(
    "rules-v2",
    # On train, 0 of the 43 incidents' rule runs started before t0 and no run of any rule
    # lasted over 14 minutes: a run already raised 15 minutes at the trigger is longer than any.
    standing_after=timedelta(minutes=15),
    loss_split=LossSplit(
        # An inbound call's normal gap is 1 to 4 ms; a delay or a loss puts it in seconds.
        slow_gap_ms=1000.0,
        # The train packet loss on MG02 has exactly 5 slow calls at 300 s: the level keeps it.
        min_slow_calls=5,
        # q90 / q10 of the slow calls at 300 s on train: 1.01 to 2.68 on the 4 latency incidents
        # with 5 slow calls or more (Tomcat03, 4 calls: 1.00; 2 others, none), 4.10 to 12.70 on
        # 3 of the 4 packet losses (the Apache one, none); the level sits between.
        spread=3.0,
    ),
    tuning_in_view=True,
)
# From the train days (scratch `rules-v3/`, 2026-12-19), then measured once on the tuning days.
V3 = Version(
    "rules-v3",
    standing_after=timedelta(minutes=15),
    loss_split=LossSplit(slow_gap_ms=1000.0, min_slow_calls=5, spread=3.0),
    tuning_in_view=True,
    # The standing test (`standing_after`) is placed at the trigger in the first reading and
    # at the onset O in the second: there a run counts unless it started over 15 minutes
    # before O, up to 30 before the trigger. The onset is at most 15 minutes before the
    # trigger; on train none was over 3, so this bounds what is read and decided nothing there.
    onset_within=timedelta(minutes=15),
)
VERSIONS = {version.name: version for version in (V1, V2, V3)}


def loss_signs(evidence: ComponentEvidence, apache_errors: bool, version: Version) -> bool:
    """Whether `evidence`'s component shows lost packets: in v1, an Apache's errors; in v2, its
    slow calls' spread when it has one, else the Apache errors."""
    spread, split = evidence.slow_call_spread, version.loss_split
    if split is None or spread is None:
        return apache_errors
    return spread >= split.spread


def ranked(evidence: Sequence[ComponentEvidence]) -> list[ComponentEvidence]:
    """Rules first, then the lowest p, the largest excess, the name."""
    return sorted(evidence, key=lambda e: (not e.rules, e.min_p, -e.max_excess, e.component))


def candidate_pairs(
    evidence: Sequence[ComponentEvidence], apache_errors: bool, design: Design, version: Version
) -> list[tuple[str, str]]:
    """At most `CANDIDATES` (component, reason), ranked (the module docstring)."""

    def reasons(e: ComponentEvidence) -> Reasons:
        return reason_of(e, loss_signs(e, apache_errors, version))

    order = ranked(evidence)
    if design is Design.D2:
        return [(e.component, reasons(e)[0]) for e in order[:CANDIDATES]]
    first, *others = order
    likeliest, second = reasons(first)
    pairs = [(first.component, likeliest), (first.component, second)]
    pairs += [(e.component, reasons(e)[0]) for e in others[:1]]
    return pairs


def component_evidence(
    judged: pl.DataFrame, fired: Mapping[str, frozenset[str]], spreads: Mapping[str, float]
) -> tuple[list[ComponentEvidence], bool]:
    """The evidence of every component of the closed list, from the calibrated families
    (`Calibration.judge`), the rules that decided per component and the slow-call spreads per
    component (`slow_call_spreads`); and whether an Apache's errors are abnormal."""
    p: dict[str, dict[str, float]] = {component: {} for component in COMPONENTS}
    excess: dict[str, dict[str, float]] = {component: {} for component in COMPONENTS}
    apache_errors = False
    for component, family, _score, p_value, excess_value in judged.iter_rows():
        if family == Family.LOG_ERRORS and component.startswith("apache"):
            apache_errors |= p_value <= P_ABNORMAL
        if component in p and family in CAUSE_FAMILIES:
            p[component][family] = p_value
            excess[component][family] = excess_value
    evidence = [
        ComponentEvidence(c, fired.get(c, frozenset()), p[c], excess[c], spreads.get(c))
        for c in COMPONENTS
    ]
    return evidence, apache_errors


def history_needed(detector: DetectorRules) -> timedelta:
    """How far before the trigger the evidence reaches: the reference span of the families,
    the restart silence, the log share drop's prior with its readings, a rise's window, the
    log count drop's window of minutes; each before the trigger's lead. A value rule's
    readings come every minute or so."""
    spans = [REFERENCE_SPAN]
    if detector.settings.restart_silence_minutes is not None:
        spans.append(timedelta(minutes=detector.settings.restart_silence_minutes))
    drop = detector.log_share_drop
    if drop is not None:
        spans.append(timedelta(minutes=drop.prior_minutes + drop.hold_readings))
    count = detector.log_count_drop
    if count is not None:
        # The window of judged minutes before a minute, and the minute itself.
        spans.append(timedelta(minutes=count.window_minutes + 1))
    spans += [timedelta(minutes=rise.within_minutes) for rise in detector.rises]
    return TRIGGER_LEAD + max(spans)


def table_readings(telemetry: Telemetry) -> pl.DataFrame:
    """The readings of the rule table on `telemetry` (`ml.rule_features.READINGS_SCHEMA`)."""
    return pl.concat(
        [
            kpi_readings(telemetry.container.filter(kpi_filter())),
            trace_readings(telemetry.spans.filter(span_filter())),
        ]
    ).sort("rule", "component", "series", "at")


DECIDED = ["rule", "component", "series", "at"]


def detector_decisions(
    telemetry: Telemetry, levels: pl.DataFrame, detector: DetectorRules
) -> pl.DataFrame:
    """`rule`, `component`, `series`, `at`: every decision of the detector's rules on
    `telemetry` (`ml.rule_features`), the levels `levels` (`component`, `series`, `level`)."""
    container = telemetry.container
    frames = [
        decisions(table_readings(telemetry), levels, detector.settings, restarts(container)),
        rise_decisions(container, detector.rises),
    ]
    drop = detector.log_share_drop
    if drop is not None:
        frames.append(log_share_decisions(log_share_readings(telemetry.logs, drop), drop))
    count = detector.log_count_drop
    if count is not None:
        frames.append(log_count_decisions(telemetry.logs, telemetry.spans, count, telemetry.window))
    return pl.concat([frame.select(DECIDED) for frame in frames])


READ = [*DECIDED, "value"]


def decision_readings(telemetry: Telemetry, detector: DetectorRules) -> pl.DataFrame:
    """`rule`, `component`, `series`, `at`, `value`: every reading a rule of `detector` can
    decide at on `telemetry`, as `detector_decisions` reads them; for the log count drop, the end
    of each minute it judges (value 0), on each of its components. Sorted by rule, component,
    series and time."""
    frames = [table_readings(telemetry).select(READ)]
    frames += [
        rise_points(telemetry.container, rise).select(pl.lit(rise.name).alias("rule"), *READ[1:])
        for rise in detector.rises
    ]
    drop = detector.log_share_drop
    if drop is not None:
        frames.append(log_share_readings(telemetry.logs, drop).select(READ))
    count = detector.log_count_drop
    if count is not None:
        ends = pl.DataFrame({"at": judged_minutes(telemetry.window) + MINUTE})
        components = pl.DataFrame({"component": list(count.components)})
        frames.append(
            components.join(ends, how="cross").select(
                pl.lit(LOG_COUNT_DROP).alias("rule"),
                "component",
                pl.lit(count.series).alias("series"),
                pl.col("at").cast(TIME),
                pl.lit(0.0).alias("value"),
            )
        )
    return pl.concat(frames).sort("rule", "component", "series", "at")


@dataclass(frozen=True)
class Holding:
    """How a rule comes to decide, read back to the start of its run (`rule_onset`)."""

    readings: int  # it decides at the last of this many readings beyond its level; 1: at one
    rise_within: timedelta | None  # a rise: the window its lowest point is taken from
    minute_end: bool  # its readings stand at the end of the minute they count


def holding(rule: str, detector: DetectorRules) -> Holding:
    """How `rule`, a rule of `detector` (`ml.rule_features`), decides. Raises `ValueError`
    for a rule it does not hold."""
    spec = RULE_BY_NAME.get(rule)
    if spec is not None and spec.statistic is Statistic.RISE:
        return Holding(1, timedelta(minutes=RISE_WITHIN_MINUTES), minute_end=False)
    if spec is not None:
        return Holding(READINGS, None, minute_end=spec.reads_traces)
    rise = next((rise for rise in detector.rises if rise.name == rule), None)
    if rise is not None:
        return Holding(1, timedelta(minutes=rise.within_minutes), minute_end=False)
    drop = detector.log_share_drop
    if rule == LOG_SHARE_DROP and drop is not None:
        return Holding(drop.hold_readings, None, minute_end=True)
    if rule == LOG_COUNT_DROP and detector.log_count_drop is not None:
        return Holding(1, None, minute_end=True)
    raise ValueError(f"Rule {rule!r}: expected a rule of {detector.normal_state}'s detector")


def rule_onset(
    kind: Holding,
    readings: Sequence[tuple[datetime, float]],
    decided: Collection[datetime],
    first: datetime,
) -> datetime:
    """Where the run of one series' decision `first` started: `readings` are its (time,
    value), in order, `decided` the times of its decisions. The streak of decided readings
    `first` belongs to is walked back to its first; a rise then starts at the first reading over
    the latest lowest point of its window before it, any other rule at the first of the
    `kind.readings` readings it held, less a minute when they stand at its end."""
    times = [time for time, _ in readings]
    values = [value for _, value in readings]
    i = times.index(first)
    while i > 0 and times[i - 1] in decided:
        i -= 1
    if kind.rise_within is not None:
        since = times[i] - kind.rise_within
        window = [j for j in range(i) if times[j] >= since]
        low = min((values[j] for j in window), default=None)
        latest = max((j for j in window if values[j] == low), default=i - 1)
        return times[latest + 1]
    start = times[max(i - (kind.readings - 1), 0)]
    return start - MINUTE if kind.minute_end else start


def slow_call_spreads(
    spans: pl.DataFrame, trigger_time: datetime, read_until: datetime, split: LossSplit
) -> dict[str, float]:
    """Per callee component of the inbound gap rule with at least `split.min_slow_calls` calls
    (`ml.rule_features.inbound_call_gaps`) slower than `split.slow_gap_ms` known in
    `(T - TRIGGER_LEAD, read_until]`: the q90 over the q10 of their gaps (nearest ranks)."""
    at = pl.col("at")
    gap = pl.col("gap")
    inside = (at > instant(trigger_time - TRIGGER_LEAD)) & (at <= instant(read_until))
    slow = inbound_call_gaps(spans).filter(inside & (gap > split.slow_gap_ms))
    spreads = (
        slow.group_by("component")
        .agg(
            pl.len().alias("calls"),
            (
                gap.quantile(0.9, interpolation="nearest")
                / gap.quantile(0.1, interpolation="nearest")
            ).alias("spread"),
        )
        .filter(pl.col("calls") >= split.min_slow_calls)
    )
    return dict(spreads.select("component", "spread").iter_rows())


def standing_rules(
    decided: pl.DataFrame,
    read: tuple[datetime, datetime],
    quiet: timedelta,
    standing_after: timedelta,
) -> frozenset[tuple[str, str]]:
    """The (component, rule) of `decided` (`rule`, `component`, `at`) that decided in
    `(T - TRIGGER_LEAD, R]`, `read` being (T, R), only inside runs started over
    `standing_after` before T. A run: consecutive decisions of a (component, rule) less than
    `quiet` apart; a gap of `quiet` or more starts another, as the detector opens a new
    episode (`service-anomaly-detector/src/grouping.rs`).

    The detector groups per component; a run here is per (component, rule). Per component, a
    rule raised for hours would chain into its episode the new rule an incident raises on the
    same component, and drop it with the standing one; per rule, the new one stays fresh."""
    trigger_time, read_until = read
    keys = ["component", "rule"]
    gap = pl.col("at").diff().over(keys)
    runs = decided.sort(*keys, "at").with_columns(
        ((gap >= quiet) | gap.is_null()).cum_sum().over(keys).alias("run")
    )
    onsets = runs.with_columns(pl.col("at").min().over(*keys, "run").alias("onset"))
    at = pl.col("at")
    inside = onsets.filter(
        (at > instant(trigger_time - TRIGGER_LEAD)) & (at <= instant(read_until))
    )
    fresh = pl.col("onset") >= instant(trigger_time - standing_after)
    judged = inside.group_by(keys).agg(fresh.any().alias("fresh")).filter(~pl.col("fresh"))
    return frozenset(judged.select(keys).iter_rows())


def rule_levels(rows: Sequence[tuple[str, str, str, Any]]) -> pl.DataFrame:
    """The levels (`component`, `series`, `level`) of a `rule_level.v1` version's rows."""
    return pl.DataFrame(
        [(component, series, float(payload["level"])) for component, series, _k, payload in rows],
        schema={"component": pl.String, "series": pl.String, "level": pl.Float64},
        orient="row",
    )


@dataclass(frozen=True)
class DetectorEvidence:
    """The frozen detector as the explainer reads it: its experiment, its rules, its levels,
    and the quiet period that groups its decisions (`[detector].quiet_minutes`)."""

    experiment: str
    experiment_id: str
    rules: DetectorRules
    levels: pl.DataFrame
    levels_fitted_on: tuple[date, ...]
    quiet: timedelta


@dataclass(frozen=True)
class RulesExplainer:
    s3: S3Client
    calibration: Calibration
    detector: DetectorEvidence
    source: Source = Source.RULES
    design: Design = Design.D1
    version: Version = V1

    def __post_init__(self) -> None:
        needed = history_needed(self.detector.rules)
        if self.version.standing_after is not None:
            # A run's onset is seen when a quiet period before it is read too.
            needed += self.version.standing_after + self.detector.quiet
        if self.version.onset_within is not None:
            # Every window is read from the onset, up to this long before the trigger.
            needed += self.version.onset_within
        if LOOKBACK < needed:
            raise ValueError(
                f"Lookback {LOOKBACK}: expected at least {needed}, the history the "
                f"evidence of {self.detector.experiment} needs"
            )

    @property
    def name(self) -> str:
        return self.version.name

    @property
    def title(self) -> str:
        return f"{self.name} {self.source.value} {self.design.value}"

    @property
    def estimates_onset(self) -> bool:
        """Its candidates' time is its estimate of the onset, not the trigger time."""
        return self.version.onset_within is not None

    @property
    def fitted_on(self) -> tuple[date, ...]:
        """The days its normal states were fitted on, sorted."""
        return tuple(sorted({*self.calibration.fitted_on, *self.detector.levels_fitted_on}))

    def explain(self, trigger_time: datetime, read_until: datetime) -> tuple[Candidate, ...]:
        """The candidates at `trigger_time`, from the telemetry available up to `read_until`."""
        telemetry = read_telemetry(self.s3, trigger_time - LOOKBACK, read_until)
        return self.explain_read(telemetry, trigger_time)

    def explain_read(self, telemetry: Telemetry, trigger_time: datetime) -> tuple[Candidate, ...]:
        """The candidates from `telemetry`, read up to its end, the read limit, at the trigger
        time; for a version with an onset estimate, at the onset (the module docstring)."""
        read = (trigger_time, telemetry.end)
        points = family_points(telemetry, self.calibration.counters)
        reach = self.version.onset_within
        if reach is None:
            fired = self._fired(telemetry, trigger_time)
            return _at(self._pairs(telemetry, points, fired, read), trigger_time)
        decided = self._decisions(telemetry)
        judged = self._judged(decided, read)
        first, _ = self._pairs(telemetry, points, _by_component(judged), read)[0]
        mine = judged.filter(pl.col("component") == first)
        earliest = self._onset(telemetry, mine, decided, trigger_time)
        onset = min(max(earliest, trigger_time - reach), trigger_time)
        again = (onset, onset + (telemetry.end - trigger_time))
        fired = _by_component(self._judged(decided, again))
        return _at(self._pairs(telemetry, points, fired, again), onset)

    def _pairs(
        self,
        telemetry: Telemetry,
        points: pl.DataFrame,
        fired: Mapping[str, frozenset[str]],
        read: tuple[datetime, datetime],
    ) -> list[tuple[str, str]]:
        """The ranked (component, reason) with the trigger and the end of the judged window
        `read`, the rules `fired` per component and the families' `points`; judged against the
        controls of the wait `read` spans, the same at the trigger and at the onset."""
        anchor, end = read
        judged = self.calibration.judge(
            window_scores(points, anchor, end), wait_seconds(anchor, end)
        )
        split = self.version.loss_split
        spreads = {} if split is None else slow_call_spreads(telemetry.spans, anchor, end, split)
        evidence, apache_errors = component_evidence(judged, fired, spreads)
        return candidate_pairs(evidence, apache_errors, self.design, self.version)

    def _fired(self, telemetry: Telemetry, trigger_time: datetime) -> dict[str, frozenset[str]]:
        """Per component, the rules that decided in `(T - TRIGGER_LEAD, read limit]`, but for
        the standing ones of the version (`standing_rules`)."""
        if self.source is Source.FAMILIES:
            return {}
        decided = detector_decisions(telemetry, self.detector.levels, self.detector.rules)
        return _by_component(self._judged(decided, (trigger_time, telemetry.end)))

    def _decisions(self, telemetry: Telemetry) -> pl.DataFrame:
        """The detector's decisions on `telemetry` (`detector_decisions`); none for the
        `FAMILIES` source."""
        if self.source is Source.FAMILIES:
            schema = {"rule": pl.String, "component": pl.String, "series": pl.String, "at": TIME}
            return pl.DataFrame(schema=schema)
        return detector_decisions(telemetry, self.detector.levels, self.detector.rules)

    def _judged(self, decided: pl.DataFrame, read: tuple[datetime, datetime]) -> pl.DataFrame:
        """The decisions of `decided` in `(T - TRIGGER_LEAD, R]`, `read` being (T, R), but for
        the standing ones of the version (`standing_rules`)."""
        trigger_time, read_until = read
        after = pl.col("at") > instant(trigger_time - TRIGGER_LEAD)
        inside = decided.filter(after & (pl.col("at") <= instant(read_until)))
        standing = self.version.standing_after
        if standing is None:
            return inside
        dropped = standing_rules(decided, read, self.detector.quiet, standing)
        is_standing = pl.struct("component", "rule").is_in(
            [{"component": c, "rule": r} for c, r in dropped]
        )
        return inside.filter(~is_standing)

    def _onset(
        self,
        telemetry: Telemetry,
        mine: pl.DataFrame,
        decided: pl.DataFrame,
        trigger_time: datetime,
    ) -> datetime:
        """The earliest start of the runs of the first component's decisions `mine` (`_judged`),
        each read back on its series' readings and its decisions in `decided`; the trigger time
        when `mine` is empty. `explain_read` bounds it to `onset_within` before the trigger and
        never after it (the module docstring)."""
        if mine.is_empty():
            return trigger_time
        readings = decision_readings(telemetry, self.detector.rules)
        firsts = mine.group_by("rule", "component", "series").agg(pl.col("at").min())
        onsets = []
        for rule, component, series, first in firsts.iter_rows():
            key = (
                (pl.col("rule") == rule)
                & (pl.col("component") == component)
                & (pl.col("series") == series)
            )
            own = readings.filter(key)
            onsets.append(
                rule_onset(
                    holding(rule, self.detector.rules),
                    list(own.select("at", "value").iter_rows()),
                    set(decided.filter(key)["at"].to_list()),
                    first,
                )
            )
        return min(onsets)

    def params(self) -> dict[str, Any]:
        """What it is, as MLflow params."""
        return {
            "explainer.name": self.name,
            "explainer.source": self.source.value,
            "explainer.design": self.design.value,
            "explainer.calibration_version": self.calibration.version_id,
            "explainer.calibration_days": _days(self.calibration.fitted_on),
            "explainer.detector_experiment": self.detector.experiment,
            "explainer.detector_experiment_id": self.detector.experiment_id,
            "explainer.rule_levels_version": self.detector.rules.normal_state,
            "explainer.rule_levels_days": _days(self.detector.levels_fitted_on),
            "explainer.fitted_on_days": _days(self.fitted_on),
            "explainer.lookback_s": LOOKBACK.total_seconds(),
            "explainer.reads_telemetry": True,
            **{f"explainer.hand.{key}": value for key, value in hand_values().items()},
            **self._version_params(),
        }

    def _version_params(self) -> dict[str, Any]:
        """The values of the changes of the version; none for rules-v1."""
        version, params = self.version, {}
        if version.standing_after is not None:
            params["explainer.standing_after_s"] = version.standing_after.total_seconds()
            params["explainer.run_quiet_s"] = self.detector.quiet.total_seconds()
        split = version.loss_split
        if split is not None:
            params["explainer.slow_gap_ms"] = split.slow_gap_ms
            params["explainer.min_slow_calls"] = split.min_slow_calls
            params["explainer.loss_spread"] = split.spread
        if version.onset_within is not None:
            params["explainer.onset_within_s"] = version.onset_within.total_seconds()
        return params

    def describe(self) -> str:
        """One line for the result table."""
        rules = (
            f"the rule decisions of {self.detector.experiment} "
            f"({self.detector.rules.normal_state}) then "
            if self.source is Source.RULES
            else ""
        )
        return (
            f"Explainer {self.name}, source {self.source.value}, design {self.design.value}: "
            f"{rules}the cause families calibrated by {self.calibration.version_id} "
            f"(fitted on {_days(self.calibration.fitted_on)}); reads the telemetry from "
            f"{LOOKBACK.total_seconds() / 60:.0f} min before the trigger to its read limit"
            f"{self._version_text()}"
        )

    def _version_text(self) -> str:
        version, text = self.version, ""
        if version.standing_after is not None:
            minutes = version.standing_after.total_seconds() / 60
            text += (
                f"; a rule run that started over {minutes:.0f} min before the trigger ranks nothing"
            )
        split = version.loss_split
        if split is not None:
            text += (
                f"; packet loss against latency by the q90/q10 of the inbound calls slower than "
                f"{split.slow_gap_ms:.0f} ms ({split.min_slow_calls} or more; a loss at "
                f"{split.spread} or over), else by the Apache errors"
            )
        if version.onset_within is not None:
            reach = version.onset_within.total_seconds() / 60
            text += (
                "; the time is the onset, the first held reading of the first component's rules "
                "(a rise: the first reading over its lowest point), at most the trigger and at "
                f"most {reach:.0f} min before it; the windows are placed from the onset, the "
                "judged one up to the onset plus the wait"
            )
        return text


def _by_component(judged: pl.DataFrame) -> dict[str, frozenset[str]]:
    """Per component, the rules of `judged` decisions."""
    grouped = judged.group_by("component").agg(pl.col("rule").unique())
    return {component: frozenset(rules) for component, rules in grouped.iter_rows()}


def _at(pairs: Sequence[tuple[str, str]], time: datetime) -> tuple[Candidate, ...]:
    return tuple(Candidate(component, reason, time) for component, reason in pairs)


def _days(days: Sequence[date]) -> str:
    return ",".join(str(day) for day in days)
