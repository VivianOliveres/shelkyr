"""The rules explainer (`.claude/decisions/architecture.md`, 2026-12-18, "The first explainer
ranks components by the detector's rule decisions, then by calibrated cause families, and
names the reason from a fixed rule table"), behind the `Explainer` contract of
`scoring.supplied_trigger`: asked at a trigger time T with a read limit R, it reads the
telemetry available in `[T - LOOKBACK, R]` (`explainer.telemetry`) and nothing else, keeps
nothing from one call to the next, and gives `CANDIDATES` ranked candidates, each inside the
closed lists of `scoring.root_cause`, at the time T.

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
"""

from collections.abc import Callable, Mapping, Sequence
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
from explainer.telemetry import Telemetry, instant, read_telemetry
from ml.rule_features import (
    LOG_COUNT_DROP,
    LOG_SHARE_DROP,
    RULE_BY_NAME,
    DetectorRules,
    decisions,
    kpi_filter,
    kpi_readings,
    log_count_decisions,
    log_share_decisions,
    log_share_readings,
    restarts,
    rise_decisions,
    span_filter,
    trace_readings,
)
from scoring.root_cause import CANDIDATES, COMPONENTS, REASONS, Candidate
from storage.s3_client import S3Client

NAME = "rules-v1"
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
    """Of one component at one (trigger, read limit): the rules that decided on it, and the
    `p` and `excess` of each of its cause families with controls."""

    component: str
    rules: frozenset[str] = frozenset()
    p: Mapping[str, float] = field(default_factory=dict)
    excess: Mapping[str, float] = field(default_factory=dict)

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


def _jvm_load(evidence: ComponentEvidence, apache_errors: bool) -> Reasons:
    return (OOM, JVM_CPU) if evidence.heap_signs else (JVM_CPU, OOM)


def _memory(evidence: ComponentEvidence, apache_errors: bool) -> Reasons:
    return MEMORY, OOM if evidence.kind in JVM_TYPES else CPU


def _memory_rise(evidence: ComponentEvidence, apache_errors: bool) -> Reasons:
    gc_or_oom = evidence.abnormal(Family.GC_LOG) or evidence.abnormal(Family.OOM_LOG)
    if evidence.kind == "Tomcat" and gc_or_oom:
        return OOM, MEMORY
    return _memory(evidence, apache_errors)


def _cpu(evidence: ComponentEvidence, apache_errors: bool) -> Reasons:
    return CPU, JVM_CPU if evidence.kind in JVM_CPU_TYPES else MEMORY


def _network(evidence: ComponentEvidence, apache_errors: bool) -> Reasons:
    """Lost packets end in failed requests at the Apaches; a delay alone in slow ones."""
    return (LOSS, LATENCY) if apache_errors else (LATENCY, LOSS)


def _fixed(reasons: Reasons) -> Callable[[ComponentEvidence, bool], Reasons]:
    return lambda evidence, apache_errors: reasons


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


def reason_of(evidence: ComponentEvidence, apache_errors: bool) -> Reasons:
    """The likeliest and the second reason of a component (the module docstring)."""
    for rules, rule in RULE_REASONS:
        if evidence.rules & rules:
            return rule(evidence, apache_errors)
    top = evidence.top_family
    rule = FAMILY_REASONS.get(Family(top)) if top is not None else None
    return rule(evidence, apache_errors) if rule is not None else DEFAULT_REASONS


def ranked(evidence: Sequence[ComponentEvidence]) -> list[ComponentEvidence]:
    """Rules first, then the lowest p, the largest excess, the name."""
    return sorted(evidence, key=lambda e: (not e.rules, e.min_p, -e.max_excess, e.component))


def candidate_pairs(
    evidence: Sequence[ComponentEvidence], apache_errors: bool, design: Design
) -> list[tuple[str, str]]:
    """At most `CANDIDATES` (component, reason), ranked (the module docstring)."""
    order = ranked(evidence)
    if design is Design.D2:
        return [(e.component, reason_of(e, apache_errors)[0]) for e in order[:CANDIDATES]]
    first, *others = order
    likeliest, second = reason_of(first, apache_errors)
    pairs = [(first.component, likeliest), (first.component, second)]
    pairs += [(e.component, reason_of(e, apache_errors)[0]) for e in others[:1]]
    return pairs


def component_evidence(
    judged: pl.DataFrame, fired: Mapping[str, frozenset[str]]
) -> tuple[list[ComponentEvidence], bool]:
    """The evidence of every component of the closed list, from the calibrated families
    (`Calibration.judge`) and the rules that decided per component; and whether an Apache's
    errors are abnormal."""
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
        ComponentEvidence(c, fired.get(c, frozenset()), p[c], excess[c]) for c in COMPONENTS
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


def detector_decisions(
    telemetry: Telemetry, levels: pl.DataFrame, detector: DetectorRules
) -> pl.DataFrame:
    """`rule`, `component`, `at`: every decision of the detector's rules on `telemetry`
    (`ml.rule_features`), the levels `levels` (`component`, `series`, `level`)."""
    container = telemetry.container
    readings = pl.concat(
        [
            kpi_readings(container.filter(kpi_filter())),
            trace_readings(telemetry.spans.filter(span_filter())),
        ]
    ).sort("rule", "component", "series", "at")
    frames = [
        decisions(readings, levels, detector.settings, restarts(container)),
        rise_decisions(container, detector.rises),
    ]
    drop = detector.log_share_drop
    if drop is not None:
        frames.append(log_share_decisions(log_share_readings(telemetry.logs, drop), drop))
    count = detector.log_count_drop
    if count is not None:
        frames.append(log_count_decisions(telemetry.logs, telemetry.spans, count, telemetry.window))
    return pl.concat([frame.select("rule", "component", "at") for frame in frames])


def rule_levels(rows: Sequence[tuple[str, str, str, Any]]) -> pl.DataFrame:
    """The levels (`component`, `series`, `level`) of a `rule_level.v1` version's rows."""
    return pl.DataFrame(
        [(component, series, float(payload["level"])) for component, series, _k, payload in rows],
        schema={"component": pl.String, "series": pl.String, "level": pl.Float64},
        orient="row",
    )


@dataclass(frozen=True)
class DetectorEvidence:
    """The frozen detector as the explainer reads it: its experiment, its rules, its levels."""

    experiment: str
    experiment_id: str
    rules: DetectorRules
    levels: pl.DataFrame
    levels_fitted_on: tuple[date, ...]


@dataclass(frozen=True)
class RulesExplainer:
    s3: S3Client
    calibration: Calibration
    detector: DetectorEvidence
    source: Source = Source.RULES
    design: Design = Design.D1
    name: str = NAME

    def __post_init__(self) -> None:
        needed = history_needed(self.detector.rules)
        if LOOKBACK < needed:
            raise ValueError(
                f"Lookback {LOOKBACK}: expected at least {needed}, the history the "
                f"evidence of {self.detector.experiment} needs"
            )

    @property
    def title(self) -> str:
        return f"{self.name} {self.source.value} {self.design.value}"

    @property
    def fitted_on(self) -> tuple[date, ...]:
        """The days its normal states were fitted on, sorted."""
        return tuple(sorted({*self.calibration.fitted_on, *self.detector.levels_fitted_on}))

    def explain(self, trigger_time: datetime, read_until: datetime) -> tuple[Candidate, ...]:
        """The candidates at `trigger_time`, from the telemetry available up to `read_until`."""
        telemetry = read_telemetry(self.s3, trigger_time - LOOKBACK, read_until)
        return self.explain_read(telemetry, trigger_time)

    def explain_read(self, telemetry: Telemetry, trigger_time: datetime) -> tuple[Candidate, ...]:
        """The candidates from `telemetry`, read up to its end, the read limit."""
        read_until = telemetry.end
        wait_s = wait_seconds(trigger_time, read_until)
        points = family_points(telemetry, self.calibration.counters)
        judged = self.calibration.judge(window_scores(points, trigger_time, read_until), wait_s)
        evidence, apache_errors = component_evidence(judged, self._fired(telemetry, trigger_time))
        pairs = candidate_pairs(evidence, apache_errors, self.design)
        return tuple(Candidate(component, reason, trigger_time) for component, reason in pairs)

    def _fired(self, telemetry: Telemetry, trigger_time: datetime) -> dict[str, frozenset[str]]:
        """Per component, the rules that decided in `(T - TRIGGER_LEAD, read limit]`."""
        if self.source is Source.FAMILIES:
            return {}
        decided = detector_decisions(telemetry, self.detector.levels, self.detector.rules)
        after = pl.col("at") > instant(trigger_time - TRIGGER_LEAD)
        inside = decided.filter(after & (pl.col("at") <= instant(telemetry.end)))
        grouped = inside.group_by("component").agg(pl.col("rule").unique())
        return {component: frozenset(rules) for component, rules in grouped.iter_rows()}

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
        }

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
        )


def _days(days: Sequence[date]) -> str:
    return ",".join(str(day) for day in days)
