"""Root-cause scoring: the ONE definition of the explainer's metrics (`rca-evaluation` rule 9;
`.claude/decisions/evaluation.md`, 2026-12-18, "The explainer is scored on triggers at t0").

Pure: it reads no label itself (the incidents arrive as `Incident` values) and no telemetry.
An explainer imports it for the closed lists and the candidate type without reaching the label
reader (`test_replayer_labels_guard.py`).

- **The closed lists.** `COMPONENTS` and `REASONS` are the values the labels of the Bank dataset
  use (`docs/bank-dataset.md`, "Labels"). A label outside them is refused (`UnknownLabelError`)
  rather than scored: the lists would be wrong. A candidate outside them is invalid: counted,
  right on no element, never mapped to the nearest value; it keeps its rank.
- **One incident.** An explainer gives at most `CANDIDATES` candidates, ranked; more raises
  (`TooManyCandidatesError`), none is wrong on everything. A candidate is right on the
  component and on the reason when it equals the label, on the time when it lies within
  `TIME_TOLERANCE` of t0, both bounds included (OpenRCA's tolerance), on all three when ONE
  candidate is right on each, and on component and reason together when ONE candidate is right
  on both, whatever its time (`.claude/decisions/evaluation.md`, 2026-12-19, "Component and
  reason together is a root-cause element of its own"). An element is right at top-k when a
  candidate of rank k or better is right on it.
- **The pool.** Each element at each k of `TOP_K`: a count out of the incidents, a share, and
  its interval, the percentile bootstrap of the detection rate resampled by incident
  (`scoring.detection.rate_interval`, with its seed, resamples and confidence). A share over no
  incident is absent from `metrics` and named in `undefined`, never a silent 0.
"""

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any

from scoring.detection import (
    BOOTSTRAP_CONFIDENCE,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    Incident,
    rate_interval,
)

COMPONENTS: tuple[str, ...] = (
    "apache01",
    "apache02",
    "IG01",
    "IG02",
    "MG01",
    "MG02",
    "Mysql01",
    "Mysql02",
    "Redis01",
    "Redis02",
    "Tomcat01",
    "Tomcat02",
    "Tomcat03",
    "Tomcat04",
)
REASONS: tuple[str, ...] = (
    "high CPU usage",
    "high memory usage",
    "high disk I/O read usage",
    "high disk space usage",
    "high JVM CPU load",
    "JVM Out of Memory (OOM) Heap",
    "network latency",
    "network packet loss",
)
# The explainer outputs three ranked candidates (`.claude/decisions/evaluation.md`, 2026-12-18).
CANDIDATES = 3
TIME_TOLERANCE = timedelta(minutes=1)
TOP_K = (1, CANDIDATES)
_NO_INCIDENT = "no incident is scored"


class Element(StrEnum):
    """What a candidate is scored on; `ALL`: the three on one candidate; `COMPONENT_REASON`:
    component and reason on one candidate, whatever its time. Last, so that every output of
    the first four keeps its place."""

    COMPONENT = "component"
    REASON = "reason"
    TIME = "time"
    ALL = "all"
    COMPONENT_REASON = "component_reason"


# The elements a candidate is right on together when it is right on each of these.
TOGETHER: dict[Element, frozenset[Element]] = {
    Element.ALL: frozenset({Element.COMPONENT, Element.REASON, Element.TIME}),
    Element.COMPONENT_REASON: frozenset({Element.COMPONENT, Element.REASON}),
}


class TooManyCandidatesError(ValueError):
    """An explainer gave more candidates than `CANDIDATES` for one incident."""


class UnknownLabelError(ValueError):
    """An incident whose component or reason is outside the closed lists."""


@dataclass(frozen=True)
class Candidate:
    """One root cause proposed by an explainer. `time` is an aware instant."""

    component: str
    reason: str
    time: datetime

    def __post_init__(self) -> None:
        if self.time.utcoffset() is None:
            raise ValueError(
                f"Candidate time {self.time.isoformat()} has no UTC offset. Expected an aware "
                "instant, such as the trigger time"
            )

    @property
    def valid(self) -> bool:
        """Its component and its reason are on the closed lists."""
        return self.component in COMPONENTS and self.reason in REASONS


@dataclass(frozen=True)
class IncidentResult:
    incident: Incident
    candidates: tuple[Candidate, ...]  # ranked, the first is top-1
    ranks: dict[Element, int | None]  # the rank of the first candidate right on it, from 1
    answered: bool = True  # False: the explainer had no usable answer, hence no candidate

    @property
    def invalid(self) -> int:
        return sum(not candidate.valid for candidate in self.candidates)

    def correct(self, element: Element, k: int) -> bool:
        """A candidate of rank `k` or better is right on `element`."""
        rank = self.ranks[element]
        return rank is not None and rank <= k


@dataclass(frozen=True)
class RootCauseScore:
    results: tuple[IncidentResult, ...]
    metrics: dict[str, float]  # numbers only: goes to `mlflow.log_metrics` as it is
    undefined: dict[str, str]  # metric name -> why it has no value


def require_known_label(incident: Incident) -> None:
    """Raise `UnknownLabelError` naming the value(s) of `incident` off the closed lists."""
    off = [
        repr(value)
        for value, known in ((incident.component, COMPONENTS), (incident.reason, REASONS))
        if value not in known
    ]
    if off:
        raise UnknownLabelError(
            f"Incident at {_iso(incident.t0)}: {', '.join(off)} not on the closed lists. "
            f"Expected a component of {list(COMPONENTS)} and a reason of {list(REASONS)}"
        )


def score_incident(incident: Incident, candidates: Sequence[Candidate] | None) -> IncidentResult:
    """Score one incident's ranked candidates; None, no usable answer, is scored as no candidate
    and marked. Raises `TooManyCandidatesError` for more than `CANDIDATES`, `UnknownLabelError`
    for a label off the closed lists."""
    require_known_label(incident)
    answered = candidates is not None
    candidates = candidates or ()
    if len(candidates) > CANDIDATES:
        raise TooManyCandidatesError(
            f"{len(candidates)} candidate(s) for the incident at {_iso(incident.t0)}. Expected at "
            f"most {CANDIDATES}, ranked"
        )
    right = [_right_on(candidate, incident) for candidate in candidates]
    ranks = {
        element: next((rank for rank, on in enumerate(right, start=1) if element in on), None)
        for element in Element
    }
    return IncidentResult(incident, tuple(candidates), ranks, answered)


def _right_on(candidate: Candidate, incident: Incident) -> set[Element]:
    """The elements `candidate` is right on; none for an invalid one."""
    if not candidate.valid:
        return set()
    on = set()
    if candidate.component == incident.component:
        on.add(Element.COMPONENT)
    if candidate.reason == incident.reason:
        on.add(Element.REASON)
    if abs(candidate.time - incident.t0) <= TIME_TOLERANCE:
        on.add(Element.TIME)
    return on | {together for together, parts in TOGETHER.items() if parts <= on}


def metric_name(element: Element, k: int) -> str:
    """The count of incidents right on `element` at top-`k`; its share and interval add
    `_share`, `_ci_low` and `_ci_high`."""
    return f"root_cause.{element.value}_top{k}"


def pool_results(results: Sequence[IncidentResult]) -> RootCauseScore:
    """Every metric over the incidents of `results`, computed once on the pool."""
    metrics: dict[str, float] = {
        "root_cause.incidents": len(results),
        "root_cause.candidates": sum(len(result.candidates) for result in results),
        "root_cause.invalid_candidates": sum(result.invalid for result in results),
        "root_cause.incidents_without_candidate": sum(not r.candidates for r in results),
    }
    undefined: dict[str, str] = {}
    for element in Element:
        for k in TOP_K:
            name = metric_name(element, k)
            flags = [result.correct(element, k) for result in results]
            metrics[name] = sum(flags)
            shares = (f"{name}_share", f"{name}_ci_low", f"{name}_ci_high")
            if not flags:
                undefined |= dict.fromkeys(shares, _NO_INCIDENT)
                continue
            values = (sum(flags) / len(flags), *rate_interval(flags))
            metrics |= dict(zip(shares, values, strict=True))
    return RootCauseScore(tuple(results), metrics, undefined)


def breakdown(results: Sequence[IncidentResult]) -> dict[str, dict[str, dict[str, int]]]:
    """Per reason and per component of the labels: the incidents, and the right ones per
    element at each k, as counts."""
    return {
        "reason": _counts_by(results, lambda incident: incident.reason),
        "component": _counts_by(results, lambda incident: incident.component),
    }


def _counts_by(
    results: Sequence[IncidentResult], key: Callable[[Incident], str]
) -> dict[str, dict[str, int]]:
    incidents = Counter(key(result.incident) for result in results)
    tables: dict[str, dict[str, int]] = {}
    for value, count in sorted(incidents.items()):
        mine = [result for result in results if key(result.incident) == value]
        tables[value] = {"incidents": count} | {
            metric_name(element, k).removeprefix("root_cause."): sum(
                result.correct(element, k) for result in mine
            )
            for element in Element
            for k in TOP_K
        }
    return tables


def result_record(result: IncidentResult) -> dict[str, Any]:
    """One incident as a reader audits it: its label, its candidates with their validity,
    the rank of each element. Times are ISO 8601 in UTC."""
    incident = result.incident
    return {
        "t0": _iso(incident.t0),
        "component": incident.component,
        "reason": incident.reason,
        "candidates": [
            {
                "rank": rank,
                "component": candidate.component,
                "reason": candidate.reason,
                "time": _iso(candidate.time),
                "valid": candidate.valid,
            }
            for rank, candidate in enumerate(result.candidates, start=1)
        ],
        "ranks": {element.value: rank for element, rank in result.ranks.items()},
        # Said when it is so, apart from an explainer that found no root cause.
        **({} if result.answered else {"answered": False}),
    }


def scoring_params() -> dict[str, Any]:
    """The root-cause scoring parameters, as MLflow params: the same for every explainer
    compared."""
    return {
        "root_cause.candidates": CANDIDATES,
        "root_cause.time_tolerance_s": TIME_TOLERANCE.total_seconds(),
        "root_cause.bootstrap_seed": BOOTSTRAP_SEED,
        "root_cause.bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "root_cause.bootstrap_confidence": BOOTSTRAP_CONFIDENCE,
    }


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat()
