"""Detection scoring: the ONE definition of the detection metrics.

The replayer, the backtest and every report import it (`rca-evaluation` rules 6, 7, 8 and 12;
`.claude/decisions/evaluation.md`, 2026-11-25 and 2026-11-30). Pure: incidents, detections
and the replayed window in; one verdict per detection, one outcome per incident and the
metrics out. It reads no label itself: the incidents arrive as `Incident` values.

- The detection window of an incident is `[t0 - WINDOW_BEFORE_T0, t0 + WINDOW_AFTER_T0]`,
  both bounds included. There is no merge gap: every detection row is one detection.
- Detections are taken in order of `detected_at`, then `sequence`. Each is exactly one of: a
  match (it goes to the earliest incident not yet matched whose window contains it), a
  duplicate (inside at least one window, every such incident already matched), a false
  positive (outside every window). The component of a detection is never read here.
- An incident is scored when its t0 is inside the replayed window `[start, end)`. An incident
  whose t0 is outside it but whose detection window reaches into it (an edge incident) takes
  part in the matching, so a detection it explains is not a false positive; it is not
  counted among the incidents. The part of a detection window outside the replay is outside
  the replay: neither detection window nor normal period.
- The normal period is the replayed window minus the union of the detection windows.

A metric with no defined value (a rate over zero incidents, a delay with no detection, a
rate per hour of an empty normal period) is absent from `metrics` and named in `undefined`
with the reason: never a silent 0.
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any

import numpy as np

from ml.evaluation import bootstrap_ci
from replayer.window import ReplayWindow

WINDOW_BEFORE_T0 = timedelta(minutes=1)
WINDOW_AFTER_T0 = timedelta(minutes=15)
# The interval of the detection rate: a percentile bootstrap resampled by incident.
BOOTSTRAP_SEED = 42
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_CONFIDENCE = 0.95
# numpy's default, named so that the logged parameter is the one used.
DELAY_QUANTILE_METHOD = "linear"
DELAY_QUANTILES = {"median": 0.5, "p90": 0.9}
_HOUR = timedelta(hours=1)


class Verdict(StrEnum):
    MATCH = "match"
    DUPLICATE = "duplicate"
    FALSE_POSITIVE = "false_positive"


class DetectionOutsideReplayError(ValueError):
    """A detection time the replay never reached: the writer of the row has a bug."""


@dataclass(frozen=True, order=True)
class Incident:
    """One labelled incident. The order (t0, then component, then reason) is the order in
    which "the earliest incident not yet matched" is taken; t0 is an aware instant."""

    t0: datetime
    component: str
    reason: str

    @property
    def window_start(self) -> datetime:
        return self.t0 - WINDOW_BEFORE_T0

    @property
    def window_end(self) -> datetime:
        """Included."""
        return self.t0 + WINDOW_AFTER_T0

    def window_contains(self, moment: datetime) -> bool:
        return self.window_start <= moment <= self.window_end


@dataclass(frozen=True)
class Detection:
    """One `detection` row. `stage` and `component` are carried to the audit only."""

    sequence: int
    detected_at: datetime
    stage: str
    component: str | None


@dataclass(frozen=True)
class DetectionVerdict:
    detection: Detection
    verdict: Verdict
    incident: Incident | None  # the incident matched; None for a duplicate or a false positive
    within: tuple[Incident, ...]  # every incident whose window contains it, earliest first


@dataclass(frozen=True)
class IncidentOutcome:
    incident: Incident
    scored: bool  # t0 inside the replayed window; False for an edge incident
    window_cut: bool  # part of its detection window lies outside the replay
    match: Detection | None

    @property
    def delay(self) -> timedelta | None:
        """Detection delay: the matched detection's time minus t0, negative when earlier."""
        return None if self.match is None else self.match.detected_at - self.incident.t0


@dataclass(frozen=True)
class DetectionScore:
    window: ReplayWindow
    verdicts: tuple[DetectionVerdict, ...]  # in matching order
    outcomes: tuple[IncidentOutcome, ...]  # scored and edge incidents, earliest first
    metrics: dict[str, float]  # numbers only: goes to `mlflow.log_metrics` as it is
    undefined: dict[str, str]  # metric name -> why it has no value


def score_detections(
    incidents: Sequence[Incident], detections: Sequence[Detection], window: ReplayWindow
) -> DetectionScore:
    """Score the detections of one replay run against the incidents that bear on its window.

    `incidents` may hold incidents far from the window: only those whose detection window
    reaches into it are kept. Raises `DetectionOutsideReplayError` for a detection outside
    `[start, end)`.
    """
    _require_inside(detections, window)
    relevant = sorted(incident for incident in incidents if _reaches(incident, window))
    verdicts, matched = _match(relevant, detections)
    outcomes = tuple(
        IncidentOutcome(
            incident=incident,
            scored=window.start <= incident.t0 < window.end,
            window_cut=incident.window_start < window.start or incident.window_end >= window.end,
            match=matched.get(position),
        )
        for position, incident in enumerate(relevant)
    )
    metrics, undefined = _metrics(verdicts, outcomes, window)
    return DetectionScore(window, verdicts, outcomes, metrics, undefined)


def match_detections(
    incidents: Sequence[Incident], detections: Sequence[Detection]
) -> tuple[DetectionVerdict, ...]:
    """One verdict per detection, in the order of `detected_at`, then `sequence`."""
    return _match(sorted(incidents), detections)[0]


def _match(
    ordered: list[Incident], detections: Sequence[Detection]
) -> tuple[tuple[DetectionVerdict, ...], dict[int, Detection]]:
    """The verdicts, and the matched detection of each incident by its position in `ordered`
    (sorted): two equal labels stay two incidents."""
    matched: dict[int, Detection] = {}
    verdicts = []
    for detection in sorted(detections, key=lambda d: (d.detected_at, d.sequence)):
        within = [i for i, inc in enumerate(ordered) if inc.window_contains(detection.detected_at)]
        free = [i for i in within if i not in matched]
        incidents_within = tuple(ordered[i] for i in within)
        if free:
            matched[free[0]] = detection
            verdict = DetectionVerdict(detection, Verdict.MATCH, ordered[free[0]], incidents_within)
        elif within:
            verdict = DetectionVerdict(detection, Verdict.DUPLICATE, None, incidents_within)
        else:
            verdict = DetectionVerdict(detection, Verdict.FALSE_POSITIVE, None, ())
        verdicts.append(verdict)
    return tuple(verdicts), matched


def normal_period(incidents: Sequence[Incident], window: ReplayWindow) -> timedelta:
    """The replayed window minus the union of the detection windows, cut to the window."""
    spans = sorted(
        (max(incident.window_start, window.start), min(incident.window_end, window.end))
        for incident in incidents
    )
    covered = timedelta(0)
    cursor = window.start
    for low, high in spans:
        low = max(low, cursor)
        if high > low:
            covered += high - low
            cursor = high
    return window.end - window.start - covered


def scoring_params() -> dict[str, Any]:
    """The scoring parameters, as MLflow params: the same for every experiment compared."""
    return {
        "scoring.window_before_t0_s": WINDOW_BEFORE_T0.total_seconds(),
        "scoring.window_after_t0_s": WINDOW_AFTER_T0.total_seconds(),
        "scoring.bootstrap_seed": BOOTSTRAP_SEED,
        "scoring.bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "scoring.bootstrap_confidence": BOOTSTRAP_CONFIDENCE,
        "scoring.delay_quantile_method": DELAY_QUANTILE_METHOD,
    }


def matching_record(score: DetectionScore) -> dict[str, Any]:
    """The matching as a reader audits it: every detection with its verdict, every incident
    with its outcome. Times are ISO 8601 in UTC."""
    return {
        "window": {"start": _iso(score.window.start), "end": _iso(score.window.end)},
        "detections": [_verdict_record(verdict) for verdict in score.verdicts],
        "incidents": [_outcome_record(outcome) for outcome in score.outcomes],
    }


def _require_inside(detections: Sequence[Detection], window: ReplayWindow) -> None:
    outside = [d for d in detections if not window.start <= d.detected_at < window.end]
    if outside:
        first = outside[0]
        raise DetectionOutsideReplayError(
            f"{len(outside)} detection(s) outside the replayed window [{window.start}, "
            f"{window.end}), the first: sequence {first.sequence} at {first.detected_at}. "
            "Expected a detected_at the replay clock reached"  # pragma: no mutate - error wording
        )


def _reaches(incident: Incident, window: ReplayWindow) -> bool:
    """Its detection window shares at least one instant with the replayed window."""
    return incident.window_start < window.end and incident.window_end >= window.start


def _metrics(
    verdicts: tuple[DetectionVerdict, ...],
    outcomes: tuple[IncidentOutcome, ...],
    window: ReplayWindow,
) -> tuple[dict[str, float], dict[str, str]]:
    scored = [outcome for outcome in outcomes if outcome.scored]
    edge = [outcome for outcome in outcomes if not outcome.scored]
    detected = [outcome for outcome in scored if outcome.match is not None]
    counts = Counter(verdict.verdict for verdict in verdicts)
    normal = normal_period([outcome.incident for outcome in outcomes], window)
    metrics: dict[str, float] = {
        "detection.incidents": len(scored),
        "detection.incidents_detected": len(detected),
        "detection.incidents_missed": len(scored) - len(detected),
        "detection.incidents_window_cut": sum(outcome.window_cut for outcome in scored),
        "detection.edge_incidents": len(edge),
        "detection.edge_incidents_matched": sum(outcome.match is not None for outcome in edge),
        "detection.detections": len(verdicts),
        "detection.matches": counts[Verdict.MATCH],
        "detection.duplicates": counts[Verdict.DUPLICATE],
        "detection.false_positives": counts[Verdict.FALSE_POSITIVE],
        "detection.replayed_hours": (window.end - window.start) / _HOUR,
        "detection.normal_period_hours": normal / _HOUR,
    }
    undefined: dict[str, str] = {}
    if scored:
        flags = [outcome.match is not None for outcome in scored]
        low, high = _rate_interval(flags)
        metrics |= {
            "detection.rate": len(detected) / len(scored),
            "detection.rate_ci_low": low,
            "detection.rate_ci_high": high,
        }
    else:
        no_incident = "no incident has its t0 in the replayed window"
        undefined |= dict.fromkeys(
            ("detection.rate", "detection.rate_ci_low", "detection.rate_ci_high"), no_incident
        )
    metrics |= _delays(detected, undefined)
    if normal > timedelta(0):
        metrics["detection.false_positives_per_hour"] = counts[Verdict.FALSE_POSITIVE] / (
            normal / _HOUR
        )
    else:
        undefined["detection.false_positives_per_hour"] = (
            "empty normal period: detection windows cover the whole replayed window"
        )
    return metrics, undefined


def _delays(detected: list[IncidentOutcome], undefined: dict[str, str]) -> dict[str, float]:
    """Median and 90th percentile of the delay over detected incidents only, in seconds."""
    names = {name: f"detection.delay_{name}_s" for name in DELAY_QUANTILES}
    if not detected:
        undefined |= dict.fromkeys(names.values(), "no scored incident is detected")
        return {}
    seconds = [d.total_seconds() for outcome in detected if (d := outcome.delay) is not None]
    values = np.quantile(seconds, list(DELAY_QUANTILES.values()), method=DELAY_QUANTILE_METHOD)
    return {names[name]: float(value) for name, value in zip(DELAY_QUANTILES, values, strict=True)}


def _mean_score(_labels: Any, scores: Any) -> float:
    return float(np.mean(scores))


def _rate_interval(detected: list[bool]) -> tuple[float, float]:
    """`bootstrap_ci` resamples within each class: every incident is a positive item whose
    score is 1 when detected, so there is one class, resampled by incident, and the
    detection rate is the mean score."""
    return bootstrap_ci(
        _mean_score,
        np.ones(len(detected)),
        np.asarray(detected, dtype=float),
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
        confidence=BOOTSTRAP_CONFIDENCE,
    )


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat()


def _incident_record(incident: Incident) -> dict[str, str]:
    return {
        "t0": _iso(incident.t0),
        "component": incident.component,
        "reason": incident.reason,
    }


def _verdict_record(verdict: DetectionVerdict) -> dict[str, Any]:
    detection = verdict.detection
    return {
        "sequence": detection.sequence,
        "detected_at": _iso(detection.detected_at),
        "stage": detection.stage,
        "component": detection.component,
        "verdict": verdict.verdict.value,
        "incident": None if verdict.incident is None else _incident_record(verdict.incident),
        "within": [_incident_record(incident) for incident in verdict.within],
    }


def _outcome_record(outcome: IncidentOutcome) -> dict[str, Any]:
    delay = outcome.delay
    return {
        **_incident_record(outcome.incident),
        "scored": outcome.scored,
        "window_cut": outcome.window_cut,
        "detected": outcome.match is not None,
        "matched_sequence": None if outcome.match is None else outcome.match.sequence,
        "delay_s": None if delay is None else delay.total_seconds(),
    }
