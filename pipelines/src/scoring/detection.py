"""Detection scoring: the ONE definition of the detection metrics.

The replayer, the backtest and every report import it (`rca-evaluation` rules 6, 7, 8 and 12;
`.claude/decisions/evaluation.md`, the entries of 2026-11-25, 2026-11-30 and 2026-12-15).
Pure: incidents, detections and the replayed window in; one verdict per detection, one
outcome per incident and the metrics out. It reads no label itself: the incidents arrive as
`Incident` values.

- The detection window of an incident is `[t0 - WINDOW_BEFORE_T0, t0 + WINDOW_AFTER_T0]`,
  both bounds included. There is no merge gap: every detection row is one detection.
- Detections are taken in order of `detected_at`, then `sequence`, in two passes. First, a
  detection that names a component goes to the earliest incident not yet matched ON THAT
  COMPONENT whose window contains it. Then each detection still unmatched is exactly one of:
  a match (it goes to the earliest incident not yet matched whose window contains it,
  whatever its component), a duplicate (inside at least one window, every such incident
  already matched), a false positive (outside every window). A detection without a
  component only takes the second pass, so a run whose detections name none is matched by
  time alone, as before 2026-12-15. An incident is "found on its own component" when its
  matched detection names the incident's component; a match on another component stays a
  match.
- A replayed window holds each detection window whole or not at all: a window that cuts one
  is refused (`CutWindowError`), since the score would then depend on where it was cut. The
  incidents scored are those whose t0 is inside `[start, end)`; any other is ignored.
  Scenarios (`scoring.scenarios`) are windows valid by construction.
- An exclusion (`Exclusion`) is an unlabelled user-facing failure found in the business KPIs,
  with its window set by hand (`.claude/decisions/evaluation.md`, 2026-12-02, the last two
  entries; their file is read by `scoring.exclusions`, never by this module). A
  detection outside every detection window but inside an exclusion's window is `excluded`:
  neither a match, a duplicate nor a false positive; it earns and costs nothing. A labelled
  detection window wins where the two overlap. An exclusion is one episode however many
  labelled windows cut it, and its window may cross the replayed window's bounds: only the
  part inside counts.
- The normal period is the replayed window minus the union of the detection windows and the
  exclusion windows.
- An experiment's result pools the runs of several disjoint windows (`pool_scores`): their
  incidents, detections and normal periods, each metric then computed once on the pool by
  the same function as one run's (`.claude/decisions/evaluation.md`, 2026-12-01).
- One score per experiment is NAB's (`nab_parts`, `nab_metrics`; `.claude/decisions/
  evaluation.md`, 2026-12-02; `docs/scoring.md`), computed from the verdicts above: no
  second matching. Its false positive weight `NAB_A_FP` is the owner's decision; the weight
  at which a random detector would score 0 is reported by `scoring.calibrate_nab`.

A metric with no defined value (a rate over zero incidents, a delay with no detection, a
false positive rate over no normal period) is absent from `metrics` and named in `undefined`
with the reason: never a silent 0. The normal period is empty when the window lies inside
detection and exclusion windows (an incident scenario inside the 03-09 morning): a window
holds each closed detection window with its own end excluded, but an exclusion may cover the
rest. No detection can be a false positive there.
"""

import hashlib
import json
import math
from collections import Counter
from collections.abc import Callable, Sequence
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
# NAB's weights (Lavin and Ahmad, 2015). A_TP and A_FN: the "standard" application profile
# of NAB's `config/profiles.json` (tpWeight 1.0, fnWeight 1.0): finding an incident at the
# start of its window earns what missing it costs.
NAB_A_TP = 1.0
NAB_A_FN = 1.0
# A_FP: set to 1 by the owner (`.claude/decisions/evaluation.md`, 2026-12-02, "The false
# positive weight of the score is 1"): one false positive cancels one incident detected at
# once, the strictest weight NAB's formula allows (the paper bounds it at 1). Not the value
# at which a random detector scores 0, which `scoring.calibrate_nab` only reports. Frozen:
# never changed once a method that reads telemetry has been scored.
NAB_A_FP = 1.0
# NAB's scaled sigmoid (`nab/sweeper.py`, `scaledSigmoid`): its slope, and the relative
# position after a window beyond which a false positive costs the whole weight.
_NAB_SLOPE = 5.0
_NAB_FAR_AFTER = 3.0
_NAB_SCALE = 100.0  # the score of a perfect detector
_NO_INCIDENT = "no incident has its t0 in the replayed window"
_NO_NORMAL_PERIOD = "no normal period: the window lies inside detection and exclusion windows"


class Verdict(StrEnum):
    MATCH = "match"
    DUPLICATE = "duplicate"
    FALSE_POSITIVE = "false_positive"
    EXCLUDED = "excluded"


class ExclusionCategory(StrEnum):
    """The rule that finds the episode (`scoring.user_episodes`: `STRICT`, `LOOSE`)."""

    STRICT = "strict"
    LOOSE = "loose"


class DetectionOutsideReplayError(ValueError):
    """A detection time the replay never reached: the writer of the row has a bug."""


class CutWindowError(ValueError):
    """A replayed window whose bound falls inside an incident's detection window."""


class OverlappingWindowsError(ValueError):
    """Windows to pool that share an instant: an incident of both would count twice."""


class OverlappingExclusionsError(ValueError):
    """Two exclusions whose windows share an instant: their time would count twice."""


class MixedExclusionsError(ValueError):
    """Scores to pool that were scored with different lists of exclusions."""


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


@dataclass(frozen=True, order=True)
class Exclusion:
    """An unlabelled user-facing failure. Its window is `[first_wrong - WINDOW_BEFORE_T0,
    back_at_level + WINDOW_AFTER_T0]`, both bounds included: the margins of a detection window
    around the failure, so a late reaction to the recovery is treated as one after a t0."""

    first_wrong: datetime  # the first minute visibly wrong, an aware instant
    back_at_level: datetime  # the first minute back at level
    name: str
    category: ExclusionCategory

    @property
    def window_start(self) -> datetime:
        return self.first_wrong - WINDOW_BEFORE_T0

    @property
    def window_end(self) -> datetime:
        """Included."""
        return self.back_at_level + WINDOW_AFTER_T0

    def window_contains(self, moment: datetime) -> bool:
        return self.window_start <= moment <= self.window_end


def exclusions_version(exclusions: Sequence[Exclusion]) -> str:
    """The SHA-256 of the entries of the exclusions (name, category, first minute wrong, first
    minute back at level, in UTC), whatever the order or the comments of their file: two
    scores with the same version used the same entries. It does not cover the margins that
    turn an entry into a window (`WINDOW_BEFORE_T0`, `WINDOW_AFTER_T0`), logged beside it as
    `scoring.window_*` by `scoring_params`."""
    canonical = sorted(
        (e.name, e.category.value, _iso(e.first_wrong), _iso(e.back_at_level)) for e in exclusions
    )
    return hashlib.sha256(json.dumps(canonical).encode()).hexdigest()


@dataclass(frozen=True)
class Detection:
    """One `detection` row. `component` (None when the detector names none) is read by the
    matching's first pass; `stage` is carried to the audit only."""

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
    exclusion: Exclusion | None = None  # the exclusion of an excluded detection


@dataclass(frozen=True)
class ExclusionOutcome:
    """An exclusion as one run (or a pool) scored it: the part of its window inside the
    replayed window(s) and outside every detection window, and its excluded detections."""

    exclusion: Exclusion
    excluded_time: timedelta
    detections: int

    @property
    def detected(self) -> bool:
        return self.detections > 0


@dataclass(frozen=True)
class IncidentOutcome:
    incident: Incident
    match: Detection | None

    @property
    def delay(self) -> timedelta | None:
        """Detection delay: the matched detection's time minus t0, negative when earlier."""
        return None if self.match is None else self.match.detected_at - self.incident.t0

    @property
    def on_own_component(self) -> bool:
        """Found by a detection that names the incident's component."""
        return self.match is not None and self.match.component == self.incident.component


@dataclass(frozen=True)
class DetectionScore:
    window: ReplayWindow
    verdicts: tuple[DetectionVerdict, ...]  # by `detected_at`, then `sequence`
    outcomes: tuple[IncidentOutcome, ...]  # the incidents of the window, earliest first
    metrics: dict[str, float]  # numbers only: goes to `mlflow.log_metrics` as it is
    undefined: dict[str, str]  # metric name -> why it has no value
    nab: "NabParts"  # NAB's raw parts, the run's own: pooled by summing them
    exclusions: tuple[ExclusionOutcome, ...]  # those with excluded time in the window
    exclusions_version: str  # `exclusions_version` of the whole list it was scored with


def score_detections(
    incidents: Sequence[Incident],
    detections: Sequence[Detection],
    window: ReplayWindow,
    exclusions: Sequence[Exclusion],
) -> DetectionScore:
    """Score the detections of one replay run against the incidents of its window and the
    exclusions (the whole list: those that reach the window are applied).

    `incidents` may hold incidents far from the window: only those with t0 inside it are
    scored. Raises `CutWindowError` for a window that cuts a detection window, and
    `DetectionOutsideReplayError` for a detection outside `[start, end)`.
    """
    require_whole_detection_windows(incidents, window)
    require_disjoint_exclusions(exclusions)
    _require_inside(detections, window)
    inside = incidents_inside(incidents, window)
    verdicts, matched = _match(inside, detections, exclusions)
    outcomes = tuple(
        IncidentOutcome(incident, matched.get(position)) for position, incident in enumerate(inside)
    )
    replayed = window.end - window.start
    nab = nab_parts(inside, verdicts)
    scored = _exclusion_outcomes(inside, exclusions, verdicts, window)
    normal = _normal_period(inside, window) - sum(
        (outcome.excluded_time for outcome in scored), timedelta(0)
    )
    metrics, undefined = _metrics(verdicts, outcomes, nab, replayed, normal, scored)
    version = exclusions_version(exclusions)
    return DetectionScore(window, verdicts, outcomes, metrics, undefined, nab, scored, version)


def require_disjoint_exclusions(exclusions: Sequence[Exclusion]) -> None:
    """Raise `OverlappingExclusionsError`, naming the first two, when two exclusion windows
    share an instant (both bounds are included)."""
    ordered = sorted(exclusions)
    for earlier, later in zip(ordered, ordered[1:], strict=False):
        if later.window_start <= earlier.window_end:
            raise OverlappingExclusionsError(
                f"Exclusions {earlier.name} [{_iso(earlier.window_start)}, "
                f"{_iso(earlier.window_end)}] and {later.name} [{_iso(later.window_start)}, "
                f"{_iso(later.window_end)}] overlap. Expected disjoint "  # pragma: no mutate
                "windows: merge them into one episode"  # pragma: no mutate - error wording
            )


def _exclusion_outcomes(
    incidents: Sequence[Incident],
    exclusions: Sequence[Exclusion],
    verdicts: Sequence[DetectionVerdict],
    window: ReplayWindow,
) -> tuple[ExclusionOutcome, ...]:
    """The exclusions with some of their window inside `window` and outside every detection
    window of `incidents` (the incidents of `window`), or with an excluded detection (its last
    instant may be the window's first), earliest first."""
    labelled = [(incident.window_start, incident.window_end) for incident in incidents]
    found = Counter(v.exclusion for v in verdicts if v.exclusion is not None)
    scored = []
    for exclusion in sorted(exclusions):
        start = max(exclusion.window_start, window.start)
        end = min(exclusion.window_end, window.end)
        excluded = timedelta(0)
        if end > start:
            excluded = (end - start) - _covered((start, end), labelled)
        if excluded > timedelta(0) or found[exclusion]:
            scored.append(ExclusionOutcome(exclusion, excluded, found[exclusion]))
    return tuple(scored)


@dataclass(frozen=True)
class PooledScore:
    """The scores of several replay runs pooled into one result
    (`.claude/decisions/evaluation.md`, 2026-12-01)."""

    scores: tuple[DetectionScore, ...]  # by window start
    verdicts: tuple[DetectionVerdict, ...]  # every run's, in the order of `scores`
    outcomes: tuple[IncidentOutcome, ...]  # every run's incidents, earliest first
    metrics: dict[str, float]
    undefined: dict[str, str]
    nab: "NabParts"  # the runs' parts, summed
    exclusions: tuple[ExclusionOutcome, ...]  # one per exclusion, its runs' parts summed
    exclusions_version: str  # the one list every run was scored with


def pool_scores(scores: Sequence[DetectionScore]) -> PooledScore:
    """Pool the incidents, the detections and the normal periods of several runs, then
    compute each metric ONCE on the pool, by the function that computes one run's: a rate
    over every incident, the interval resampled over every incident, the delay quantiles over
    every detected incident, the false positives over the summed hours of normal period, NAB's
    score over the runs' parts summed (each run's false positives placed after its own
    windows). Never a mean of per-run metrics. An exclusion reached by several runs is one
    episode: detected when any run has an excluded detection in it. Raises
    `OverlappingWindowsError` for runs whose windows share an instant (their common incidents
    would count twice), and `MixedExclusionsError` for runs scored with different lists of
    exclusions."""
    if not scores:
        raise ValueError("No replay run to pool. Expected at least one score")
    ordered = sorted(scores, key=lambda score: score.window.start)
    require_disjoint_windows([("a run on", score.window) for score in ordered])
    versions = sorted({score.exclusions_version for score in ordered})
    if len(versions) > 1:
        raise MixedExclusionsError(
            f"{len(versions)} lists of exclusions among the runs to pool: "
            f"{', '.join(versions)}. Expected every run "  # pragma: no mutate - error wording
            "scored with the same list: score them again"  # pragma: no mutate - error wording
        )
    verdicts = tuple(verdict for score in ordered for verdict in score.verdicts)
    outcomes = tuple(outcome for score in ordered for outcome in score.outcomes)
    replayed = sum((score.window.end - score.window.start for score in ordered), timedelta(0))
    normal = sum(
        (_run_normal_period(score) for score in ordered),
        timedelta(0),
    )
    exclusions = _pool_exclusions([outcome for score in ordered for outcome in score.exclusions])
    nab = pool_nab_parts([score.nab for score in ordered])
    metrics, undefined = _metrics(verdicts, outcomes, nab, replayed, normal, exclusions)
    return PooledScore(
        tuple(ordered), verdicts, outcomes, metrics, undefined, nab, exclusions, versions[0]
    )


def _run_normal_period(score: DetectionScore) -> timedelta:
    labelled = _normal_period([outcome.incident for outcome in score.outcomes], score.window)
    return labelled - sum((outcome.excluded_time for outcome in score.exclusions), timedelta(0))


def _pool_exclusions(outcomes: Sequence[ExclusionOutcome]) -> tuple[ExclusionOutcome, ...]:
    """One outcome per exclusion, earliest first: its excluded time and detections summed."""
    merged: dict[Exclusion, ExclusionOutcome] = {}
    for outcome in outcomes:
        known = merged.get(outcome.exclusion)
        if known is not None:
            outcome = ExclusionOutcome(
                outcome.exclusion,
                known.excluded_time + outcome.excluded_time,
                known.detections + outcome.detections,
            )
        merged[outcome.exclusion] = outcome
    return tuple(merged[exclusion] for exclusion in sorted(merged))


def require_disjoint_windows(named: Sequence[tuple[str, ReplayWindow]]) -> None:
    """Raise `OverlappingWindowsError`, naming the first two, when two windows share an
    instant (their ends are excluded)."""
    ordered = sorted(named, key=lambda item: item[1].start)
    for (first, earlier), (second, later) in zip(ordered, ordered[1:], strict=False):
        if later.start < earlier.end:
            raise OverlappingWindowsError(
                f"{first} {_window_text(earlier)} and {second} {_window_text(later)} overlap: "
                "the incidents of both would count twice. "  # pragma: no mutate - wording
                "Expected disjoint windows"  # pragma: no mutate - error wording
            )


def exclusion_breakdown(outcomes: Sequence[ExclusionOutcome]) -> dict[str, dict[str, int]]:
    """Per category, in the order of `ExclusionCategory`: the exclusions scored, how many have
    an excluded detection, and their excluded detections, as counts."""
    return {
        category.value: {
            "episodes": len(mine := [o for o in outcomes if o.exclusion.category is category]),
            "detected": sum(1 for outcome in mine if outcome.detected),
            "detections": sum(outcome.detections for outcome in mine),
        }
        for category in ExclusionCategory
    }


def outcome_breakdown(outcomes: Sequence[IncidentOutcome]) -> dict[str, dict[str, dict]]:
    """Per reason and per component: incidents, detected and missed, as counts."""
    return {
        "reason": _counts_by(outcomes, lambda incident: incident.reason),
        "component": _counts_by(outcomes, lambda incident: incident.component),
    }


def _counts_by(
    outcomes: Sequence[IncidentOutcome], key: Callable[[Incident], str]
) -> dict[str, dict[str, int]]:
    incidents = Counter(key(outcome.incident) for outcome in outcomes)
    detected = Counter(key(o.incident) for o in outcomes if o.match is not None)
    return {
        value: {
            "incidents": count,
            "detected": detected[value],
            "missed": count - detected[value],
        }
        for value, count in sorted(incidents.items())
    }


@dataclass(frozen=True)
class NabParts:
    """The raw parts of NAB's score over a set of incidents (`nab_parts`). The raw score is
    linear in the false positive weight `w`: `S = credit - w * false_positive_cost - NAB_A_FN
    * missed`. The parts of disjoint runs add up (`pool_nab_parts`); the calibration builds
    parts of expectations, where `missed` is fractional."""

    incidents: int
    credit: float  # NAB_A_TP * s(y) / s(-1), summed over the matched detections
    false_positive_cost: float  # -s(y), summed over the false positives: unweighted, >= 0
    missed: float  # incidents without a matched detection

    @property
    def detected(self) -> float:
        return self.incidents - self.missed

    def raw(self, a_fp: float) -> float:
        """S, at the false positive weight `a_fp`."""
        return self.credit - a_fp * self.false_positive_cost - NAB_A_FN * self.missed


def nab_sigmoid(position: float) -> float:
    """NAB's scaled sigmoid, `s(y) = 2 / (1 + exp(5 y)) - 1`, and -1 for `y > 3`: 0.987 at a
    window's start (y = -1), 0 at its end (y = 0), towards -1 after it."""
    if position > _NAB_FAR_AFTER:
        return -1.0
    return 2.0 / (1.0 + math.exp(_NAB_SLOPE * position)) - 1.0


def nab_parts(incidents: Sequence[Incident], verdicts: Sequence[DetectionVerdict]) -> NabParts:
    """NAB's raw parts for the verdicts of one replay run (`match_detections`), on the
    incidents of its window (`incidents_inside`). With `L` a detection window's length:

    - a match at time t on incident i earns `NAB_A_TP * s(y) / s(-1)`, `y = (t - end_i) / L`
      in [-1, 0]: exactly NAB_A_TP at the window's start, 0 at its end;
    - a duplicate earns and costs nothing, and so does an excluded detection;
    - a false positive at time t costs `w * s(y)` (unweighted here: `-s(y)`), with
      `y = (t - e) / L` and `e` the end of the latest detection window of `incidents` that
      ended before t; the whole weight when no window did. An exclusion's window is not one
      of them: the 15 minutes after its recovery are already excluded;
    - a missed incident costs NAB_A_FN.

    Where this departs from NAB's reference code (`nab/sweeper.py`, `nab/runner.py`), which
    scores the rows of a series:

    - continuous time instead of rows: y is a ratio of durations, and a window's last instant
      is at y = 0, where NAB's last row is at -1/W (W rows in the window);
    - NAB scores the best detection of a window; this credits the one the matching gave the
      incident: the earliest naming its component, else the earliest by time, which can be
      later than another component's detection in the same window;
    - NAB ignores its probationary period (the first 15% of a series); there is none here:
      a scenario's lead is scored, its false positives included;
    - the preceding window of a false positive is looked for among the run's incidents only:
      runs are scored one by one, then their parts are pooled.
    """
    ordered = sorted(incidents)
    credit = cost = 0.0
    matches = 0
    for verdict in verdicts:
        moment = verdict.detection.detected_at
        if verdict.incident is not None:  # only a match carries its incident
            matches += 1
            credit += _nab_credit(moment, verdict.incident)
        elif verdict.verdict is Verdict.FALSE_POSITIVE:
            cost -= _false_positive_sigmoid(moment, ordered)
    return NabParts(len(ordered), credit, cost, len(ordered) - matches)


def pool_nab_parts(parts: Sequence[NabParts]) -> NabParts:
    """The parts of disjoint runs summed: the pool is normalised once (`nab_metrics`), never
    a mean of the runs' scores."""
    return NabParts(
        sum(part.incidents for part in parts),
        math.fsum(part.credit for part in parts),
        math.fsum(part.false_positive_cost for part in parts),
        math.fsum(part.missed for part in parts),
    )


def nab_metrics(parts: NabParts) -> tuple[dict[str, float], dict[str, str]]:
    """NAB's score at `NAB_A_FP` and its raw parts, as metrics, and the undefined ones.

    `score = 100 * (S - S_null) / (S_perfect - S_null)`, with `S_null = -NAB_A_FN * N` (a
    detector that never fires scores 0) and `S_perfect = NAB_A_TP * N` (one detection at the
    start of every window and no false positive scores 100). Below 0 when the false
    positives cost more than the detections earn. Undefined with no incident (N = 0); the
    parts are always defined."""
    metrics = {
        "detection.nab_raw": parts.raw(NAB_A_FP),
        "detection.nab_credit": parts.credit,
        "detection.nab_false_positive_cost_unweighted": parts.false_positive_cost,
        "detection.nab_missed_cost": NAB_A_FN * parts.missed,
    }
    if not parts.incidents:
        return metrics, {"detection.nab_score": _NO_INCIDENT}
    metrics["detection.nab_score"] = _nab_normalised(parts.raw(NAB_A_FP), parts.incidents)
    return metrics, {}


def _nab_normalised(raw: float, incidents: int) -> float:
    """`100 * (S - S_null) / (S_perfect - S_null)` for N = `incidents` > 0."""
    null = -NAB_A_FN * incidents
    perfect = NAB_A_TP * incidents
    return _NAB_SCALE * (raw - null) / (perfect - null)


def _nab_interval(parts: NabParts, outcomes: Sequence[IncidentOutcome]) -> tuple[float, float]:
    """The interval of NAB's score over the incidents only: a percentile bootstrap that
    resamples the incidents, each with its points (its credit, or -NAB_A_FN when missed),
    with the seed, resamples and confidence of the rate's interval, and holds the false
    positive cost and N fixed. It says how much the score depends on which incidents happened
    to be found, and how early; it assumes the false positive cost is known exactly, so it
    is NOT an interval over the false positives, which it leaves out (NAB defines none).
    `outcomes`: the incidents whose parts are `parts`, at least one."""
    fixed = -NAB_A_FP * parts.false_positive_cost

    def score(_labels: Any, points: Any) -> float:
        return _nab_normalised(float(np.sum(points)) + fixed, len(points))

    return bootstrap_ci(
        score,
        np.ones(len(outcomes)),
        np.asarray([_nab_points(outcome) for outcome in outcomes]),
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
        confidence=BOOTSTRAP_CONFIDENCE,
    )


def _nab_points(outcome: IncidentOutcome) -> float:
    """An incident's share of S: its matched detection's credit, or -NAB_A_FN."""
    if outcome.match is None:
        return -NAB_A_FN
    return _nab_credit(outcome.match.detected_at, outcome.incident)


def nab_neutral_fp_weight(parts: NabParts) -> float:
    """The false positive weight at which `parts` score 0, as a detector that never fires:
    S = S_null, so `w = (credit + NAB_A_FN * detected) / false_positive_cost`."""
    if parts.false_positive_cost <= 0:
        raise ValueError(
            f"False positive cost {parts.false_positive_cost}: no weight makes these parts "
            "score 0. Expected parts with false positives"  # pragma: no mutate - error wording
        )
    return (parts.credit + NAB_A_FN * parts.detected) / parts.false_positive_cost


def _nab_credit(moment: datetime, incident: Incident) -> float:
    """What a detection at `moment` matched to `incident` earns: `NAB_A_TP * s(y) / s(-1)`."""
    return NAB_A_TP * nab_sigmoid(_nab_position(moment, incident)) / nab_sigmoid(-1.0)


def _nab_position(moment: datetime, incident: Incident) -> float:
    """y: the time from the end of the incident's detection window, in window lengths."""
    length = incident.window_end - incident.window_start
    return (moment - incident.window_end) / length


def _false_positive_sigmoid(moment: datetime, incidents: Sequence[Incident]) -> float:
    """s(y) after the latest detection window of `incidents` that ended before `moment`, -1
    when none did."""
    ended = [incident for incident in incidents if incident.window_end < moment]
    if not ended:
        return -1.0
    return nab_sigmoid(_nab_position(moment, max(ended, key=lambda i: i.window_end)))


def match_detections(
    incidents: Sequence[Incident], detections: Sequence[Detection], exclusions: Sequence[Exclusion]
) -> tuple[DetectionVerdict, ...]:
    """One verdict per detection, in the order of `detected_at`, then `sequence`."""
    return _match(sorted(incidents), detections, exclusions)[0]


def _match(
    ordered: list[Incident], detections: Sequence[Detection], exclusions: Sequence[Exclusion]
) -> tuple[tuple[DetectionVerdict, ...], dict[int, Detection]]:
    """The verdicts, in the order of `detected_at` then `sequence`, and the matched detection
    of each incident by its position in `ordered` (sorted): two equal labels stay two
    incidents. The first pass (`_match_own_components`) matches the detections that name an
    incident's component; the others are matched here by time alone. A detection outside
    every detection window is excluded when an exclusion's window contains it (the first
    one, by time)."""
    by_time = sorted(exclusions)
    taken = sorted(detections, key=lambda d: (d.detected_at, d.sequence))
    own = _match_own_components(ordered, taken)
    matched = {position: taken[index] for index, position in own.items()}
    verdicts = []
    for index, detection in enumerate(taken):
        within = [i for i, inc in enumerate(ordered) if inc.window_contains(detection.detected_at)]
        free = [i for i in within if i not in matched]
        incidents_within = tuple(ordered[i] for i in within)
        if index in own:
            incident = ordered[own[index]]
            verdict = DetectionVerdict(detection, Verdict.MATCH, incident, incidents_within)
        elif free:
            matched[free[0]] = detection
            verdict = DetectionVerdict(detection, Verdict.MATCH, ordered[free[0]], incidents_within)
        elif within:
            verdict = DetectionVerdict(detection, Verdict.DUPLICATE, None, incidents_within)
        elif exclusion := next(
            (e for e in by_time if e.window_contains(detection.detected_at)), None
        ):
            verdict = DetectionVerdict(detection, Verdict.EXCLUDED, None, (), exclusion)
        else:
            verdict = DetectionVerdict(detection, Verdict.FALSE_POSITIVE, None, ())
        verdicts.append(verdict)
    return tuple(verdicts), matched


def _match_own_components(ordered: list[Incident], taken: list[Detection]) -> dict[int, int]:
    """The first pass (`.claude/decisions/evaluation.md`, 2026-12-15): each detection of
    `taken` (in matching order) that names a component goes to the earliest incident of
    `ordered` not yet matched on that component whose window contains it. Returns the
    position in `ordered` of the incident each such detection matched, by its index in
    `taken`. A detection without a component is left to the second pass."""
    own: dict[int, int] = {}
    for index, detection in enumerate(taken):
        if detection.component is None:
            continue
        position = next(
            (
                i
                for i, incident in enumerate(ordered)
                if i not in own.values()
                and incident.component == detection.component
                and incident.window_contains(detection.detected_at)
            ),
            None,
        )
        if position is not None:
            own[index] = position
    return own


def incidents_inside(incidents: Sequence[Incident], window: ReplayWindow) -> list[Incident]:
    """The incidents a window scores: t0 inside `[start, end)`, earliest first."""
    return sorted(i for i in incidents if window.start <= i.t0 < window.end)


def cut_incidents(incidents: Sequence[Incident], window: ReplayWindow) -> list[Incident]:
    """The incidents whose detection window shares an instant with `window` without lying
    whole inside it (its end is excluded), earliest first."""
    return sorted(
        incident
        for incident in incidents
        if incident.window_start < window.end
        and incident.window_end >= window.start
        and not (window.start <= incident.window_start and incident.window_end < window.end)
    )


def require_whole_detection_windows(incidents: Sequence[Incident], window: ReplayWindow) -> None:
    """Raise `CutWindowError`, naming the first incident and the bound, unless `window` holds
    every detection window whole or not at all."""
    cut = cut_incidents(incidents, window)
    if cut:
        first = cut[0]
        bound = "start" if first.window_start < window.start else "end"
        at = window.start if bound == "start" else window.end
        raise CutWindowError(
            f"Window [{window.start}, {window.end}) cuts {len(cut)} detection window(s): its "
            f"{bound} {at} falls inside [{_utc(first.window_start)}, {_utc(first.window_end)}], "
            f"the detection window of the incident at {_utc(first.t0)} ({first.component}). "
            "Expected a window that holds each "  # pragma: no mutate - error wording
            "detection window whole or not at all: "  # pragma: no mutate - error wording
            "replay a scenario"  # pragma: no mutate - error wording
        )


def _normal_period(incidents: Sequence[Incident], window: ReplayWindow) -> timedelta:
    """The replayed window minus the union of the detection windows of `incidents`, which
    lie inside it (the exclusions are taken out by the caller: `ExclusionOutcome`)."""
    spans = [(incident.window_start, incident.window_end) for incident in incidents]
    return window.end - window.start - _covered((window.start, window.end), spans)


def _covered(
    interval: tuple[datetime, datetime], spans: Sequence[tuple[datetime, datetime]]
) -> timedelta:
    """How much of `interval` the union of `spans` covers."""
    covered = timedelta(0)
    cursor = interval[0]
    for low, high in sorted(spans):
        low = max(low, cursor)
        high = min(high, interval[1])
        if high > low:
            covered += high - low
            cursor = high
    return covered


def scoring_params(exclusions_version: str) -> dict[str, Any]:
    """The scoring parameters, as MLflow params: the same for every experiment compared.
    `exclusions_version`: that of the list of exclusions scored with (`exclusions_version`)."""
    return {
        "scoring.window_before_t0_s": WINDOW_BEFORE_T0.total_seconds(),
        "scoring.window_after_t0_s": WINDOW_AFTER_T0.total_seconds(),
        "scoring.bootstrap_seed": BOOTSTRAP_SEED,
        "scoring.bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "scoring.bootstrap_confidence": BOOTSTRAP_CONFIDENCE,
        "scoring.delay_quantile_method": DELAY_QUANTILE_METHOD,
        "scoring.nab_a_tp": NAB_A_TP,
        "scoring.nab_a_fn": NAB_A_FN,
        "scoring.nab_a_fp": NAB_A_FP,
        "scoring.exclusions_sha256": exclusions_version,
    }


def matching_record(score: DetectionScore) -> dict[str, Any]:
    """The matching as a reader audits it: every detection with its verdict, every incident
    with its outcome. Times are ISO 8601 in UTC."""
    return {
        "window": {"start": _iso(score.window.start), "end": _iso(score.window.end)},
        "detections": [_verdict_record(verdict) for verdict in score.verdicts],
        "incidents": [_outcome_record(outcome) for outcome in score.outcomes],
        "exclusions_sha256": score.exclusions_version,
        "exclusions": [_exclusion_record(outcome) for outcome in score.exclusions],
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


def _metrics(  # noqa: PLR0913 - a run and a pool give the same six inputs, computed apart
    verdicts: tuple[DetectionVerdict, ...],
    outcomes: tuple[IncidentOutcome, ...],
    nab: NabParts,
    replayed: timedelta,
    normal: timedelta,
    exclusions: Sequence[ExclusionOutcome],
) -> tuple[dict[str, float], dict[str, str]]:
    """Every metric, from verdicts, outcomes, NAB's parts, durations and the exclusions scored:
    one run's, or a pool's (`pool_scores`). `normal`: the normal period of the replayed time,
    the exclusions taken out."""
    detected = [outcome for outcome in outcomes if outcome.match is not None]
    counts = Counter(verdict.verdict for verdict in verdicts)
    metrics: dict[str, float] = {
        "detection.incidents": len(outcomes),
        "detection.incidents_detected": len(detected),
        # A count, not a share: no interval, and 0 for a detector that names no component.
        "detection.incidents_found_on_own_component": sum(o.on_own_component for o in outcomes),
        "detection.incidents_missed": len(outcomes) - len(detected),
        "detection.detections": len(verdicts),
        "detection.matches": counts[Verdict.MATCH],
        "detection.duplicates": counts[Verdict.DUPLICATE],
        "detection.false_positives": counts[Verdict.FALSE_POSITIVE],
        "detection.excluded": counts[Verdict.EXCLUDED],
        "detection.replayed_hours": replayed / _HOUR,
        "detection.normal_period_hours": normal / _HOUR,
        "detection.excluded_hours": sum(
            (outcome.excluded_time for outcome in exclusions), timedelta(0)
        )
        / _HOUR,
    }
    for category, counts_of in exclusion_breakdown(exclusions).items():
        metrics[f"detection.exclusions_{category}"] = counts_of["episodes"]
        metrics[f"detection.exclusions_{category}_detected"] = counts_of["detected"]
    undefined: dict[str, str] = {}
    if outcomes:
        flags = [outcome.match is not None for outcome in outcomes]
        low, high = rate_interval(flags)
        metrics |= {
            "detection.rate": len(detected) / len(outcomes),
            "detection.rate_ci_low": low,
            "detection.rate_ci_high": high,
        }
    else:
        undefined |= dict.fromkeys(
            ("detection.rate", "detection.rate_ci_low", "detection.rate_ci_high"), _NO_INCIDENT
        )
    metrics |= _delays(detected, undefined)
    if normal > timedelta(0):
        metrics["detection.false_positives_per_hour"] = counts[Verdict.FALSE_POSITIVE] / (
            normal / _HOUR
        )
    else:
        undefined["detection.false_positives_per_hour"] = _NO_NORMAL_PERIOD
    metrics |= _nab(nab, outcomes, undefined)
    return metrics, undefined


def _nab(
    nab: NabParts, outcomes: tuple[IncidentOutcome, ...], undefined: dict[str, str]
) -> dict[str, float]:
    """NAB's score, its parts and its interval over the incidents (`_nab_interval`)."""
    metrics, nab_undefined = nab_metrics(nab)
    undefined |= nab_undefined
    names = ("detection.nab_score_incident_ci_low", "detection.nab_score_incident_ci_high")
    if not outcomes:
        undefined |= dict.fromkeys(names, _NO_INCIDENT)
        return metrics
    return metrics | dict(zip(names, _nab_interval(nab, outcomes), strict=True))


def _delays(detected: list[IncidentOutcome], undefined: dict[str, str]) -> dict[str, float]:
    """Median and 90th percentile of the delay over detected incidents only, in seconds."""
    names = {name: f"detection.delay_{name}_s" for name in DELAY_QUANTILES}
    if not detected:
        undefined |= dict.fromkeys(names.values(), "no incident is detected")
        return {}
    seconds = [d.total_seconds() for outcome in detected if (d := outcome.delay) is not None]
    values = np.quantile(seconds, list(DELAY_QUANTILES.values()), method=DELAY_QUANTILE_METHOD)
    return {names[name]: float(value) for name, value in zip(DELAY_QUANTILES, values, strict=True)}


def _mean_score(_labels: Any, scores: Any) -> float:
    return float(np.mean(scores))


def rate_interval(flags: Sequence[bool]) -> tuple[float, float]:
    """The interval of a share of incidents (the detection rate here, each root-cause element
    in `scoring.root_cause`), `flags` one per incident, at least one. `bootstrap_ci` resamples
    within each class: every incident is a positive item whose score is 1 when its flag is
    set, so there is one class, resampled by incident, and the share is the mean score."""
    return bootstrap_ci(
        _mean_score,
        np.ones(len(flags)),
        np.asarray(flags, dtype=float),
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
        confidence=BOOTSTRAP_CONFIDENCE,
    )


def _utc(moment: datetime) -> datetime:
    return moment.astimezone(UTC)


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat()


def _window_text(window: ReplayWindow) -> str:
    return f"[{_iso(window.start)}, {_iso(window.end)})"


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
        "exclusion": None if verdict.exclusion is None else verdict.exclusion.name,
    }


def _exclusion_record(outcome: ExclusionOutcome) -> dict[str, Any]:
    exclusion = outcome.exclusion
    return {
        "name": exclusion.name,
        "category": exclusion.category.value,
        "window_start": _iso(exclusion.window_start),
        "window_end": _iso(exclusion.window_end),
        "excluded_s": outcome.excluded_time.total_seconds(),
        "detections": outcome.detections,
    }


def _outcome_record(outcome: IncidentOutcome) -> dict[str, Any]:
    delay = outcome.delay
    return {
        **_incident_record(outcome.incident),
        "detected": outcome.match is not None,
        "matched_sequence": None if outcome.match is None else outcome.match.sequence,
        "delay_s": None if delay is None else delay.total_seconds(),
    }
