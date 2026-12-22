"""The end-to-end stage of the explainer's scoring (`.claude/decisions/evaluation.md`,
2026-12-19, "The end-to-end stage explains each detection of the frozen detector, read 300 s
after it, and is scored by incident through the detection matching"; `rca-evaluation` rule
10, "what the platform does").

- **A trigger is one `detection` row** (`detection_trigger`), carrying its time only. The
  detections of every run are explained by `scoring.supplied_trigger.explain_triggers`, in
  order of time across the runs, each read up to its time plus the wait: the explainer
  receives two instants and nothing else, neither the component the detection names, nor its
  verdict, nor the incident it matched.
- **A dismissal is an answer with no candidate** ("no root cause found"). The detection
  scoring of `scoring.detection` is run twice (`.claude/decisions/evaluation.md`, 2026-12-18):
  on every detection, the detector alone, and with the dismissed detections removed first
  (`without_dismissed`), the detector and the explainer. A dismissed false positive is one
  false positive fewer; a dismissed match leaves its incident to another detection of its
  window, or missed. An explainer without a usable answer (None, `scoring.supplied_trigger`)
  dismisses nothing: its detection stays on both rows, without a candidate.
- **Root cause by incident** (`explain_incidents`): an incident's candidates are those of the
  detection the matching gave it on the row with the dismissals removed, what an on-call
  person would read. An incident without a matched detection has no candidate:
  `scoring.root_cause` scores it wrong on every element. The time element now measures
  something: a candidate's time is the detection time, right within the tolerance of t0.

Pure: the scores come from `scoring.detection`, the candidates from the explainer.
"""

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import timedelta

from scoring.detection import (
    Detection,
    DetectionScore,
    Exclusion,
    IncidentOutcome,
    MixedExclusionsError,
    exclusions_version,
    score_detections,
)
from scoring.root_cause import (
    Candidate,
    IncidentResult,
    RootCauseScore,
    pool_results,
    score_incident,
)
from scoring.supplied_trigger import Explainer, Trigger, explain_triggers

STAGE = "end to end, on the detector's detections"


def detection_trigger(scenario: str, detection: Detection) -> Trigger:
    """The trigger of one detection of the run on `scenario`: its time, and an id the scoring
    joins back on, `<scenario>/<sequence>` (zero-padded: ids of equal times sort as the
    matching takes them)."""
    return Trigger(f"{scenario}/{detection.sequence:06d}", detection.detected_at)


@dataclass(frozen=True)
class DetectionExplained:
    scenario: str  # the scenario of the run that wrote it
    detection: Detection
    trigger: Trigger
    candidates: tuple[Candidate, ...]  # ranked
    answered: bool = True  # False: the explainer had no usable answer

    @property
    def dismissed(self) -> bool:
        """The explainer found no root cause: the alert is dismissed. No usable answer is not
        one."""
        return self.answered and not self.candidates


@dataclass(frozen=True)
class IncidentExplained:
    scenario: str
    outcome: IncidentOutcome  # on the row with the dismissed detections removed
    result: IncidentResult  # scored on the candidates of its matched detection


def explain_detections(
    explainer: Explainer,
    runs: Sequence[tuple[str, Sequence[Detection]]],
    wait: timedelta,
    workers: int = 1,
) -> list[DetectionExplained]:
    """Every detection of `runs`, (scenario, its run's detections), explained up to its time
    plus `wait`, in order of time across the runs (then of trigger id). Raises as
    `explain_triggers`."""
    of_trigger = {
        detection_trigger(scenario, detection).trigger_id: (scenario, detection)
        for scenario, detections in runs
        for detection in detections
    }
    triggers = [detection_trigger(scenario, d) for scenario, d in of_trigger.values()]
    return [
        DetectionExplained(
            *of_trigger[trigger.trigger_id],
            trigger,
            candidates or (),
            answered=candidates is not None,
        )
        for trigger, candidates in explain_triggers(explainer, triggers, wait, workers)
    ]


def without_dismissed(
    score: DetectionScore, dismissed: Collection[int], exclusions: Sequence[Exclusion]
) -> DetectionScore:
    """One run scored again by `scoring.detection`, on its incidents and window, without its
    detections whose sequence is in `dismissed`. `exclusions`: the whole list the run was
    scored with; another list raises `MixedExclusionsError` (the file changed between reads)."""
    version = exclusions_version(exclusions)
    if version != score.exclusions_version:
        raise MixedExclusionsError(
            f"Exclusions {version} to score without the dismissed detections, the run was "
            f"scored with {score.exclusions_version}. Expected the same list: score again"
        )
    kept = [v.detection for v in score.verdicts if v.detection.sequence not in dismissed]
    incidents = [outcome.incident for outcome in score.outcomes]
    return score_detections(incidents, kept, score.window, exclusions)


def explain_incidents(
    runs: Sequence[tuple[str, DetectionScore]], explained: Sequence[DetectionExplained]
) -> list[IncidentExplained]:
    """Every incident of `runs`, (scenario, its score with the dismissed detections removed),
    scored on the candidates of its matched detection, none when it has none; earliest
    first."""
    candidates = {
        (e.scenario, e.detection.sequence): e.candidates if e.answered else None for e in explained
    }
    incidents = [
        IncidentExplained(
            scenario,
            outcome,
            score_incident(
                outcome.incident,
                () if outcome.match is None else candidates[(scenario, outcome.match.sequence)],
            ),
        )
        for scenario, score in runs
        for outcome in score.outcomes
    ]
    return sorted(incidents, key=lambda incident: incident.outcome.incident.t0)


def root_cause_scores(
    incidents: Sequence[IncidentExplained],
) -> tuple[RootCauseScore, RootCauseScore]:
    """The root-cause score over every incident (the platform), then over the detected ones
    (the explainer behind the detector), each computed once on its pool."""
    return (
        pool_results([incident.result for incident in incidents]),
        pool_results([i.result for i in incidents if i.outcome.match is not None]),
    )
