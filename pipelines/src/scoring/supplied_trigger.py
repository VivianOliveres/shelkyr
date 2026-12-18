"""The first stage of the explainer's scoring: a trigger supplied at the t0 of each labelled
incident (`.claude/decisions/evaluation.md`, 2026-12-18, "The explainer is scored on triggers
at t0"; `rca-evaluation` rule 10, "what it can do").

A trigger carries a time only, the incident's t0, and an id the scoring joins back on; the
explainer receives the trigger time and the instant it may read up to, the trigger time plus
one of `WAITS` (`Trigger.read_until`), and nothing else: neither the id nor the incident. The
triggers of a result are explained in order of time, across all its scenarios, whatever order
the scenarios were listed in, as a stream would give them. The end-to-end stage, on the
detector's real detections, comes later.

Pure: the incidents arrive as `Incident` values, read by the scoring command.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Protocol

from scoring.detection import Incident
from scoring.root_cause import Candidate, IncidentResult, score_incident

STAGE = "trigger supplied at t0"
# Said beside every result of this stage: the metric is unchanged (rule 9), its reading is not.
TIME_ELEMENT_NOTE = (
    "at the supplied-trigger stage the trigger is t0, so the time element is not a measure of "
    "the explainer, and all three is component and reason together"
)
# How long after the trigger the explainer may read: 3 minutes is the detector's median delay
# on `rule-levels-v4`; the three are the owner's (2026-12-18).
WAITS = (timedelta(seconds=180), timedelta(seconds=300), timedelta(seconds=600))


@dataclass(frozen=True)
class Trigger:
    trigger_id: str  # `<scenario>/<rank of the incident in time, from 01>`
    time: datetime  # the incident's t0

    def read_until(self, wait: timedelta) -> datetime:
        """The last instant the explainer may read for this trigger."""
        return self.time + wait


class Explainer(Protocol):
    """What an explainer implements: given the trigger time and the instant it may read up to,
    at most `root_cause.CANDIDATES` ranked candidates. It reads nothing after `read_until`.

    It keeps nothing from one call to the next: each call is answered from what it was fitted
    on before the first call (train days only) and what it reads up to that call's
    `read_until`. A trigger's time is a label's t0 at this stage, so a memory of earlier
    triggers would carry labels into later answers. The calls come in order of trigger time
    (`explain_supplied`), so a slip of this rule can at worst carry the past, never the
    future."""

    def explain(self, trigger_time: datetime, read_until: datetime) -> Sequence[Candidate]: ...


def supplied_triggers(
    scenario_name: str, incidents: Sequence[Incident]
) -> list[tuple[Trigger, Incident]]:
    """One trigger per incident of the scenario, at its t0, earliest first, with its incident
    for the scoring."""
    return [
        (Trigger(f"{scenario_name}/{rank:02d}", incident.t0), incident)
        for rank, incident in enumerate(sorted(incidents), start=1)
    ]


def explain_supplied(
    explainer: Explainer, triggered: Sequence[tuple[Trigger, Incident]], wait: timedelta
) -> list[tuple[Trigger, IncidentResult]]:
    """Each trigger explained with its read limit (`Trigger.read_until`), then scored against
    its incident, in order of trigger time (then of id) whatever the order of `triggered`:
    one explainer never sees a later t0 before an earlier trigger. Raises `ValueError` for a
    wait that is not one of `WAITS`."""
    if wait not in WAITS:
        raise ValueError(
            f"Wait {wait.total_seconds()} s. Expected one of "
            f"{[known.total_seconds() for known in WAITS]}"
        )
    ordered = sorted(triggered, key=lambda pair: (pair[0].time, pair[0].trigger_id))
    return [
        (
            trigger,
            score_incident(incident, explainer.explain(trigger.time, trigger.read_until(wait))),
        )
        for trigger, incident in ordered
    ]
