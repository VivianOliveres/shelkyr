"""The first stage of the explainer's scoring: a trigger supplied at the t0 of each labelled
incident (`.claude/decisions/evaluation.md`, 2026-12-18, "The explainer is scored on triggers
at t0"; `rca-evaluation` rule 10, "what it can do").

A trigger carries a time only, the incident's t0, and an id the scoring joins back on; the
explainer receives the trigger time and the instant it may read up to, the trigger time plus
one of `WAITS` (`Trigger.read_until`), and nothing else: neither the id nor the incident. The
triggers of a result are explained in order of time, across all its scenarios, whatever order
the scenarios were listed in, as a stream would give them (`explain_triggers`, which the
end-to-end stage, on the detector's real detections, shares: `scoring.end_to_end`).

Pure: the incidents arrive as `Incident` values, read by the scoring command.
"""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Protocol

from scoring.detection import Incident
from scoring.root_cause import (
    CANDIDATES,
    Candidate,
    IncidentResult,
    TooManyCandidatesError,
    score_incident,
)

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
    # Here `<scenario>/<rank of the incident in time, from 01>`, end to end
    # `<scenario>/<detection sequence>`: the scoring joins back on it, the explainer never sees it.
    trigger_id: str
    time: datetime  # here the incident's t0, end to end the detection time

    def read_until(self, wait: timedelta) -> datetime:
        """The last instant the explainer may read for this trigger."""
        return self.time + wait


class Explainer(Protocol):
    """What an explainer implements: given the trigger time and the instant it may read up to,
    at most `root_cause.CANDIDATES` ranked candidates. It reads nothing after `read_until`.

    No candidate says "no root cause found": end to end, it dismisses the alert. None says that
    the explainer has no usable answer (a model's invalid one): the trigger has no candidate
    either, and it dismisses nothing.

    It keeps nothing from one call to the next: each call is answered from what it was fitted
    on before the first call (train days only) and what it reads up to that call's
    `read_until`. A trigger's time is a label's t0 at this stage, so a memory of earlier
    triggers would carry labels into later answers. The calls come in order of trigger time
    (`explain_supplied`), so a slip of this rule can at worst carry the past, never the
    future. An explainer that waits for a server can be given `workers`: its calls still start
    in that order, and overlap; it must then be safe to call from several threads."""

    def explain(
        self, trigger_time: datetime, read_until: datetime
    ) -> Sequence[Candidate] | None: ...


def supplied_triggers(
    scenario_name: str, incidents: Sequence[Incident]
) -> list[tuple[Trigger, Incident]]:
    """One trigger per incident of the scenario, at its t0, earliest first, with its incident
    for the scoring."""
    return [
        (Trigger(f"{scenario_name}/{rank:02d}", incident.t0), incident)
        for rank, incident in enumerate(sorted(incidents), start=1)
    ]


def explain_triggers(
    explainer: Explainer, triggers: Sequence[Trigger], wait: timedelta, workers: int = 1
) -> list[tuple[Trigger, tuple[Candidate, ...] | None]]:
    """Each trigger explained with its read limit (`Trigger.read_until`), in order of trigger
    time (then of id) whatever the order of `triggers`: one explainer never sees a later
    trigger before an earlier one. The explainer receives the two instants and nothing else.
    None: it had no usable answer (`Explainer`). With `workers` over 1, up to that many calls
    overlap, each started in that order. An error is raised when its call's turn comes in that
    order, once every earlier call has ended: until then the later ones go on being started, and
    those already started end.
    Raises `ValueError` for a wait that is not one of `WAITS`, `TooManyCandidatesError` for an
    answer of more than `CANDIDATES` candidates."""
    if wait not in WAITS:
        raise ValueError(
            f"Wait {wait.total_seconds()} s. Expected one of "
            f"{[known.total_seconds() for known in WAITS]}"
        )

    def explain(trigger: Trigger) -> tuple[Trigger, tuple[Candidate, ...] | None]:
        candidates = explainer.explain(trigger.time, trigger.read_until(wait))
        if candidates is not None and len(candidates) > CANDIDATES:
            raise TooManyCandidatesError(
                f"{len(candidates)} candidate(s) for the trigger {trigger.trigger_id}. Expected "
                f"at most {CANDIDATES}, ranked"
            )
        return trigger, None if candidates is None else tuple(candidates)

    ordered = sorted(triggers, key=lambda trigger: (trigger.time, trigger.trigger_id))
    if workers == 1:  # in this thread: an explainer that computes gains nothing from another
        return [explain(trigger) for trigger in ordered]
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(explain, ordered))


def explain_supplied(
    explainer: Explainer,
    triggered: Sequence[tuple[Trigger, Incident]],
    wait: timedelta,
    workers: int = 1,
) -> list[tuple[Trigger, IncidentResult]]:
    """Each trigger explained (`explain_triggers`), then scored against its incident, in order
    of trigger time (then of id) whatever the order of `triggered`; without a usable answer, on
    no candidate. Raises as `explain_triggers`."""
    incident_of = {trigger.trigger_id: incident for trigger, incident in triggered}
    explained = explain_triggers(explainer, [trigger for trigger, _ in triggered], wait, workers)
    return [
        (trigger, score_incident(incident_of[trigger.trigger_id], candidates))
        for trigger, candidates in explained
    ]
