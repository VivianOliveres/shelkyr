"""The constant explainer: THE NUMBER TO BEAT of the root-cause explainer (`rca-evaluation`
rule 11), until the explainer has a score of its own.

It reads no telemetry at all. Fitted on the labels of the train days only (`DAY_ROLES`), it
names, for every trigger, the most frequent component and the most frequent reason of those
labels, each counted apart, and the trigger time as the root cause time: one candidate. An
explainer that reads the telemetry and does not beat it, beyond the interval, has learned
nothing from the telemetry.

The labels arrive as `Incident` values read by the scoring command: this module never reads
them itself.
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

from scoring.day_roles import TrainDaysOnlyError, require_train_days
from scoring.detection import Incident
from scoring.root_cause import Candidate
from storage.paths import partition_date

NAME = "constant-train-mode"


@dataclass(frozen=True)
class ConstantExplainer:
    component: str
    reason: str
    fitted_on: tuple[date, ...]  # the train days whose labels were counted, sorted
    incidents: int  # the incidents counted

    name: str = NAME

    @property
    def title(self) -> str:
        return self.name

    def describe(self) -> str:
        """One line for the result table."""
        days = ", ".join(str(day) for day in self.fitted_on)
        return (
            f"Explainer {self.name}: {self.component}, {self.reason} at the trigger time; "
            f"fitted on {self.incidents} incident(s) of {days}; reads no telemetry"
        )

    def explain(self, trigger_time: datetime, read_until: datetime) -> tuple[Candidate, ...]:
        """Its constant at `trigger_time`; `read_until` is not used: nothing is read."""
        return (Candidate(self.component, self.reason, trigger_time),)

    def params(self) -> dict[str, Any]:
        """What it is, as MLflow params."""
        return {
            "explainer.name": NAME,
            "explainer.component": self.component,
            "explainer.reason": self.reason,
            "explainer.fitted_on_days": ",".join(str(day) for day in self.fitted_on),
            "explainer.fitted_on_incidents": self.incidents,
            "explainer.reads_telemetry": False,
        }


def fit_constant_explainer(
    incidents: Sequence[Incident], days: Sequence[date]
) -> ConstantExplainer:
    """The constant of `incidents`, the labels of `days`. Raises `TrainDaysOnlyError` when a
    day of `days` is not a train day or an incident is not on one of `days`, `ValueError` with
    no incident. A tie goes to the first value in sorted order."""
    fitted_on = require_train_days(days)
    off = sorted({str(partition_date(i.t0)) for i in incidents} - {str(d) for d in fitted_on})
    if off:
        raise TrainDaysOnlyError(
            f"Incident(s) on {off}: not on the days fitted on. Expected incidents of "
            f"{[str(day) for day in fitted_on]}"
        )
    if not incidents:
        raise ValueError(f"No incident on {[str(day) for day in fitted_on]}: nothing to count")
    return ConstantExplainer(
        _most_frequent([incident.component for incident in incidents]),
        _most_frequent([incident.reason for incident in incidents]),
        tuple(fitted_on),
        len(incidents),
    )


def _most_frequent(values: Sequence[str]) -> str:
    return min(Counter(values).items(), key=lambda item: (-item[1], item[0]))[0]
