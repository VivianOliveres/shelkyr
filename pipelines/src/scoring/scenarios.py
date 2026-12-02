"""Replay scenarios: named windows cut in quiet places, derived from the incidents and the
dataset's days (`.claude/decisions/evaluation.md`, 2026-11-30, "A replay is run on a
scenario"). Pure: no IO, no label reader; the incidents arrive as `Incident` values.

- **Incident scenarios.** Consecutive incidents whose t0 are at most `SCENARIO_GAP` apart
  share a scenario: `[first t0 - SCENARIO_LEAD, last t0 + SCENARIO_TAIL)`. A lead that would
  start before the first instant of the run of consecutive dataset days holding the first t0
  (no telemetry exists before it) starts there instead, and the scenario is marked
  `lead_shortened`. A scenario belongs to the UTC+8 day of its start: the earlier day when it
  crosses midnight.
- **Day scenarios.** Each run of consecutive dataset days is cut at each UTC+8 midnight; a
  cut that falls strictly inside an incident scenario is pushed later, to that scenario's
  end. A day scenario is named after the day it starts on, and every instant of the dataset
  days is in exactly one of them. A day without incident is a scenario expecting none.
- Every scenario holds each detection window whole or not at all, and expects the number of
  incidents whose t0 is inside it: both are checked as the scenarios are built.

A scenario's role (train, tuning, eval) is its day's (`scoring.day_roles`, the one
assignment): `Scenario.role`, which refuses a window touching days of two roles.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from enum import StrEnum

from replayer.window import ReplayWindow
from scoring.day_roles import DayRole, window_role
from scoring.detection import (
    WINDOW_AFTER_T0,
    WINDOW_BEFORE_T0,
    Incident,
    require_whole_detection_windows,
)
from storage.paths import partition_bounds, partition_date

SCENARIO_GAP = timedelta(minutes=60)  # at most this apart: one scenario
SCENARIO_LEAD = timedelta(minutes=30)  # before the first t0: the detector's warm-up
SCENARIO_TAIL = timedelta(minutes=20)  # after the last t0: covers its detection window
_ONE_DAY = timedelta(days=1)


class ScenarioKind(StrEnum):
    INCIDENT = "incident"
    DAY = "day"


class ScenarioError(ValueError):
    """The incidents and the days cannot give valid scenarios."""


@dataclass(frozen=True)
class Scenario:
    name: str
    kind: ScenarioKind
    day: date  # the UTC+8 day it belongs to
    start: datetime
    end: datetime  # excluded
    expected_incidents: int
    lead_shortened: bool  # an incident scenario whose lead was cut at the first telemetry

    @property
    def window(self) -> ReplayWindow:
        return ReplayWindow(self.start, self.end)

    @property
    def role(self) -> DayRole:
        """The role of its day, the first its window touches, which every other day it
        touches must share. Raises `DayRoleError` otherwise, or for a day that is not a
        dataset day."""
        return window_role(f"Scenario {self.name}", self.window.days())


def derive_scenarios(incidents: Sequence[Incident], days: Sequence[date]) -> list[Scenario]:
    """Every scenario of the dataset, grouped by day: the day scenario, then the day's
    incident scenarios by start. Raises `ScenarioError` for an incident outside the days or
    a scenario that would not be valid."""
    by_incident = incident_scenarios(incidents, days)
    by_day = day_scenarios(incidents, days, by_incident)
    _require_inside_their_day(by_incident, by_day)
    scenarios = [*by_day, *by_incident]
    for scenario in scenarios:
        require_whole_detection_windows(incidents, scenario.window)
    return sorted(scenarios, key=lambda s: (s.day, s.kind != ScenarioKind.DAY, s.start))


def incident_scenarios(incidents: Sequence[Incident], days: Sequence[date]) -> list[Scenario]:
    """One scenario per group of incidents at most `SCENARIO_GAP` apart, named
    `<day>-<ordinal>` by start within its day. Raises `ScenarioError` for an incident
    outside the days."""
    _require_on_days(incidents, days)
    t0s = sorted(incident.t0 for incident in incidents)
    groups: list[list[datetime]] = []
    for t0 in t0s:
        if groups and t0 - groups[-1][-1] <= SCENARIO_GAP:
            groups[-1].append(t0)
        else:
            groups.append([t0])
    first_instant = _run_starts(days)
    scenarios: list[Scenario] = []
    for group in groups:
        earliest = first_instant[partition_date(group[0])]
        start = max(group[0] - SCENARIO_LEAD, earliest)
        day = partition_date(start)
        ordinal = 1 + sum(scenario.day == day for scenario in scenarios)
        scenarios.append(
            Scenario(
                name=f"{day}-{ordinal:02d}",
                kind=ScenarioKind.INCIDENT,
                day=day,
                start=start,
                end=group[-1] + SCENARIO_TAIL,
                expected_incidents=len(group),
                lead_shortened=start > group[0] - SCENARIO_LEAD,
            )
        )
    return scenarios


def day_scenarios(
    incidents: Sequence[Incident], days: Sequence[date], by_incident: Sequence[Scenario]
) -> list[Scenario]:
    """One scenario per dataset day, named `<day>-day`, from its (pushed) midnight to the
    next one's."""
    scenarios = []
    for run in _runs(days):
        cuts = [_pushed(partition_bounds(day)[0], by_incident) for day in run]
        cuts.append(_pushed(partition_bounds(run[-1])[1], by_incident))
        for day, start, end in zip(run, cuts, cuts[1:], strict=False):
            expected = sum(start <= incident.t0 < end for incident in incidents)
            scenarios.append(
                Scenario(f"{day}-day", ScenarioKind.DAY, day, start, end, expected, False)
            )
    return scenarios


def _require_on_days(incidents: Sequence[Incident], days: Sequence[date]) -> None:
    outside = sorted(i.t0 for i in incidents if partition_date(i.t0) not in set(days))
    if outside:
        raise ScenarioError(
            f"{len(outside)} incident(s) outside the dataset days, the first at {outside[0]}. "
            f"Expected every t0 on one of {[str(day) for day in sorted(days)]}"
        )


def _runs(days: Sequence[date]) -> list[list[date]]:
    """The dataset days as runs of consecutive days, in order."""
    runs: list[list[date]] = []
    for day in sorted(set(days)):
        if runs and day - runs[-1][-1] == _ONE_DAY:
            runs[-1].append(day)
        else:
            runs.append([day])
    return runs


def _run_starts(days: Sequence[date]) -> dict[date, datetime]:
    """For each dataset day, the first instant of its run: no telemetry exists before it."""
    return {day: partition_bounds(run[0])[0] for run in _runs(days) for day in run}


def _pushed(cut: datetime, by_incident: Sequence[Scenario]) -> datetime:
    """`cut`, or the end of the incident scenario it falls strictly inside."""
    return next((s.end for s in by_incident if s.start < cut < s.end), cut)


def _require_inside_their_day(by_incident: Sequence[Scenario], by_day: Sequence[Scenario]) -> None:
    """Each incident scenario lies inside the day scenario of its day."""
    day_of = {scenario.day: scenario for scenario in by_day}
    for scenario in by_incident:
        container = day_of[scenario.day]
        if not (container.start <= scenario.start and scenario.end <= container.end):
            raise ScenarioError(
                f"Incident scenario {scenario.name} [{scenario.start}, {scenario.end}) is not "
                f"inside {container.name} [{container.start}, {container.end}). Expected the "
                "day cuts pushed out "  # pragma: no mutate - error wording
                "of every incident scenario"  # pragma: no mutate - error wording
            )


# A scenario must hold its incidents' detection windows: the lead reaches before the first
# one, the tail past the last one (its end is excluded), and two scenarios cannot meet.
assert SCENARIO_LEAD >= WINDOW_BEFORE_T0, (SCENARIO_LEAD, WINDOW_BEFORE_T0)
assert SCENARIO_TAIL > WINDOW_AFTER_T0, (SCENARIO_TAIL, WINDOW_AFTER_T0)
assert SCENARIO_GAP >= SCENARIO_LEAD + SCENARIO_TAIL, (SCENARIO_GAP, SCENARIO_LEAD, SCENARIO_TAIL)
