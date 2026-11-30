"""Scenario derivation (`.claude/decisions/evaluation.md`, 2026-11-30, "A replay is run on a
scenario"), on synthetic incidents of production shape over invented dataset days.

Production t0 is always on the minute; an instant off the minute here is a boundary test."""

from datetime import date, timedelta

import pytest
from replayer_bronze import at

from scoring.detection import CutWindowError, Incident
from scoring.scenarios import (
    SCENARIO_GAP,
    SCENARIO_LEAD,
    SCENARIO_TAIL,
    Scenario,
    ScenarioError,
    ScenarioKind,
    _require_inside_their_day,
    day_scenarios,
    derive_scenarios,
    incident_scenarios,
)

MINUTE = timedelta(minutes=1)
# Two runs of consecutive days, as in the dataset: 4 to 6, then 9 and 10.
DAYS = [date(2021, 3, day) for day in (4, 5, 6, 9, 10)]


def incident(day: int, hour: int, minute: int = 0, second: float = 0) -> Incident:
    return Incident(at(day, hour, minute, second), "Tomcat01", "high CPU usage")


def windows(scenarios: list[Scenario]) -> list[tuple]:
    return [(s.name, s.start, s.end, s.expected_incidents) for s in scenarios]


def test_incidents_at_most_the_gap_apart_share_one_scenario_with_lead_and_tail():
    first, second = incident(4, 10), incident(4, 11)  # exactly 60 minutes apart

    (scenario,) = incident_scenarios([second, first], DAYS)

    assert scenario == Scenario(
        name="2021-03-04-01",
        kind=ScenarioKind.INCIDENT,
        day=date(2021, 3, 4),
        start=first.t0 - SCENARIO_LEAD,
        end=second.t0 + SCENARIO_TAIL,
        expected_incidents=2,
        lead_shortened=False,
    )


def test_incidents_more_than_the_gap_apart_get_two_scenarios_numbered_by_start():
    first, second = incident(4, 10), incident(4, 11, 0, 0.001)

    scenarios = incident_scenarios([second, first], DAYS)

    assert windows(scenarios) == [
        ("2021-03-04-01", at(4, 9, 30), at(4, 10, 20), 1),
        ("2021-03-04-02", at(4, 10, 30, 0.001), at(4, 11, 20, 0.001), 1),
    ]


def test_scenario_numbers_restart_each_day():
    scenarios = incident_scenarios([incident(4, 10), incident(5, 10), incident(5, 15)], DAYS)

    assert [s.name for s in scenarios] == ["2021-03-04-01", "2021-03-05-01", "2021-03-05-02"]


def test_a_scenario_crossing_midnight_belongs_to_the_earlier_day_and_pushes_its_cut():
    late = incident(9, 23, 53)

    scenarios = derive_scenarios([late], DAYS)

    by_name = {s.name: s for s in scenarios}
    crossing = by_name["2021-03-09-01"]
    assert (crossing.day, crossing.start, crossing.end) == (
        date(2021, 3, 9),
        at(9, 23, 23),
        at(10, 0, 13),
    )
    assert (by_name["2021-03-09-day"].end, by_name["2021-03-10-day"].start) == (
        at(10, 0, 13),
        at(10, 0, 13),
    )
    assert (
        by_name["2021-03-09-day"].expected_incidents,
        by_name["2021-03-10-day"].expected_incidents,
    ) == (1, 0)


def test_a_lead_reaching_back_into_the_previous_dataset_day_is_kept_whole():
    early = incident(5, 0, 10)

    (scenario,) = incident_scenarios([early], DAYS)

    assert (scenario.name, scenario.start, scenario.lead_shortened) == (
        "2021-03-04-01",
        at(4, 23, 40),
        False,
    )


def test_a_lead_before_the_first_telemetry_of_its_run_is_shortened_and_marked():
    # The 8th is not a dataset day: the run of the 9th starts at its midnight.
    early = incident(9, 0, 3)

    (scenario,) = incident_scenarios([early], DAYS)

    assert (scenario.name, scenario.start, scenario.end, scenario.lead_shortened) == (
        "2021-03-09-01",
        at(9, 0),
        at(9, 0, 23),
        True,
    )


def test_a_shortened_lead_starts_with_its_day_scenario_which_is_not_pushed():
    scenarios = derive_scenarios([incident(9, 0, 3)], DAYS)

    by_name = {s.name: s for s in scenarios}
    assert by_name["2021-03-09-01"].start == by_name["2021-03-09-day"].start == at(9, 0)
    assert by_name["2021-03-09-day"].expected_incidents == 1


def test_a_lead_shortened_into_the_detection_window_cannot_give_a_valid_scenario():
    too_early = incident(9, 0, 0, 30)  # its detection window starts at 23:59:30 on the 8th

    with pytest.raises(CutWindowError, match="its start"):
        derive_scenarios([too_early], DAYS)


def test_day_scenarios_tile_each_run_of_days_and_count_their_incidents():
    incidents = [incident(4, 10), incident(6, 12), incident(6, 18)]
    by_incident = incident_scenarios(incidents, DAYS)

    scenarios = day_scenarios(incidents, DAYS, by_incident)

    assert windows(scenarios) == [
        ("2021-03-04-day", at(4, 0), at(5, 0), 1),
        ("2021-03-05-day", at(5, 0), at(6, 0), 0),  # the day without incident
        ("2021-03-06-day", at(6, 0), at(7, 0), 2),
        ("2021-03-09-day", at(9, 0), at(10, 0), 0),
        ("2021-03-10-day", at(10, 0), at(11, 0), 0),
    ]
    assert {s.kind for s in scenarios} == {ScenarioKind.DAY}
    assert not any(s.lead_shortened for s in scenarios)


def test_the_last_day_of_a_run_is_pushed_past_its_midnight_by_a_crossing_scenario():
    late = incident(6, 23, 50)  # the 7th is not a dataset day

    scenarios = derive_scenarios([late], DAYS)

    day_6 = next(s for s in scenarios if s.name == "2021-03-06-day")
    assert day_6.end == at(7, 0, 10)


def test_a_cut_on_a_scenario_bound_is_not_pushed():
    # The scenario ends exactly at midnight: the cut stays there.
    exact = incident(4, 23, 40)

    scenarios = derive_scenarios([exact], DAYS)

    day_4 = next(s for s in scenarios if s.name == "2021-03-04-day")
    assert day_4.end == at(5, 0)


def test_derive_scenarios_lists_each_day_scenario_then_its_incident_scenarios():
    scenarios = derive_scenarios([incident(4, 15), incident(4, 10), incident(5, 10)], DAYS)

    assert [s.name for s in scenarios] == [
        "2021-03-04-day",
        "2021-03-04-01",
        "2021-03-04-02",
        "2021-03-05-day",
        "2021-03-05-01",
        "2021-03-06-day",
        "2021-03-09-day",
        "2021-03-10-day",
    ]


def test_derive_scenarios_with_an_incident_off_the_dataset_days_raises_naming_it():
    with pytest.raises(ScenarioError, match="1 incident.*2021-03-07 10:00:00\\+08:00") as raised:
        derive_scenarios([incident(4, 10), incident(7, 10)], DAYS)

    assert "one of ['2021-03-04', '2021-03-05', '2021-03-06', '2021-03-09', '2021-03-10']" in str(
        raised.value
    )


def test_incident_scenarios_with_an_incident_off_the_dataset_days_raises_naming_it():
    with pytest.raises(ScenarioError, match="1 incident.*2021-03-07 10:00:00\\+08:00"):
        incident_scenarios([incident(7, 10)], DAYS)


def test_require_inside_their_day_with_an_incident_scenario_outside_raises():
    (day_4,) = day_scenarios([], [date(2021, 3, 4)], [])
    outside = Scenario(
        "2021-03-04-01", ScenarioKind.INCIDENT, day_4.day, at(4, 23), at(5, 0, 30), 1, False
    )

    with pytest.raises(ScenarioError, match="2021-03-04-01.*is not inside 2021-03-04-day"):
        _require_inside_their_day([outside], [day_4])


def test_scenario_parameters_are_the_decided_ones():
    assert (SCENARIO_GAP, SCENARIO_LEAD, SCENARIO_TAIL) == (60 * MINUTE, 30 * MINUTE, 20 * MINUTE)
