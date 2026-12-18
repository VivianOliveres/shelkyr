"""The role of each dataset day (`scoring.day_roles`): one role per dataset day, no scenario
of the committed catalogue touching two roles, and the eval guard."""

from datetime import date

import pytest
from replayer_bronze import at

from scoring.catalogue import catalogue_path, read_catalogue
from scoring.day_roles import (
    DAY_ROLES,
    EVAL_DAYS_FLAG,
    TRAIN_DAYS,
    DayRole,
    DayRoleError,
    EvalDaysNotGrantedError,
    TrainDaysOnlyError,
    _require_time_order,
    day_role,
    owner_day,
    require_eval_days_granted,
    require_train_days,
    roles_in_order,
    roles_line,
    window_role,
)
from scoring.scenarios import Scenario, ScenarioKind

D04, D07, D09, D23 = date(2021, 3, 4), date(2021, 3, 7), date(2021, 3, 9), date(2021, 3, 23)


def committed() -> list[Scenario]:
    return list(read_catalogue(catalogue_path()).values())


def scenario(name: str, start_day: int, end_day: int, kind: ScenarioKind) -> Scenario:
    """A scenario from 22:00 of `start_day` to 01:00 of `end_day` (UTC+8), of the first day."""
    start = at(start_day, 22)
    return Scenario(name, kind, start.date(), start, at(end_day, 1), 0, False)


def test_every_dataset_day_of_the_committed_catalogue_has_one_role_and_no_other_day_has_one():
    # The catalogue has one day scenario per dataset day; an integration test holds it equal
    # to what the labels and the dataset's days give.
    days = sorted(s.day for s in committed() if s.kind is ScenarioKind.DAY)

    assert days == sorted(DAY_ROLES)


def test_no_scenario_of_the_committed_catalogue_touches_days_of_two_roles():
    for each in committed():
        roles = {DAY_ROLES[day] for day in each.window.days()}

        assert roles == {each.role}, each.name


def test_a_scenario_crossing_midnight_has_the_role_of_its_day_shared_by_the_next():
    crossing = scenario("2021-03-09-10", 9, 10, ScenarioKind.INCIDENT)

    assert crossing.window.days() == [D09, date(2021, 3, 10)]
    assert crossing.role is DayRole.TUNING


def test_day_roles_are_the_decided_split():
    # `.claude/decisions/evaluation.md`, 2026-12-02: four train, three tuning, three eval.
    assert [list(DAY_ROLES.values()).count(role) for role in DayRole] == [4, 3, 3]
    assert (DAY_ROLES[D04], DAY_ROLES[D07], DAY_ROLES[D09], DAY_ROLES[D23]) == (
        DayRole.TRAIN,
        DayRole.TRAIN,
        DayRole.TUNING,
        DayRole.EVAL,
    )


def test_day_role_of_a_day_that_is_not_a_dataset_day_raises_naming_it_and_the_dataset_days():
    with pytest.raises(DayRoleError) as raised:
        day_role(date(2021, 3, 8))

    known = ", ".join(str(day) for day in DAY_ROLES)
    assert str(raised.value) == f"Day 2021-03-08 has no role. Expected a dataset day: {known}"
    assert known.startswith("2021-03-04, 2021-03-05, ")


def test_window_role_of_days_of_two_roles_raises_naming_each():
    with pytest.raises(DayRoleError) as raised:
        window_role("Scenario x", [D07, D09])

    assert str(raised.value) == (
        "Scenario x touches days of 2 roles (2021-03-07 train, 2021-03-09 tuning). Expected the "
        "days of one role"
    )


def test_scenario_role_of_a_window_reaching_a_day_without_role_raises():
    with pytest.raises(DayRoleError, match="^Day 2021-03-08 has no role"):
        _ = scenario("2021-03-07-09", 7, 8, ScenarioKind.INCIDENT).role


def test_require_time_order_of_an_eval_day_before_a_train_day_raises():
    with pytest.raises(DayRoleError, match="^eval day 2021-03-04 is not after tuning day"):
        _require_time_order({D04: DayRole.EVAL, D07: DayRole.TRAIN, D09: DayRole.TUNING})


def test_roles_in_order_lists_each_role_once_in_time_order():
    eval_day = scenario("2021-03-23-06", 23, 24, ScenarioKind.INCIDENT)
    train_day = scenario("2021-03-06-09", 6, 7, ScenarioKind.INCIDENT)

    assert roles_in_order([eval_day, train_day, eval_day]) == [DayRole.TRAIN, DayRole.EVAL]


def test_roles_line_of_scenarios_of_one_role_names_it():
    listed = [scenario("2021-03-09-10", 9, 10, ScenarioKind.INCIDENT)] * 2

    assert roles_line(listed) == "Day role: tuning"


def test_roles_line_of_scenarios_of_two_roles_says_it_is_no_role_s_number():
    listed = [
        scenario("2021-03-09-10", 9, 10, ScenarioKind.INCIDENT),
        scenario("2021-03-04-09", 4, 5, ScenarioKind.INCIDENT),
    ]

    assert roles_line(listed) == "DAY ROLES POOLED: train, tuning: not the number of one role"


def test_roles_line_with_an_eval_scenario_names_each_and_the_grant():
    listed = [
        scenario("2021-03-23-06", 23, 24, ScenarioKind.INCIDENT),
        scenario("2021-03-09-10", 9, 10, ScenarioKind.INCIDENT),
        scenario("2021-03-24-06", 24, 25, ScenarioKind.INCIDENT),
    ]

    assert roles_line(listed) == (
        "EVAL DAYS SCORED, granted by the owner: 2021-03-23-06, 2021-03-24-06. Day roles "
        "pooled: tuning, eval"
    )


def test_require_eval_days_granted_without_the_grant_raises_naming_each_eval_scenario():
    listed = [
        scenario("2021-03-04-09", 4, 5, ScenarioKind.INCIDENT),
        scenario("2021-03-23-06", 23, 24, ScenarioKind.INCIDENT),
        scenario("2021-03-24-06", 24, 25, ScenarioKind.INCIDENT),
    ]

    with pytest.raises(EvalDaysNotGrantedError) as raised:
        require_eval_days_granted(listed, granted=False)

    assert str(raised.value) == (
        "2021-03-23-06, 2021-03-24-06: scenario(s) of an eval day. Scoring the eval days is the "
        "owner's decision, each time: expected no eval scenario, or --eval-days-granted-by-owner "
        "when the owner granted this scoring"
    )
    assert EVAL_DAYS_FLAG == "--eval-days-granted-by-owner"


def test_require_eval_days_granted_with_the_grant_returns_the_eval_scenarios():
    listed = [
        scenario("2021-03-23-06", 23, 24, ScenarioKind.INCIDENT),
        scenario("2021-03-09-10", 9, 10, ScenarioKind.INCIDENT),
    ]

    assert require_eval_days_granted(listed, granted=True) == ["2021-03-23-06"]


def test_require_eval_days_granted_without_an_eval_scenario_needs_no_grant():
    listed = [scenario("2021-03-09-10", 9, 10, ScenarioKind.INCIDENT)]

    assert require_eval_days_granted(listed, granted=False) == []


def test_owner_day_gives_a_dataset_day_itself_and_a_day_just_before_one_to_it():
    assert owner_day(at(9, 10)) == D09
    # 03-09's rows begin at 23:59 on 03-08, a day outside the dataset.
    assert owner_day(at(8, 23, 59)) == D09
    assert owner_day(at(3, 23, 59)) == date(2021, 3, 4)
    assert owner_day(at(14, 12)) is None


def test_train_days_are_the_train_days_of_the_day_roles():
    assert TRAIN_DAYS == tuple(sorted(d for d, r in DAY_ROLES.items() if r is DayRole.TRAIN))
    assert TRAIN_DAYS[0] == D04


def test_require_train_days_with_a_tuning_eval_or_unknown_day_raises_naming_each():
    with pytest.raises(TrainDaysOnlyError) as refused:
        require_train_days([D04, D09, date(2021, 3, 23), date(2021, 3, 8)])

    message = str(refused.value)
    assert "2021-03-09 (tuning)" in message
    assert "2021-03-23 (eval)" in message
    assert "2021-03-08 (no role)" in message
    assert "2021-03-04 (" not in message
    assert "2021-03-08 (no role), 2021-03-09 (tuning), 2021-03-23 (eval):" in message
    assert "Expected days of ['2021-03-04', '2021-03-05', '2021-03-06', '2021-03-07']" in message


def test_require_train_days_returns_the_train_days_sorted_once():
    assert require_train_days([date(2021, 3, 5), D04, date(2021, 3, 5)]) == [D04, date(2021, 3, 5)]
