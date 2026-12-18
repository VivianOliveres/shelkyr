"""The role of each dataset day: train, tuning or eval (`.claude/decisions/evaluation.md`,
2026-12-02, "The ten days are split in time"). `DAY_ROLES` is the ONE assignment: every
command, test and report reads it from here (`rca-evaluation` rule 5).

A scenario's role is its day's (`scoring.scenarios.Scenario.role`); a window touching days of
two roles has none, and no scenario of the catalogue does
(`tests/unit/test_scoring_day_roles.py`). Every dataset day has exactly one role: a test holds
the keys equal to the day scenarios of the committed catalogue, an integration test equal to
the dataset's days.

Scoring an eval day is the owner's decision, each time: a replay or an aggregation that
would score a scenario of an eval day is refused (`require_eval_days_granted`) unless the
command is given `EVAL_DAYS_FLAG`, and the run or the result then says so. Pure: dates only,
no label is read (the replayer's entry point imports it).
"""

from collections.abc import Sequence
from datetime import date, datetime, timedelta
from enum import StrEnum
from typing import TYPE_CHECKING

from storage.paths import partition_date

if TYPE_CHECKING:  # scoring.scenarios imports this module for `Scenario.role`
    from scoring.scenarios import Scenario

# One spelling for every command that can score a scenario (replay, replay-scenarios,
# aggregate).
EVAL_DAYS_FLAG = "--eval-days-granted-by-owner"


class DayRole(StrEnum):
    """In the order of time: nothing is learned from days after the ones a method is judged on."""

    TRAIN = "train"
    TUNING = "tuning"
    EVAL = "eval"


DAY_ROLES: dict[date, DayRole] = {
    date(2021, 3, 4): DayRole.TRAIN,
    date(2021, 3, 5): DayRole.TRAIN,
    date(2021, 3, 6): DayRole.TRAIN,
    date(2021, 3, 7): DayRole.TRAIN,
    date(2021, 3, 9): DayRole.TUNING,
    date(2021, 3, 10): DayRole.TUNING,
    date(2021, 3, 12): DayRole.TUNING,
    date(2021, 3, 23): DayRole.EVAL,
    date(2021, 3, 24): DayRole.EVAL,
    date(2021, 3, 25): DayRole.EVAL,
}


TRAIN_DAYS = tuple(sorted(day for day, role in DAY_ROLES.items() if role is DayRole.TRAIN))


class DayRoleError(ValueError):
    """A day without a role, or a window touching days of two roles."""


class TrainDaysOnlyError(ValueError):
    """A day that is not a train day was asked for, or would be read."""


class EvalDaysNotGrantedError(RuntimeError):
    """A scenario of an eval day would be scored without the owner's grant."""


def day_role(day: date) -> DayRole:
    """The role of a dataset day. Raises `DayRoleError` for a day that is not one."""
    if day not in DAY_ROLES:
        raise DayRoleError(
            f"Day {day} has no role. Expected a dataset day: "
            f"{', '.join(str(known) for known in DAY_ROLES)}"
        )
    return DAY_ROLES[day]


def require_train_days(days: Sequence[date]) -> list[date]:
    """`days` sorted, each once. Raises `TrainDaysOnlyError` naming any that is not a train day:
    what is fitted offline is fitted on train days only (`rca-evaluation` rule 1)."""
    refused = sorted({day for day in days if DAY_ROLES.get(day) is not DayRole.TRAIN})
    if refused:
        roles = ", ".join(f"{day} ({DAY_ROLES.get(day, 'no role')})" for day in refused)
        raise TrainDaysOnlyError(
            f"{roles}: not a train day. Expected days of {[str(day) for day in TRAIN_DAYS]}"
        )
    return sorted(set(days))


def owner_day(moment: datetime) -> date | None:
    """The dataset day that reports something starting at `moment`: its own day, or the next
    one when its own is not a dataset day (03-09's rows begin at 23:59 on 03-08); None when
    neither is."""
    day = partition_date(moment)
    if day in DAY_ROLES:
        return day
    following = day + timedelta(days=1)
    return following if following in DAY_ROLES else None


def window_role(name: str, days: Sequence[date]) -> DayRole:
    """The one role of the days a window touches (`name` names it in the error). Raises
    `DayRoleError` for a day without a role or days of two roles."""
    roles = {day: day_role(day) for day in days}
    distinct = set(roles.values())
    if len(distinct) != 1:
        found = ", ".join(f"{day} {role}" for day, role in roles.items())
        raise DayRoleError(
            f"{name} touches days of {len(distinct)} roles ({found}). Expected the days of one "
            "role"  # pragma: no mutate - error wording
        )
    return roles[days[0]]


def roles_in_order(scenarios: Sequence["Scenario"]) -> list[DayRole]:
    """The roles of `scenarios`, each once, in the order of `DayRole`."""
    present = {scenario.role for scenario in scenarios}
    return [role for role in DayRole if role in present]


def roles_line(scenarios: Sequence["Scenario"]) -> str:
    """The first line of a result over `scenarios`: the day roles pooled, and the eval
    scenarios when the owner granted scoring them, so a tuning-day number is never read as an
    eval number."""
    roles = roles_in_order(scenarios)
    pooled = ", ".join(roles)
    if DayRole.EVAL in roles:
        names = ", ".join(s.name for s in scenarios if s.role is DayRole.EVAL)
        return f"EVAL DAYS SCORED, granted by the owner: {names}. Day roles pooled: {pooled}"
    if len(roles) > 1:
        return f"DAY ROLES POOLED: {pooled}: not the number of one role"
    return f"Day role: {pooled}"


def require_eval_days_granted(scenarios: Sequence["Scenario"], granted: bool) -> list[str]:
    """The names of the scenarios of an eval day in `scenarios`, in order. Raises
    `EvalDaysNotGrantedError` naming them when there is one and `granted` is false."""
    names = [scenario.name for scenario in scenarios if scenario.role is DayRole.EVAL]
    if names and not granted:
        raise EvalDaysNotGrantedError(
            f"{', '.join(names)}: scenario(s) of an eval day. Scoring the eval days is the "
            "owner's decision, each time: expected no eval scenario, or "  # pragma: no mutate
            f"{EVAL_DAYS_FLAG} when the owner granted this scoring"
        )
    return names


def _require_time_order(roles: dict[date, DayRole]) -> None:
    """Every day of a role comes after every day of the roles before it."""
    order = list(DayRole)
    for earlier, later in zip(order, order[1:], strict=False):
        last = max(day for day, role in roles.items() if role is earlier)
        first = min(day for day, role in roles.items() if role is later)
        if not last < first:
            raise DayRoleError(f"{later} day {first} is not after {earlier} day {last}")


_require_time_order(DAY_ROLES)
