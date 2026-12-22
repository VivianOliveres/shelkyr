"""The supplied-trigger stage (`scoring.supplied_trigger`): one trigger per incident at its t0,
an id the scoring joins back on, and nothing but two instants reaching the explainer."""

import threading
from collections.abc import Sequence
from datetime import datetime, timedelta

import pytest
from replayer_bronze import at

from scoring.detection import Incident
from scoring.root_cause import Candidate, Element, TooManyCandidatesError
from scoring.supplied_trigger import (
    STAGE,
    WAITS,
    Trigger,
    explain_supplied,
    explain_triggers,
    supplied_triggers,
)

EARLY = Incident(at(9, 10, 0), "Tomcat01", "high CPU usage")
LATE = Incident(at(9, 10, 11), "Mysql02", "network latency")


class Spy:
    """An explainer that records every call and names `Tomcat01`, high CPU usage, at the
    trigger time, `copies` times."""

    def __init__(self, copies: int = 1) -> None:
        self.calls: list[tuple] = []
        self.copies = copies

    def explain(self, *args: object, **kwargs: object) -> Sequence[Candidate]:
        self.calls.append((args, kwargs))
        trigger_time = args[0]
        assert isinstance(trigger_time, datetime)
        return [Candidate("Tomcat01", "high CPU usage", trigger_time)] * self.copies


def test_waits_are_three_five_and_ten_minutes_and_the_stage_is_named():
    assert WAITS == (timedelta(seconds=180), timedelta(seconds=300), timedelta(seconds=600))
    assert STAGE == "trigger supplied at t0"


def test_supplied_triggers_give_one_trigger_per_incident_at_its_t0_in_time_order():
    triggered = supplied_triggers("2021-03-09-day", [LATE, EARLY])

    assert triggered == [
        (Trigger("2021-03-09-day/01", EARLY.t0), EARLY),
        (Trigger("2021-03-09-day/02", LATE.t0), LATE),
    ]


def test_explain_supplied_gives_the_explainer_the_trigger_time_and_its_wait_only():
    spy = Spy()

    explain_supplied(spy, supplied_triggers("s", [EARLY, LATE]), WAITS[1])

    assert spy.calls == [
        ((EARLY.t0, EARLY.t0 + WAITS[1]), {}),
        ((LATE.t0, LATE.t0 + WAITS[1]), {}),
    ]


def test_explain_supplied_scores_each_incident_and_keeps_its_trigger():
    explained = explain_supplied(Spy(), supplied_triggers("s", [EARLY, LATE]), WAITS[0])

    assert [trigger.trigger_id for trigger, _ in explained] == ["s/01", "s/02"]
    early, late = (result for _, result in explained)
    assert early.incident == EARLY and early.ranks[Element.ALL] == 1
    assert late.incident == LATE and late.ranks[Element.ALL] is None


def test_explain_supplied_with_a_wait_that_is_not_one_of_the_three_raises_naming_it():
    with pytest.raises(ValueError, match=r"240.0 s.*\[180.0, 300.0, 600.0\]"):
        explain_supplied(Spy(), supplied_triggers("s", [EARLY]), timedelta(seconds=240))


def test_explain_supplied_with_too_many_candidates_raises():
    with pytest.raises(TooManyCandidatesError):
        explain_supplied(Spy(copies=4), supplied_triggers("s", [EARLY]), WAITS[0])


def test_explain_supplied_explains_the_triggers_in_time_order_whatever_the_order_given():
    spy = Spy()
    late = supplied_triggers("2021-03-12-day", [LATE])
    early = supplied_triggers("2021-03-09-day", [EARLY])

    explained = explain_supplied(spy, late + early, WAITS[0])

    assert [args[0] for args, _ in spy.calls] == [EARLY.t0, LATE.t0]
    assert [trigger.trigger_id for trigger, _ in explained] == [
        "2021-03-09-day/01",
        "2021-03-12-day/01",
    ]


def test_trigger_read_until_is_its_time_plus_the_wait():
    assert Trigger("s/01", EARLY.t0).read_until(WAITS[2]) == EARLY.t0 + timedelta(minutes=10)


# The explanation alone, shared with the end-to-end stage.


def test_explain_triggers_gives_each_trigger_its_candidates_in_time_order_without_scoring():
    spy = Spy(copies=3)
    late, early = Trigger("b/2", LATE.t0), Trigger("a/1", EARLY.t0)

    explained = explain_triggers(spy, [late, early], WAITS[1])

    assert [trigger for trigger, _ in explained] == [early, late]
    assert explained[0][1] == (Candidate("Tomcat01", "high CPU usage", EARLY.t0),) * 3
    assert spy.calls == [((EARLY.t0, EARLY.t0 + WAITS[1]), {}), ((LATE.t0, LATE.t0 + WAITS[1]), {})]


def test_explain_triggers_of_equal_times_follow_the_trigger_id():
    spy = Spy()
    second, first = Trigger("s/000002", EARLY.t0), Trigger("s/000001", EARLY.t0)

    explained = explain_triggers(spy, [second, first], WAITS[0])

    assert [trigger.trigger_id for trigger, _ in explained] == ["s/000001", "s/000002"]


def test_explain_triggers_with_too_many_candidates_raises_naming_the_trigger():
    with pytest.raises(TooManyCandidatesError, match=r"^4 candidate\(s\) for the trigger s/7\. "):
        explain_triggers(Spy(copies=4), [Trigger("s/7", EARLY.t0)], WAITS[0])


def test_explain_triggers_keeps_an_answer_of_no_candidate():
    explained = explain_triggers(Spy(copies=0), [Trigger("s/7", EARLY.t0)], WAITS[0])

    assert explained == [(Trigger("s/7", EARLY.t0), ())]


def test_explain_triggers_with_a_wait_that_is_not_one_of_the_three_raises_before_any_call():
    spy = Spy()

    with pytest.raises(ValueError, match="240.0 s"):
        explain_triggers(spy, [Trigger("s/7", EARLY.t0)], timedelta(seconds=240))

    assert spy.calls == []


class Unusable(Spy):
    """An explainer without a usable answer at `EARLY`'s time."""

    def explain(self, *args: object, **kwargs: object) -> Sequence[Candidate] | None:  # type: ignore[override]
        found = super().explain(*args, **kwargs)
        return None if args[0] == EARLY.t0 else found


def test_explain_triggers_keeps_no_usable_answer_apart_from_no_candidate():
    explained = explain_triggers(Unusable(), [Trigger("s/1", EARLY.t0)], WAITS[0])

    assert explained == [(Trigger("s/1", EARLY.t0), None)]


def test_explain_supplied_scores_no_usable_answer_as_no_candidate():
    early, late = explain_supplied(Unusable(), supplied_triggers("s", [EARLY, LATE]), WAITS[0])

    assert early[1].candidates == () and early[1].ranks[Element.TIME] is None
    assert len(late[1].candidates) == 1


class Waiting:
    """An explainer whose calls return only once `together` of them are open at the same time."""

    def __init__(self, together: int) -> None:
        self.open = threading.Barrier(together, timeout=10)

    def explain(self, trigger_time: datetime, read_until: datetime) -> Sequence[Candidate]:
        self.open.wait()
        return [Candidate("Tomcat01", "high CPU usage", trigger_time)]


def test_explain_supplied_with_workers_overlaps_the_calls_and_keeps_the_time_order():
    triggered = supplied_triggers("s", [LATE, EARLY])

    explained = explain_supplied(Waiting(2), triggered, WAITS[0], workers=2)

    assert [trigger.time for trigger, _ in explained] == [EARLY.t0, LATE.t0]
    assert [result.candidates[0].time for _, result in explained] == [EARLY.t0, LATE.t0]


def test_explain_triggers_without_workers_calls_in_the_thread_of_the_caller():
    threads = []

    class Where:
        def explain(self, trigger_time: datetime, read_until: datetime) -> Sequence[Candidate]:
            threads.append(threading.current_thread())
            return []

    explain_triggers(Where(), [Trigger("s/1", EARLY.t0)], WAITS[0])

    assert threads == [threading.current_thread()]


def test_explain_triggers_with_workers_raises_the_error_of_a_call():
    with pytest.raises(TooManyCandidatesError, match="the trigger s/7"):
        explain_triggers(Spy(copies=4), [Trigger("s/7", EARLY.t0)], WAITS[0], workers=2)


def test_explain_triggers_never_overlaps_more_calls_than_its_workers():
    lock, now, most = threading.Lock(), 0, 0
    two = threading.Barrier(2, timeout=10)  # the calls run two by two, so two are open at once

    class Counting:
        def explain(self, trigger_time: datetime, read_until: datetime) -> Sequence[Candidate]:
            nonlocal now, most
            with lock:
                now += 1
                most = max(most, now)
            two.wait()
            with lock:
                now -= 1
            return []

    triggers = [Trigger(f"s/{n:02}", EARLY.t0 + timedelta(minutes=n)) for n in range(40)]

    explain_triggers(Counting(), triggers, WAITS[0], workers=2)

    assert most == 2
