"""The end-to-end stage (`scoring.end_to_end`): a trigger per detection carrying its time only,
the dismissed detections removed before the second detection scoring, and each incident
scored on the candidates of the detection the matching gave it."""

import threading
from datetime import datetime, timedelta

import pytest
from replayer_bronze import at

from replayer.window import ReplayWindow
from scoring.detection import (
    Detection,
    Exclusion,
    ExclusionCategory,
    Incident,
    MixedExclusionsError,
    Verdict,
    score_detections,
)
from scoring.end_to_end import (
    STAGE,
    DetectionExplained,
    detection_trigger,
    explain_detections,
    explain_incidents,
    root_cause_scores,
    without_dismissed,
)
from scoring.root_cause import Candidate, Element
from scoring.supplied_trigger import WAITS, Trigger

WINDOW = ReplayWindow(at(9, 10), at(9, 12))
OTHER = ReplayWindow(at(12, 10), at(12, 12))
TOMCAT = Incident(at(9, 10, 30), "Tomcat01", "high CPU usage")
MYSQL = Incident(at(9, 11, 20), "Mysql02", "network latency")
REDIS = Incident(at(12, 10, 30), "Redis01", "high memory usage")
NONE: tuple = ()  # no exclusion


def detection(sequence: int, moment: datetime, component: str | None = "Tomcat01") -> Detection:
    return Detection(sequence, moment, "rule_levels", component)


class Stub:
    """An explainer that records its calls, dismisses at the times of `dismiss` and otherwise
    names Tomcat01, high CPU usage, then Mysql02, network latency, at the trigger time."""

    def __init__(self, dismiss: tuple[datetime, ...] = ()) -> None:
        self.calls: list[tuple] = []
        self.dismiss = dismiss

    def explain(self, *args: object, **kwargs: object) -> tuple[Candidate, ...]:
        self.calls.append((args, kwargs))
        trigger_time = args[0]
        assert isinstance(trigger_time, datetime)
        if trigger_time in self.dismiss:
            return ()
        return (
            Candidate("Tomcat01", "high CPU usage", trigger_time),
            Candidate("Mysql02", "network latency", trigger_time),
        )


def test_the_stage_is_named():
    assert STAGE == "end to end, on the detector's detections"


def test_detection_trigger_carries_the_detection_time_and_a_padded_id():
    found = detection_trigger("2021-03-09-day", detection(7, at(9, 10, 31)))

    assert found == Trigger("2021-03-09-day/000007", at(9, 10, 31))


def test_explain_detections_gives_the_explainer_each_detection_time_and_its_wait_only():
    stub = Stub()
    late = detection(0, at(12, 10, 32), "Redis01")
    early = (detection(3, at(9, 10, 31)), detection(1, at(9, 10, 31), None))

    explained = explain_detections(stub, [("b", [late]), ("a", list(early))], WAITS[1])

    # Across the runs in time order; equal times by id, the order of the matching.
    assert stub.calls == [
        ((at(9, 10, 31), at(9, 10, 36)), {}),
        ((at(9, 10, 31), at(9, 10, 36)), {}),
        ((at(12, 10, 32), at(12, 10, 37)), {}),
    ]
    assert [(e.scenario, e.detection.sequence) for e in explained] == [("a", 1), ("a", 3), ("b", 0)]
    assert explained[2].trigger == Trigger("b/000000", at(12, 10, 32))
    assert explained[2].candidates[0] == Candidate("Tomcat01", "high CPU usage", at(12, 10, 32))
    assert not explained[2].dismissed


def test_a_detection_explained_with_no_candidate_is_dismissed():
    stub = Stub(dismiss=(at(9, 10, 31),))

    (explained,) = explain_detections(stub, [("a", [detection(0, at(9, 10, 31))])], WAITS[1])

    assert explained.dismissed
    assert explained.candidates == ()


def test_a_detection_without_a_usable_answer_is_not_dismissed_and_has_no_candidate():
    class Unusable:
        def explain(self, trigger_time: datetime, read_until: datetime) -> None:
            return None

    runs = [("a", [detection(0, at(9, 10, 31))])]

    (explained,) = explain_detections(Unusable(), runs, WAITS[1])

    assert not explained.answered
    assert not explained.dismissed
    assert explained.candidates == ()


def test_explain_detections_with_workers_overlaps_the_calls_and_keeps_the_time_order():
    both = threading.Barrier(2, timeout=10)  # broken unless two calls are open at once

    class Waiting(Stub):
        def explain(self, *args: object, **kwargs: object) -> tuple[Candidate, ...]:
            both.wait()
            return super().explain(*args, **kwargs)

    runs = [("b", [detection(0, at(12, 10, 32))]), ("a", [detection(1, at(9, 10, 31))])]

    explained = explain_detections(Waiting(), runs, WAITS[1], workers=2)

    assert explained == explain_detections(Stub(), runs, WAITS[1])


# The two detection rows.


def scored(*detections: Detection, exclusions: tuple = NONE):
    return score_detections([TOMCAT, MYSQL], list(detections), WINDOW, exclusions)


def test_without_dismissed_with_nothing_dismissed_scores_the_same():
    score = scored(detection(0, at(9, 10, 31)), detection(1, at(9, 11, 50)))

    again = without_dismissed(score, set(), NONE)

    assert again.metrics == score.metrics
    assert again.verdicts == score.verdicts


def test_without_dismissed_a_dismissed_false_positive_is_one_fewer():
    score = scored(detection(0, at(9, 10, 31)), detection(1, at(9, 11, 50)))
    assert score.metrics["detection.false_positives"] == 1

    again = without_dismissed(score, {1}, NONE)

    assert again.metrics["detection.false_positives"] == 0
    assert again.metrics["detection.incidents_detected"] == 1
    assert [v.detection.sequence for v in again.verdicts] == [0]


def test_without_dismissed_a_dismissed_match_leaves_its_incident_missed():
    score = scored(detection(0, at(9, 10, 31)))

    again = without_dismissed(score, {0}, NONE)

    assert again.metrics["detection.incidents_detected"] == 0
    assert again.outcomes[0].match is None


def test_without_dismissed_a_dismissed_match_leaves_its_incident_to_a_later_duplicate():
    score = scored(detection(0, at(9, 10, 31)), detection(1, at(9, 10, 33), "Mysql01"))
    assert [v.verdict for v in score.verdicts] == [Verdict.MATCH, Verdict.DUPLICATE]

    again = without_dismissed(score, {0}, NONE)

    assert [v.verdict for v in again.verdicts] == [Verdict.MATCH]
    assert again.outcomes[0].match == detection(1, at(9, 10, 33), "Mysql01")


def test_without_dismissed_with_another_list_of_exclusions_refuses():
    score = scored(detection(0, at(9, 10, 31)))
    other = (Exclusion(at(9, 11, 40), at(9, 11, 45), "x", ExclusionCategory.STRICT),)

    with pytest.raises(MixedExclusionsError, match="Expected the same list"):
        without_dismissed(score, set(), other)


def test_without_dismissed_keeps_the_exclusions_it_was_scored_with():
    exclusions = (Exclusion(at(9, 11, 40), at(9, 11, 45), "x", ExclusionCategory.STRICT),)
    score = scored(detection(0, at(9, 11, 50)), exclusions=exclusions)

    again = without_dismissed(score, set(), exclusions)

    assert [v.verdict for v in again.verdicts] == [Verdict.EXCLUDED]


# Root cause by incident.


def explained_of(scenario: str, score, stub: Stub) -> list[DetectionExplained]:
    return explain_detections(
        stub, [(scenario, [v.detection for v in score.verdicts])], timedelta(seconds=300)
    )


def test_explain_incidents_gives_each_incident_the_candidates_of_its_matched_detection():
    # The Tomcat01 incident is matched at 10:31 (within a minute of t0); Mysql02 is missed.
    score = scored(detection(0, at(9, 10, 31)), detection(1, at(9, 11, 50)))
    explained = explained_of("a", score, Stub())

    tomcat, mysql = explain_incidents([("a", score)], explained)

    assert tomcat.scenario == "a"
    assert tomcat.outcome.match == detection(0, at(9, 10, 31))
    assert tomcat.result.candidates == explained[0].candidates
    assert tomcat.result.ranks == {e: 1 for e in Element}
    assert mysql.outcome.match is None
    assert mysql.result.candidates == ()
    assert mysql.result.ranks == dict.fromkeys(Element)


def test_explain_incidents_scores_a_detection_far_from_t0_wrong_on_the_time():
    score = scored(detection(0, at(9, 10, 35)))  # 5 minutes after t0

    tomcat, _ = explain_incidents([("a", score)], explained_of("a", score, Stub()))

    assert tomcat.result.ranks[Element.TIME] is None
    assert tomcat.result.ranks[Element.COMPONENT] == 1


def test_explain_incidents_after_a_dismissal_reads_the_detection_that_took_over():
    first, later = detection(0, at(9, 10, 31)), detection(1, at(9, 10, 33), "Mysql01")
    score = scored(first, later)
    explained = explained_of("a", score, Stub(dismiss=(first.detected_at,)))

    after = without_dismissed(score, {0}, NONE)
    tomcat, _ = explain_incidents([("a", after)], explained)

    assert tomcat.outcome.match == later
    assert tomcat.result.candidates == explained[1].candidates
    assert tomcat.result.ranks[Element.TIME] is None  # 3 minutes after t0


def test_explain_incidents_joins_on_the_scenario_and_sorts_the_incidents_by_t0():
    # The same sequence on two runs: the candidates carry their trigger time, so a join on the
    # sequence alone would give one incident the other's.
    on_12 = score_detections([REDIS], [detection(0, at(12, 10, 31), "Redis01")], OTHER, NONE)
    on_09 = scored(detection(0, at(9, 10, 31)), detection(1, at(9, 11, 50)))
    stub = Stub(dismiss=(at(9, 11, 50),))  # the false positive of 09
    explained = [*explained_of("12", on_12, stub), *explained_of("09", on_09, stub)]
    after = [
        ("12", without_dismissed(on_12, set(), NONE)),
        ("09", without_dismissed(on_09, {1}, NONE)),
    ]

    incidents = explain_incidents(after, explained)

    assert [i.outcome.incident for i in incidents] == [TOMCAT, MYSQL, REDIS]
    assert [i.scenario for i in incidents] == ["09", "09", "12"]
    assert incidents[0].result.candidates == explained[1].candidates
    assert incidents[0].result.candidates[0].time == at(9, 10, 31)
    assert incidents[1].result.candidates == ()  # missed
    assert incidents[2].result.candidates == explained[0].candidates
    assert incidents[2].result.candidates[0].time == at(12, 10, 31)


def test_root_cause_scores_pool_every_incident_then_the_detected_ones():
    score = scored(detection(0, at(9, 10, 31)))
    incidents = explain_incidents([("a", score)], explained_of("a", score, Stub()))

    every, detected = root_cause_scores(incidents)

    assert (every.metrics["root_cause.incidents"], every.metrics["root_cause.all_top1"]) == (2, 1)
    assert every.metrics["root_cause.incidents_without_candidate"] == 1
    assert (detected.metrics["root_cause.incidents"], detected.metrics["root_cause.all_top1"]) == (
        1,
        1,
    )
    assert detected.metrics["root_cause.all_top1_share"] == 1.0


def test_root_cause_scores_with_no_incident_detected_say_the_detected_shares_are_undefined():
    score = scored()
    every, detected = root_cause_scores(explain_incidents([("a", score)], []))

    assert every.metrics["root_cause.component_top3"] == 0
    assert detected.metrics["root_cause.incidents"] == 0
    assert "root_cause.component_top1_share" in detected.undefined
