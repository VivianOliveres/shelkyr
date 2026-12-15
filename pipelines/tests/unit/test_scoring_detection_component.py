"""The matching of a detection that names a component (`scoring.detection`;
`.claude/decisions/evaluation.md`, 2026-12-15): first to the earliest incident not yet matched
on that component whose window contains it, then, for every detection still unmatched, by time
alone as before. And the count "found on its own component".

Synthetic incidents and detections of production shape: aware instants on the minute,
components and reasons of the dataset's lists, a null component for a detector that names
none (the static threshold, the fixed rate)."""

from datetime import timedelta

import pytest
from replayer_bronze import at

from replayer.window import ReplayWindow
from scoring.detection import (
    Detection,
    Exclusion,
    ExclusionCategory,
    Incident,
    Verdict,
    match_detections,
    pool_scores,
    score_detections,
)

NO_EXCLUSIONS = ()
OWN = "detection.incidents_found_on_own_component"
WINDOW = ReplayWindow(at(12, 10), at(12, 13))  # 2021-03-12, 10:00 to 13:00 UTC+8
# The case that raised the decision: IG02's own detection given to an earlier Mysql01.
MYSQL01 = Incident(at(12, 10, 14), "Mysql01", "network latency")  # window 10:13 to 10:29
IG02 = Incident(at(12, 10, 24), "IG02", "high CPU usage")  # window 10:23 to 10:39
MYSQL02 = Incident(at(12, 11, 30), "Mysql02", "network latency")  # window 11:29 to 11:45


def detection(sequence: int, component: str | None, hour: int, minute: int) -> Detection:
    """A detection of 2021-03-12 at a UTC+8 wall time."""
    stage = "fixed_rate" if component is None else "robust_z"
    return Detection(sequence, at(12, hour, minute), stage, component)


def verdicts_of(verdicts) -> list[tuple[int, Verdict, Incident | None]]:
    return [(v.detection.sequence, v.verdict, v.incident) for v in verdicts]


def test_a_detection_goes_to_the_incident_on_its_component_over_an_earlier_one():
    # 10:26 lies in both windows: by time alone it would be Mysql01's, the earliest.
    score = score_detections([MYSQL01, IG02], [detection(0, "IG02", 10, 26)], WINDOW, ())

    assert verdicts_of(score.verdicts) == [(0, Verdict.MATCH, IG02)]
    assert score.verdicts[0].within == (MYSQL01, IG02)
    assert [(o.incident, o.match is not None) for o in score.outcomes] == [
        (MYSQL01, False),
        (IG02, True),
    ]
    assert score.metrics[OWN] == 1


def test_a_later_detection_on_the_component_takes_its_incident_from_an_earlier_one_elsewhere():
    # Tomcat01 at 11:31 first, then Mysql02's own at 11:34: Mysql02 is matched by its own, and
    # the Tomcat01 detection, inside the window of a matched incident, is a duplicate.
    detections = [detection(0, "Tomcat01", 11, 31), detection(1, "Mysql02", 11, 34)]

    score = score_detections([MYSQL02], detections, WINDOW, NO_EXCLUSIONS)

    assert verdicts_of(score.verdicts) == [
        (0, Verdict.DUPLICATE, None),
        (1, Verdict.MATCH, MYSQL02),
    ]
    assert score.outcomes[0].delay == timedelta(minutes=4)
    assert score.metrics["detection.duplicates"] == 1
    assert score.metrics[OWN] == 1


def test_a_detection_with_no_incident_on_its_component_in_reach_matches_by_time_not_own():
    # IG02 has an incident, but its window does not hold 10:14: the second pass gives Mysql01.
    score = score_detections([MYSQL01, IG02], [detection(0, "IG02", 10, 14)], WINDOW, ())

    assert verdicts_of(score.verdicts) == [(0, Verdict.MATCH, MYSQL01)]
    assert score.metrics["detection.incidents_detected"] == 1
    assert score.metrics[OWN] == 0


def test_two_incidents_on_one_component_with_overlapping_windows_are_matched_in_order():
    first = Incident(at(12, 10, 12), "IG01", "high CPU usage")  # window 10:11 to 10:27
    second = Incident(at(12, 10, 20), "IG01", "high memory usage")  # window 10:19 to 10:35
    # Given out of order: the earliest detection goes to the earliest incident.
    detections = [detection(5, "IG01", 10, 22), detection(4, "IG01", 10, 21)]

    score = score_detections([second, first], detections, WINDOW, NO_EXCLUSIONS)

    assert verdicts_of(score.verdicts) == [
        (4, Verdict.MATCH, first),
        (5, Verdict.MATCH, second),
    ]
    assert score.metrics[OWN] == 2


def test_a_detection_without_component_leaves_the_first_pass_to_the_detections_after_it():
    # Two stages of one run: a null one at 10:05, outside every window, then IG02's own.
    detections = [detection(0, None, 10, 5), detection(1, "IG02", 10, 26)]

    verdicts = match_detections([MYSQL01, IG02], detections, NO_EXCLUSIONS)

    assert verdicts_of(verdicts) == [
        (0, Verdict.FALSE_POSITIVE, None),
        (1, Verdict.MATCH, IG02),
    ]


def test_the_first_pass_takes_the_earliest_free_incident_on_the_component():
    first = Incident(at(12, 10, 12), "IG01", "high CPU usage")  # window 10:11 to 10:27
    second = Incident(at(12, 10, 20), "IG01", "high memory usage")  # window 10:19 to 10:35
    # The second's own detection comes first in time: it is in both windows, so it takes the
    # first; the later one, in the second's window only, takes the second.
    detections = [detection(0, "IG01", 10, 26), detection(1, "IG01", 10, 30)]

    verdicts = match_detections([first, second], detections, NO_EXCLUSIONS)

    assert verdicts_of(verdicts) == [(0, Verdict.MATCH, first), (1, Verdict.MATCH, second)]


def test_an_incident_window_still_wins_over_an_exclusion_and_outside_every_window_as_before():
    tomcat = Incident(at(12, 10, 12), "Tomcat01", "high CPU usage")  # window 10:11 to 10:27
    # First wrong 10:20, back at level 10:30: window 10:19 to 10:45.
    around = Exclusion(at(12, 10, 20), at(12, 10, 30), "2021-03-12-1020", ExclusionCategory.LOOSE)
    detections = [
        detection(0, "Mysql01", 10, 21),  # in both: Tomcat01 is matched by its own, a duplicate
        detection(1, "Tomcat01", 10, 25),  # its own incident, in both windows
        detection(2, "Tomcat01", 10, 30),  # the exclusion only
        detection(3, "IG02", 12, 40),  # nothing
    ]

    score = score_detections([tomcat], detections, WINDOW, [around])

    assert verdicts_of(score.verdicts) == [
        (0, Verdict.DUPLICATE, None),
        (1, Verdict.MATCH, tomcat),
        (2, Verdict.EXCLUDED, None),
        (3, Verdict.FALSE_POSITIVE, None),
    ]
    assert score.verdicts[2].exclusion == around
    assert score.metrics[OWN] == 1


def one_pass(
    incidents: list[Incident], detections: list[Detection], exclusions: list[Exclusion]
) -> list[tuple[int, Verdict, Incident | None]]:
    """The matching of 2026-11-30, by time alone, written out as the oracle of a run whose
    detections name no component."""
    ordered = sorted(incidents)
    matched: set[int] = set()
    found = []
    for d in sorted(detections, key=lambda d: (d.detected_at, d.sequence)):
        within = [
            i for i, incident in enumerate(ordered) if incident.window_contains(d.detected_at)
        ]
        free = [i for i in within if i not in matched]
        if free:
            matched.add(free[0])
            found.append((d.sequence, Verdict.MATCH, ordered[free[0]]))
        elif within:
            found.append((d.sequence, Verdict.DUPLICATE, None))
        elif any(e.window_contains(d.detected_at) for e in exclusions):
            found.append((d.sequence, Verdict.EXCLUDED, None))
        else:
            found.append((d.sequence, Verdict.FALSE_POSITIVE, None))
    return found


@pytest.mark.parametrize("component", [None, "apache01"])
def test_detections_naming_no_incident_component_are_matched_by_time_alone(component):
    # Five incidents with chained overlapping windows, an exclusion, a detection every three
    # minutes: matches, duplicates, excluded and false positives, each as by time alone.
    incidents = [
        Incident(at(12, 10, 12), "Tomcat01", "high CPU usage"),
        Incident(at(12, 10, 20), "Mysql01", "network latency"),
        Incident(at(12, 10, 24), "IG02", "high CPU usage"),
        Incident(at(12, 10, 24), "Redis01", "high memory usage"),
        Incident(at(12, 11, 50), "MG01", "network packet loss"),
    ]
    outage = Exclusion(at(12, 11, 10), at(12, 11, 20), "2021-03-12-1110", ExclusionCategory.STRICT)
    start = at(12, 10, 5)
    detections = [
        Detection(i, start + i * timedelta(minutes=3), "fixed_rate", component) for i in range(55)
    ]

    score = score_detections(incidents, detections, WINDOW, [outage])

    assert verdicts_of(score.verdicts) == one_pass(incidents, detections, [outage])
    assert {v.verdict for v in score.verdicts} == set(Verdict)
    assert score.metrics[OWN] == 0


def test_the_count_found_on_its_own_component_is_recomputed_on_the_pool():
    # Morning: Mysql01 found by an IG02 detection, IG02 by its own. Noon: Mysql02 by its own.
    morning = score_detections(
        [MYSQL01, IG02],
        [detection(0, "IG02", 10, 14), detection(1, "IG02", 10, 26)],
        ReplayWindow(at(12, 10), at(12, 11)),
        NO_EXCLUSIONS,
    )
    noon = score_detections(
        [MYSQL02], [detection(0, "Mysql02", 11, 31)], ReplayWindow(at(12, 11), at(12, 12)), ()
    )

    pooled = pool_scores([morning, noon])

    assert (morning.metrics[OWN], noon.metrics[OWN]) == (1, 1)
    assert pooled.metrics[OWN] == 2
    assert pooled.metrics["detection.incidents_detected"] == 3


def test_an_outcome_is_on_its_own_component_only_when_its_match_names_it():
    score = score_detections(
        [MYSQL01, IG02],
        [detection(0, "IG02", 10, 14), detection(1, None, 10, 26)],
        WINDOW,
        NO_EXCLUSIONS,
    )

    assert [o.match is not None for o in score.outcomes] == [True, True]
    assert [o.on_own_component for o in score.outcomes] == [False, False]
    assert score.metrics[OWN] == 0


def test_a_missed_incident_is_not_on_its_own_component():
    score = score_detections([IG02], [], WINDOW, NO_EXCLUSIONS)

    assert [o.on_own_component for o in score.outcomes] == [False]


def test_verdicts_stay_in_the_order_of_detected_at_then_sequence():
    detections = [detection(1, "Mysql01", 10, 26), detection(0, "IG02", 10, 26)]

    verdicts = match_detections([MYSQL01, IG02], detections, NO_EXCLUSIONS)

    assert verdicts_of(verdicts) == [(0, Verdict.MATCH, IG02), (1, Verdict.MATCH, MYSQL01)]
