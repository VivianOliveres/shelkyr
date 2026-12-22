"""Root-cause scoring (`scoring.root_cause`, `rca-evaluation` rule 9): one incident's ranked
candidates scored on component, reason and time, each alone, all three together, and
component and reason together, at top-1 and top-3; the pool over incidents with counts, shares
and the interval by incident; the breakdowns per reason and per component; invalid candidates
counted, never mapped."""

from datetime import timedelta

import numpy as np
import pytest
from replayer_bronze import at

from ml.evaluation import bootstrap_ci
from scoring.detection import (
    BOOTSTRAP_CONFIDENCE,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    Incident,
)
from scoring.root_cause import (
    CANDIDATES,
    COMPONENTS,
    REASONS,
    TIME_TOLERANCE,
    TOP_K,
    Candidate,
    Element,
    TooManyCandidatesError,
    UnknownLabelError,
    breakdown,
    pool_results,
    result_record,
    score_incident,
    scoring_params,
)
from scoring.visibility import REASON_KPI_PATTERNS

T0 = at(9, 10, 0)
INCIDENT = Incident(T0, "Tomcat01", "high CPU usage")


def right(**changes: object) -> Candidate:
    """A candidate right on all three elements, with `changes` applied."""
    fields: dict = {"component": "Tomcat01", "reason": "high CPU usage", "time": T0} | changes
    return Candidate(**fields)


# The closed lists and the constants.


def test_closed_lists_are_the_fourteen_components_and_eight_reasons_of_the_dataset():
    assert len(COMPONENTS) == len(set(COMPONENTS)) == 14
    assert len(REASONS) == len(set(REASONS)) == 8
    assert {"apache01", "IG02", "MG01", "Mysql02", "Redis01", "Tomcat04"} <= set(COMPONENTS)
    assert "JVM Out of Memory (OOM) Heap" in REASONS


def test_reasons_of_the_visibility_study_are_the_closed_list():
    # A second spelling of the reasons, as the keys of a mapping: held equal here.
    assert set(REASON_KPI_PATTERNS) == set(REASONS)


def test_candidates_and_tolerance_are_rule_nine():
    assert CANDIDATES == 3
    assert TIME_TOLERANCE == timedelta(minutes=1)
    assert TOP_K == (1, CANDIDATES)


# One incident.


def test_score_incident_with_the_right_candidate_first_is_right_on_everything_at_top_one():
    result = score_incident(INCIDENT, [right()])

    assert result.ranks == dict.fromkeys(Element, 1)
    assert all(result.correct(element, 1) for element in Element)


def test_score_incident_with_no_candidate_is_wrong_on_everything():
    result = score_incident(INCIDENT, [])

    assert result.ranks == dict.fromkeys(Element)
    assert not any(result.correct(element, CANDIDATES) for element in Element)


def test_score_incident_with_more_than_three_candidates_raises_naming_the_count():
    with pytest.raises(TooManyCandidatesError, match=r"4 candidate\(s\).*at most 3"):
        score_incident(INCIDENT, [right()] * 4)


def test_score_incident_with_three_candidates_scores_them():
    result = score_incident(INCIDENT, [right(component="Tomcat02")] * 2 + [right()])

    assert result.ranks[Element.ALL] == 3


def test_score_incident_ranks_each_element_by_its_first_right_candidate():
    candidates = [
        right(component="Tomcat02", reason="network latency"),  # right on time only
        right(component="Tomcat02"),  # right on reason and time
        right(reason="network latency", time=T0 + timedelta(minutes=5)),  # right on component
    ]

    result = score_incident(INCIDENT, candidates)

    assert result.ranks == {
        Element.COMPONENT: 3,
        Element.REASON: 2,
        Element.TIME: 1,
        Element.ALL: None,
        Element.COMPONENT_REASON: None,
    }
    assert result.correct(Element.REASON, 3) and not result.correct(Element.REASON, 1)


def test_score_incident_component_and_reason_together_need_one_candidate_right_on_both():
    # The second is right on both, its time off; the first is right on component and time.
    candidates = [
        right(reason="network latency"),
        right(time=T0 + timedelta(minutes=3)),
        right(),
    ]

    result = score_incident(INCIDENT, candidates)

    assert result.ranks[Element.COMPONENT_REASON] == 2
    assert result.ranks[Element.ALL] == 3
    assert not result.correct(Element.COMPONENT_REASON, 1)
    assert result.correct(Element.COMPONENT_REASON, CANDIDATES)


def test_score_incident_component_and_reason_on_two_candidates_are_not_together():
    result = score_incident(INCIDENT, [right(reason="network latency"), right(component="MG01")])

    assert (result.ranks[Element.COMPONENT], result.ranks[Element.REASON]) == (1, 2)
    assert result.ranks[Element.COMPONENT_REASON] is None


def test_score_incident_all_three_is_right_on_component_and_reason_together_too():
    result = score_incident(INCIDENT, [right(component="MG01"), right()])

    assert result.ranks[Element.ALL] == result.ranks[Element.COMPONENT_REASON] == 2


def test_score_incident_all_three_needs_one_candidate_right_on_each():
    # Each element is right on some candidate, never all three on the same one.
    candidates = [
        right(reason="network latency"),
        right(component="Tomcat02"),
        right(time=T0 + timedelta(minutes=2)),
    ]

    result = score_incident(INCIDENT, candidates)

    assert result.ranks[Element.ALL] is None
    assert (result.ranks[Element.COMPONENT], result.ranks[Element.REASON]) == (1, 2)


@pytest.mark.parametrize(
    ("offset", "is_right"),
    [
        (TIME_TOLERANCE, True),
        (-TIME_TOLERANCE, True),
        (TIME_TOLERANCE + timedelta(milliseconds=1), False),
        (-TIME_TOLERANCE - timedelta(milliseconds=1), False),
    ],
)
def test_score_incident_time_is_right_within_one_minute_of_t0_both_bounds_included(
    offset, is_right
):
    result = score_incident(INCIDENT, [right(time=T0 + offset)])

    assert result.correct(Element.TIME, 1) is is_right
    assert result.correct(Element.ALL, 1) is is_right


@pytest.mark.parametrize(
    "invalid",
    [
        right(component="Tomcat05"),  # a component off the list
        right(reason="high cpu usage"),  # a reason off the list, even a near spelling
    ],
)
def test_score_incident_an_invalid_candidate_is_right_on_nothing_and_keeps_its_rank(invalid):
    result = score_incident(INCIDENT, [invalid, right()])

    assert not invalid.valid
    assert result.ranks == dict.fromkeys(Element, 2)
    assert result.invalid == 1


def test_score_incident_of_a_label_outside_the_closed_lists_raises_naming_it():
    with pytest.raises(UnknownLabelError, match="'Tomcat09', 'disk full' not on the closed lists"):
        score_incident(Incident(T0, "Tomcat09", "disk full"), [right()])


def test_candidate_with_a_naive_time_raises_naming_it_and_the_expected_form():
    with pytest.raises(ValueError, match=r"2021-03-09T10:00:00 has no UTC offset.*aware instant"):
        Candidate("Tomcat01", "high CPU usage", T0.replace(tzinfo=None))


def test_score_incident_of_a_label_with_one_value_outside_the_lists_raises():
    with pytest.raises(UnknownLabelError, match="'disk full'"):
        score_incident(Incident(T0, "Tomcat01", "disk full"), [right()])


# The pool.


def results(rights: int, wrongs: int) -> list:
    """`rights` incidents found at top-1 on everything, then `wrongs` with no candidate."""
    incidents = [Incident(T0 + timedelta(hours=n), "Tomcat01", "high CPU usage") for n in range(9)]
    scored = [score_incident(i, [right(time=i.t0)]) for i in incidents[:rights]]
    return scored + [score_incident(i, []) for i in incidents[rights : rights + wrongs]]


def test_pool_results_counts_each_element_at_each_k_out_of_the_incidents():
    second = Incident(T0 + timedelta(hours=1), "Mysql01", "network latency")
    pooled = pool_results(
        [
            score_incident(INCIDENT, [right()]),
            score_incident(second, [right(time=second.t0), right(component="Mysql01")]),
        ]
    )

    m = pooled.metrics
    assert m["root_cause.incidents"] == 2
    assert (m["root_cause.component_top1"], m["root_cause.component_top3"]) == (1, 2)
    assert (m["root_cause.reason_top1"], m["root_cause.reason_top3"]) == (1, 1)
    assert (m["root_cause.time_top1"], m["root_cause.time_top3"]) == (2, 2)
    assert (m["root_cause.all_top1"], m["root_cause.all_top3"]) == (1, 1)
    assert m["root_cause.component_top3_share"] == 1.0
    assert m["root_cause.reason_top1_share"] == 0.5


def test_pool_results_counts_component_and_reason_together_with_its_share_and_interval():
    second = Incident(T0 + timedelta(hours=1), "Mysql01", "network latency")
    late = T0 + timedelta(minutes=5)
    pooled = pool_results(
        [
            score_incident(INCIDENT, [right(time=late)]),  # both at top-1, the time off
            score_incident(second, [right(time=second.t0), right(time=late, **MYSQL_LATENCY)]),
            score_incident(INCIDENT, [right(component="MG01")]),
        ]
    )

    m = pooled.metrics
    assert (m["root_cause.component_reason_top1"], m["root_cause.component_reason_top3"]) == (1, 2)
    assert m["root_cause.component_reason_top3_share"] == 2 / 3
    expected = bootstrap_ci(
        lambda _y, s: float(np.mean(s)),
        np.ones(3),
        np.asarray([1.0, 1.0, 0.0]),
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
        confidence=BOOTSTRAP_CONFIDENCE,
    )
    interval = (
        m["root_cause.component_reason_top3_ci_low"],
        m["root_cause.component_reason_top3_ci_high"],
    )
    assert interval == expected
    assert (m["root_cause.all_top1"], m["root_cause.all_top3"]) == (0, 0)


MYSQL_LATENCY = {"component": "Mysql01", "reason": "network latency"}


def test_pool_results_counts_candidates_invalid_ones_and_incidents_without_candidate():
    pooled = pool_results(
        [
            score_incident(INCIDENT, [right(component="Web01"), right(reason="x"), right()]),
            score_incident(INCIDENT, []),
        ]
    )

    assert pooled.metrics["root_cause.candidates"] == 3
    assert pooled.metrics["root_cause.invalid_candidates"] == 2
    assert pooled.metrics["root_cause.incidents_without_candidate"] == 1


def test_pool_results_interval_resamples_the_incidents_with_the_detection_scoring_bootstrap():
    pooled = pool_results(results(rights=3, wrongs=6))

    expected = bootstrap_ci(
        lambda _y, s: float(np.mean(s)),
        np.ones(9),
        np.asarray([1.0] * 3 + [0.0] * 6),
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
        confidence=BOOTSTRAP_CONFIDENCE,
    )
    m = pooled.metrics
    assert (m["root_cause.reason_top1_ci_low"], m["root_cause.reason_top1_ci_high"]) == expected
    assert expected[0] < 1 / 3 < expected[1]


def test_pool_results_of_no_incident_leaves_the_shares_undefined_never_zero():
    pooled = pool_results([])

    assert pooled.metrics["root_cause.incidents"] == 0
    assert "root_cause.all_top1_share" not in pooled.metrics
    assert "root_cause.all_top1_ci_low" not in pooled.metrics
    assert pooled.undefined["root_cause.all_top1_share"] == "no incident is scored"
    assert pooled.metrics["root_cause.all_top1"] == 0
    assert pooled.undefined["root_cause.component_reason_top3_ci_high"] == "no incident is scored"


# The breakdowns and the records.


def test_breakdown_counts_per_reason_and_per_component_the_incidents_and_the_right_ones():
    other = Incident(T0 + timedelta(hours=1), "Mysql01", "high CPU usage")
    scored = [
        score_incident(INCIDENT, [right()]),
        score_incident(other, [right(component="Tomcat01", time=other.t0)]),
    ]

    tables = breakdown(scored)

    assert tables["reason"]["high CPU usage"] == {
        "incidents": 2,
        "component_top1": 1,
        "component_top3": 1,
        "reason_top1": 2,
        "reason_top3": 2,
        "time_top1": 2,
        "time_top3": 2,
        "all_top1": 1,
        "all_top3": 1,
        "component_reason_top1": 1,
        "component_reason_top3": 1,
    }
    assert list(tables["component"]) == ["Mysql01", "Tomcat01"]
    assert tables["component"]["Mysql01"]["incidents"] == 1
    assert tables["component"]["Mysql01"]["component_top1"] == 0


def test_result_record_lists_the_label_the_candidates_their_validity_and_the_ranks():
    record = result_record(score_incident(INCIDENT, [right(component="Web01"), right()]))

    assert record["t0"] == "2021-03-09T02:00:00+00:00"
    assert (record["component"], record["reason"]) == ("Tomcat01", "high CPU usage")
    assert record["candidates"][0] == {
        "rank": 1,
        "component": "Web01",
        "reason": "high CPU usage",
        "time": "2021-03-09T02:00:00+00:00",
        "valid": False,
    }
    assert record["candidates"][1]["valid"] is True
    assert record["ranks"] == {
        "component": 2,
        "reason": 2,
        "time": 2,
        "all": 2,
        "component_reason": 2,
    }


def test_scoring_params_name_the_candidates_the_tolerance_and_the_bootstrap():
    assert scoring_params() == {
        "root_cause.candidates": 3,
        "root_cause.time_tolerance_s": 60.0,
        "root_cause.bootstrap_seed": BOOTSTRAP_SEED,
        "root_cause.bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "root_cause.bootstrap_confidence": BOOTSTRAP_CONFIDENCE,
    }


def test_no_usable_answer_scores_as_no_candidate_and_says_so():
    incident = Incident(at(9, 10), COMPONENTS[0], REASONS[0])

    unusable, empty = score_incident(incident, None), score_incident(incident, ())

    assert (unusable.candidates, unusable.ranks) == (empty.candidates, empty.ranks)
    assert pool_results([unusable]).metrics == pool_results([empty]).metrics
    assert result_record(unusable)["answered"] is False
    assert "answered" not in result_record(empty)
