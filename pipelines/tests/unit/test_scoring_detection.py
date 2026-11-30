"""The detection metric definition (`rca-evaluation` rules 6 to 8 and 12), on synthetic
incidents and detections of production shape: aware instants, components and reasons from
the closed lists of the dataset.

Production t0 is always on the minute (`docs/bank-dataset.md`); an incident whose t0 is off
the minute here (seconds, `- MS`) is a boundary test."""

from datetime import timedelta

import pytest
from replayer_bronze import at

from ml.evaluation import bootstrap_ci
from replayer.window import ReplayWindow
from scoring.detection import (
    BOOTSTRAP_CONFIDENCE,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    Detection,
    DetectionOutsideReplayError,
    Incident,
    Verdict,
    match_detections,
    matching_record,
    normal_period,
    score_detections,
    scoring_params,
)

MS = timedelta(milliseconds=1)
# The worked example of 2021-03-12, UTC+8: two incidents 12 minutes apart.
A = Incident(at(12, 10, 12), "Tomcat01", "high CPU usage")  # window 10:11 to 10:27
B = Incident(at(12, 10, 24), "Mysql02", "network latency")  # window 10:23 to 10:39
WINDOW = ReplayWindow(at(12, 10), at(12, 13))  # three hours


def detection(sequence: int, *moment: float, component: str | None = "Tomcat01") -> Detection:
    """A detection of 2021-03-12 at a UTC+8 wall time (hour, minute[, second])."""
    return Detection(sequence, at(12, *moment), "skeleton", component)  # type: ignore[arg-type]


def verdicts_of(score) -> list[tuple[int, Verdict, Incident | None]]:
    return [(v.detection.sequence, v.verdict, v.incident) for v in score.verdicts]


def test_worked_example_one_detection_per_incident_matches_each_one_minute_late():
    score = score_detections([A, B], [detection(0, 10, 13), detection(1, 10, 25)], WINDOW)

    assert verdicts_of(score) == [(0, Verdict.MATCH, A), (1, Verdict.MATCH, B)]
    assert [o.delay for o in score.outcomes] == [timedelta(minutes=1)] * 2
    assert score.metrics["detection.rate"] == 1.0
    assert score.metrics["detection.delay_median_s"] == 60.0
    assert score.metrics["detection.delay_p90_s"] == 60.0


def test_worked_example_three_detections_in_the_first_window_match_once_and_miss_the_second():
    detections = [detection(0, 10, 13), detection(1, 10, 17), detection(2, 10, 21)]

    score = score_detections([A, B], detections, WINDOW)

    assert verdicts_of(score) == [
        (0, Verdict.MATCH, A),
        (1, Verdict.DUPLICATE, None),
        (2, Verdict.DUPLICATE, None),
    ]
    assert [(o.incident, o.match) for o in score.outcomes] == [(A, detections[0]), (B, None)]
    metrics = score.metrics
    assert (metrics["detection.duplicates"], metrics["detection.false_positives"]) == (2, 0)
    assert (metrics["detection.incidents_detected"], metrics["detection.rate"]) == (1, 0.5)


def test_worked_example_one_detection_matches_the_first_and_misses_the_second():
    score = score_detections([A, B], [detection(0, 10, 13)], WINDOW)

    assert [o.match is not None for o in score.outcomes] == [True, False]
    assert score.metrics["detection.incidents_missed"] == 1


def test_worked_example_a_detection_far_from_every_window_is_a_false_positive():
    score = score_detections([A, B], [detection(0, 12, 40)], WINDOW)

    assert verdicts_of(score) == [(0, Verdict.FALSE_POSITIVE, None)]
    assert score.verdicts[0].within == ()
    # Three hours minus the union 10:11-10:39 of the two windows.
    assert score.metrics["detection.normal_period_hours"] == pytest.approx(152 / 60)
    assert score.metrics["detection.false_positives_per_hour"] == pytest.approx(60 / 152)


def test_score_detections_reports_every_metric_with_its_count():
    detections = [detection(0, 10, 13), detection(1, 10, 17), detection(2, 12, 40)]

    metrics = score_detections([A, B], detections, WINDOW).metrics

    assert metrics == {
        "detection.incidents": 2,
        "detection.incidents_detected": 1,
        "detection.incidents_missed": 1,
        "detection.incidents_window_cut": 0,
        "detection.edge_incidents": 0,
        "detection.edge_incidents_matched": 0,
        "detection.detections": 3,
        "detection.matches": 1,
        "detection.duplicates": 1,
        "detection.false_positives": 1,
        "detection.replayed_hours": 3.0,
        "detection.normal_period_hours": pytest.approx(152 / 60),
        "detection.rate": 0.5,
        "detection.rate_ci_low": 0.0,
        "detection.rate_ci_high": 1.0,
        "detection.delay_median_s": 60.0,
        "detection.delay_p90_s": 60.0,
        "detection.false_positives_per_hour": pytest.approx(60 / 152),
    }


def test_a_detection_in_the_overlap_goes_to_the_earliest_incident_not_yet_matched():
    # 10:24 lies in both windows: A is already matched, so it is B's.
    detections = [detection(0, 10, 13), detection(1, 10, 24), detection(2, 10, 26)]

    score = score_detections([A, B], detections, WINDOW)

    assert verdicts_of(score) == [
        (0, Verdict.MATCH, A),
        (1, Verdict.MATCH, B),
        (2, Verdict.DUPLICATE, None),
    ]
    assert score.verdicts[2].within == (A, B)


def test_a_first_detection_in_the_overlap_goes_to_the_earlier_incident():
    score = score_detections([B, A], [detection(0, 10, 24)], WINDOW)

    assert verdicts_of(score) == [(0, Verdict.MATCH, A)]
    assert score.verdicts[0].within == (A, B)


@pytest.mark.parametrize(
    ("offset", "verdict"),
    [
        (-timedelta(minutes=1) - MS, Verdict.FALSE_POSITIVE),
        (-timedelta(minutes=1), Verdict.MATCH),
        (timedelta(minutes=15), Verdict.MATCH),
        (timedelta(minutes=15) + MS, Verdict.FALSE_POSITIVE),
    ],
)
def test_detection_window_bounds_are_included_and_nothing_beyond(offset, verdict):
    lone = Incident(at(12, 11), "Redis01", "high memory usage")

    score = score_detections([lone], [Detection(0, lone.t0 + offset, "skeleton", None)], WINDOW)

    assert score.verdicts[0].verdict is verdict


def test_detection_before_t0_inside_the_window_has_a_negative_delay():
    score = score_detections([A], [detection(0, 10, 11, 30)], WINDOW)

    assert score.outcomes[0].delay == timedelta(seconds=-30)
    assert score.metrics["detection.delay_median_s"] == -30.0


def test_detections_taken_by_time_first_then_by_sequence():
    # Given out of order: the earliest time wins, then the lowest sequence on a tie.
    detections = [detection(5, 10, 20), detection(9, 10, 14), detection(3, 10, 14)]

    score = score_detections([A], detections, WINDOW)

    assert verdicts_of(score) == [
        (3, Verdict.MATCH, A),
        (9, Verdict.DUPLICATE, None),
        (5, Verdict.DUPLICATE, None),
    ]


def test_incidents_with_the_same_t0_are_two_incidents_taken_by_component():
    tomcat = Incident(A.t0, "Tomcat01", "high CPU usage")
    apache = Incident(A.t0, "apache01", "network packet loss")

    score = score_detections([tomcat, apache], [detection(0, 10, 13), detection(1, 10, 14)], WINDOW)

    assert verdicts_of(score) == [(0, Verdict.MATCH, tomcat), (1, Verdict.MATCH, apache)]


def test_the_same_incident_given_twice_is_two_incidents_and_one_match_detects_one():
    score = score_detections([A, A], [detection(0, 10, 13)], WINDOW)

    assert [o.match is not None for o in score.outcomes] == [True, False]
    assert score.metrics["detection.incidents_detected"] == 1


def test_the_component_of_a_detection_is_never_read():
    named = [detection(0, 10, 13, component="Mysql02"), detection(1, 10, 25, component=None)]
    other = [detection(0, 10, 13, component="Tomcat01"), detection(1, 10, 25, component="IG01")]

    assert verdicts_of(score_detections([A, B], named, WINDOW)) == verdicts_of(
        score_detections([A, B], other, WINDOW)
    )


def test_zero_detections_give_a_defined_zero_rate_and_no_delay():
    score = score_detections([A, B], [], WINDOW)

    assert score.verdicts == ()
    assert score.metrics["detection.rate"] == 0.0
    assert score.metrics["detection.false_positives_per_hour"] == 0.0
    assert "detection.delay_median_s" not in score.metrics
    assert score.undefined == {
        "detection.delay_median_s": "no scored incident is detected",
        "detection.delay_p90_s": "no scored incident is detected",
    }


def test_zero_incidents_leave_the_rate_undefined_and_count_every_detection_false():
    score = score_detections([], [detection(0, 10, 13), detection(1, 12, 40)], WINDOW)

    assert [v.verdict for v in score.verdicts] == [Verdict.FALSE_POSITIVE] * 2
    assert score.metrics["detection.incidents"] == 0
    assert score.metrics["detection.normal_period_hours"] == 3.0
    assert score.metrics["detection.false_positives_per_hour"] == pytest.approx(2 / 3)
    no_incident = "no incident has its t0 in the replayed window"
    assert score.undefined == {
        "detection.rate": no_incident,
        "detection.rate_ci_low": no_incident,
        "detection.rate_ci_high": no_incident,
        "detection.delay_median_s": "no scored incident is detected",
        "detection.delay_p90_s": "no scored incident is detected",
    }
    assert set(score.undefined).isdisjoint(score.metrics)


def test_an_empty_normal_period_leaves_the_false_positive_rate_undefined():
    # The window is exactly A's detection window, its last instant excluded.
    window = ReplayWindow(A.window_start, A.window_end)

    score = score_detections([A], [detection(0, 10, 13)], window)

    assert score.metrics["detection.normal_period_hours"] == 0.0
    assert score.metrics["detection.false_positives"] == 0
    assert "detection.false_positives_per_hour" not in score.metrics
    assert score.undefined == {
        "detection.false_positives_per_hour": (
            "empty normal period: detection windows cover the whole replayed window"
        )
    }


def test_window_cut_counts_scored_incidents_whose_window_leaves_the_replay():
    window = ReplayWindow(at(12, 10), at(12, 11))
    cut_at_start = Incident(at(12, 10, 0, 30), "IG01", "high CPU usage")
    inside = Incident(at(12, 10, 20), "IG02", "high CPU usage")  # 10:19 to 10:35
    cut_at_end = Incident(at(12, 10, 45), "MG01", "high CPU usage")  # ends 11:00 = end
    # A window ending one millisecond before the end is whole.
    whole = Incident(at(12, 10, 45) - MS, "MG02", "high CPU usage")

    score = score_detections([cut_at_start, inside, cut_at_end, whole], [], window)

    assert [o.window_cut for o in score.outcomes] == [True, False, False, True]
    assert score.metrics["detection.incidents_window_cut"] == 2


def test_an_edge_incident_explains_its_detections_but_is_not_counted():
    window = ReplayWindow(at(12, 10), at(12, 11))
    before = Incident(at(12, 9, 55), "Tomcat02", "high disk I/O read usage")  # to 10:10
    after = Incident(at(12, 11, 0, 30), "Tomcat03", "high JVM CPU load")  # from 10:59:30
    far = Incident(at(12, 12), "Tomcat04", "high disk space usage")

    detections = [detection(0, 10, 2), detection(1, 10, 59, 45)]

    score = score_detections([before, after, far], detections, window)

    assert verdicts_of(score) == [(0, Verdict.MATCH, before), (1, Verdict.MATCH, after)]
    assert [(o.incident, o.scored) for o in score.outcomes] == [(before, False), (after, False)]
    metrics = score.metrics
    assert (metrics["detection.edge_incidents"], metrics["detection.edge_incidents_matched"]) == (
        2,
        2,
    )
    assert (metrics["detection.incidents"], metrics["detection.false_positives"]) == (0, 0)
    # An edge incident's window is always cut: it is not counted among the scored cuts.
    assert metrics["detection.incidents_window_cut"] == 0
    # 10:00-10:10 and 10:59:30-11:00 are not normal period.
    assert metrics["detection.normal_period_hours"] == pytest.approx(49.5 / 60)


def test_an_incident_at_the_window_start_is_scored_and_one_at_its_end_is_an_edge_incident():
    window = ReplayWindow(at(12, 10), at(12, 11))
    first = Incident(window.start, "apache01", "high CPU usage")
    last = Incident(window.end, "apache02", "high CPU usage")

    score = score_detections([first, last], [], window)

    assert [(o.incident, o.scored) for o in score.outcomes] == [(first, True), (last, False)]


def test_a_window_starting_at_the_replay_start_is_whole():
    window = ReplayWindow(at(12, 10), at(12, 11))
    aligned = Incident(window.start + timedelta(minutes=1), "IG01", "high CPU usage")

    assert not score_detections([aligned], [], window).outcomes[0].window_cut


def test_an_incident_whose_window_starts_at_the_replay_end_is_left_out():
    window = ReplayWindow(at(12, 10), at(12, 11))
    beyond = Incident(at(12, 11, 1), "Tomcat01", "high CPU usage")  # window from 11:00, excluded

    assert score_detections([beyond], [], window).outcomes == ()


def test_an_incident_whose_window_ends_just_before_the_replay_is_left_out():
    window = ReplayWindow(at(12, 10), at(12, 11))
    gone = Incident(at(12, 9, 45) - MS, "Redis02", "high CPU usage")  # ends 9:59:59.999
    touching = Incident(at(12, 9, 45), "Redis01", "high CPU usage")  # ends at 10:00, included

    score = score_detections([gone, touching], [], window)

    assert [o.incident for o in score.outcomes] == [touching]


@pytest.mark.parametrize("moment", [at(12, 13), at(12, 10) - MS])
def test_a_detection_outside_the_replayed_window_raises_naming_it(moment):
    first_instant = Detection(0, at(12, 10), "skeleton", None)

    with pytest.raises(DetectionOutsideReplayError, match="1 detection.*sequence 7"):
        score_detections([A], [first_instant, Detection(7, moment, "skeleton", None)], WINDOW)


def test_delay_quantiles_interpolate_linearly_over_detected_incidents_only():
    c = Incident(at(12, 11), "Tomcat01", "high CPU usage")
    missed = Incident(at(12, 12), "Tomcat02", "high CPU usage")
    detections = [detection(0, 10, 12), detection(1, 10, 25), detection(2, 11, 10)]

    metrics = score_detections([A, B, c, missed], detections, WINDOW).metrics

    # Delays 0, 60 and 600 s: the median is 60, the 90th percentile 60 + 0.8 * 540.
    assert metrics["detection.delay_median_s"] == 60.0
    assert metrics["detection.delay_p90_s"] == pytest.approx(492.0)


def test_detection_rate_interval_resamples_incidents_with_the_scoring_seed():
    # 400 incidents 20 minutes apart, the first 252 detected: at this size about 1 seed in
    # 70 gives seed 42's interval (1 in 4 at 100 incidents), so the seed used shows.
    first = at(12, 0, 30)
    incidents = [
        Incident(first + timedelta(minutes=20 * i), "Tomcat01", "high CPU usage")
        for i in range(400)
    ]
    detections = [Detection(i, incidents[i].t0, "skeleton", None) for i in range(252)]

    metrics = score_detections(incidents, detections, ReplayWindow(at(12, 0), at(18, 0))).metrics

    def interval(seed: int) -> tuple[float, float]:
        return bootstrap_ci(
            lambda _y, s: s.mean(),
            [1] * 400,
            [1.0] * 252 + [0.0] * 148,
            n_resamples=BOOTSTRAP_RESAMPLES,
            seed=seed,
            confidence=BOOTSTRAP_CONFIDENCE,
        )

    assert metrics["detection.rate"] == 0.63
    assert (metrics["detection.rate_ci_low"], metrics["detection.rate_ci_high"]) == interval(
        BOOTSTRAP_SEED
    )
    # The seed matters at this size, so the equality above holds the seed used.
    assert interval(BOOTSTRAP_SEED) != interval(BOOTSTRAP_SEED + 1)
    # Resampled across detected and missed incidents, around the detected share.
    assert 0.5 < metrics["detection.rate_ci_low"] < 0.63 < metrics["detection.rate_ci_high"] < 0.8


def test_match_detections_takes_unsorted_incidents_in_t0_order():
    verdicts = match_detections([B, A], [detection(0, 10, 25)])

    assert verdicts[0].incident == A


def test_normal_period_subtracts_the_union_of_windows_cut_to_the_replay():
    window = ReplayWindow(at(12, 10), at(12, 11))
    early = Incident(at(12, 9, 50), "IG01", "high CPU usage")  # 9:49 to 10:05
    overlapping = Incident(at(12, 10, 0, 30), "IG02", "high CPU usage")  # 9:59:30 to 10:15:30
    contained = Incident(at(12, 10, 5), "MG01", "high CPU usage")  # 10:04 to 10:20
    apart = Incident(at(12, 10, 40), "MG02", "high CPU usage")  # 10:39 to 10:55

    left = normal_period([apart, contained, early, overlapping], window)

    # Covered: 10:00-10:20 and 10:39-10:55, so 36 minutes of an hour.
    assert left == timedelta(minutes=24)


def test_normal_period_of_no_incident_is_the_whole_window():
    assert normal_period([], WINDOW) == timedelta(hours=3)


def test_scoring_params_name_the_detection_window_in_seconds():
    params = scoring_params()

    assert params["scoring.window_before_t0_s"] == 60.0
    assert params["scoring.window_after_t0_s"] == 900.0
    assert params["scoring.bootstrap_seed"] == BOOTSTRAP_SEED
    assert params["scoring.bootstrap_resamples"] == BOOTSTRAP_RESAMPLES
    assert params["scoring.bootstrap_confidence"] == BOOTSTRAP_CONFIDENCE
    assert params["scoring.delay_quantile_method"] == "linear"


def test_matching_record_lists_each_detection_with_its_verdict_and_each_incident_outcome():
    detections = [detection(0, 10, 13), detection(1, 10, 26, component=None)]
    score = score_detections([A, B], detections, WINDOW)

    record = matching_record(score)

    a = {"t0": "2021-03-12T02:12:00+00:00", "component": "Tomcat01", "reason": "high CPU usage"}
    b = {"t0": "2021-03-12T02:24:00+00:00", "component": "Mysql02", "reason": "network latency"}
    assert record == {
        "window": {"start": "2021-03-12T02:00:00+00:00", "end": "2021-03-12T05:00:00+00:00"},
        "detections": [
            {
                "sequence": 0,
                "detected_at": "2021-03-12T02:13:00+00:00",
                "stage": "skeleton",
                "component": "Tomcat01",
                "verdict": "match",
                "incident": a,
                "within": [a],
            },
            {
                "sequence": 1,
                "detected_at": "2021-03-12T02:26:00+00:00",
                "stage": "skeleton",
                "component": None,
                "verdict": "match",
                "incident": b,
                "within": [a, b],
            },
        ],
        "incidents": [
            a
            | {
                "scored": True,
                "window_cut": False,
                "detected": True,
                "matched_sequence": 0,
                "delay_s": 60.0,
            },
            b
            | {
                "scored": True,
                "window_cut": False,
                "detected": True,
                "matched_sequence": 1,
                "delay_s": 120.0,
            },
        ],
    }


def test_matching_record_of_a_miss_has_no_match_and_no_delay():
    record = matching_record(score_detections([A], [], WINDOW))

    assert record["incidents"][0] | {"t0": None} == {
        "t0": None,
        "component": "Tomcat01",
        "reason": "high CPU usage",
        "scored": True,
        "window_cut": False,
        "detected": False,
        "matched_sequence": None,
        "delay_s": None,
    }
