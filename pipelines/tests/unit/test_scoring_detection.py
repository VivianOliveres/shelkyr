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
    CutWindowError,
    Detection,
    DetectionOutsideReplayError,
    Incident,
    Verdict,
    _normal_period,
    cut_incidents,
    match_detections,
    matching_record,
    require_whole_detection_windows,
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
        "detection.delay_median_s": "no incident is detected",
        "detection.delay_p90_s": "no incident is detected",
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
        "detection.delay_median_s": "no incident is detected",
        "detection.delay_p90_s": "no incident is detected",
    }
    assert set(score.undefined).isdisjoint(score.metrics)


def test_a_window_holding_one_detection_window_by_a_millisecond_has_a_normal_period():
    window = ReplayWindow(A.window_start, A.window_end + MS)

    score = score_detections([A], [detection(0, 10, 13)], window)

    assert score.metrics["detection.normal_period_hours"] == pytest.approx(0.001 / 3600)
    assert score.metrics["detection.false_positives_per_hour"] == 0.0


@pytest.mark.parametrize(
    ("window", "bound", "at_bound"),
    [
        # The start inside A's window, 10:11 to 10:27.
        (ReplayWindow(at(12, 10, 20), at(12, 11)), "start", "2021-03-12 02:20:00+00:00"),
        # A's window ends at the start, included: that instant is shared.
        (ReplayWindow(at(12, 10, 27), at(12, 11)), "start", "2021-03-12 02:27:00+00:00"),
        # The end inside A's window.
        (ReplayWindow(at(12, 9), at(12, 10, 20)), "end", "2021-03-12 02:20:00+00:00"),
        # The start on A's first instant holds it; the end inside it cuts it.
        (ReplayWindow(at(12, 10, 11), at(12, 10, 20)), "end", "2021-03-12 02:20:00+00:00"),
        # The end, excluded, at A's last instant: that instant is not replayed.
        (ReplayWindow(at(12, 9), at(12, 10, 27)), "end", "2021-03-12 02:27:00+00:00"),
    ],
)
def test_a_window_cutting_a_detection_window_is_refused_naming_the_incident_and_bound(
    window, bound, at_bound
):
    with pytest.raises(CutWindowError) as raised:
        score_detections([A], [], window)

    message = str(raised.value)
    assert f"its {bound} {at_bound} falls inside" in message
    assert "the incident at 2021-03-12 02:12:00+00:00 (Tomcat01)" in message


def test_cut_incidents_lists_every_cut_one_earliest_first():
    window = ReplayWindow(at(12, 10, 20), at(12, 10, 30))  # cuts A at its start, B at its end

    assert cut_incidents([B, A], window) == [A, B]


@pytest.mark.parametrize(
    "window",
    [
        ReplayWindow(A.window_start, A.window_end + MS),  # whole, at both bounds
        ReplayWindow(at(12, 10, 27) + MS, at(12, 10, 28)),  # just after A's window, before B's
        ReplayWindow(at(12, 9), A.window_start),  # ends where A's window starts: excluded
    ],
)
def test_a_window_holding_each_detection_window_whole_or_not_at_all_is_accepted(window):
    assert cut_incidents([A], window) == []
    require_whole_detection_windows([A], window)


def test_incidents_outside_the_window_are_ignored():
    window = ReplayWindow(at(12, 11), at(12, 12))
    inside = Incident(at(12, 11, 30), "Redis01", "high CPU usage")

    score = score_detections([A, B, inside], [], window)

    assert [o.incident for o in score.outcomes] == [inside]
    assert score.metrics["detection.incidents"] == 1
    assert score.metrics["detection.normal_period_hours"] == pytest.approx(44 / 60)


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


def test_normal_period_subtracts_the_union_of_overlapping_and_contained_windows():
    window = ReplayWindow(at(12, 10), at(12, 11))
    first = Incident(at(12, 10, 2), "IG01", "high CPU usage")  # 10:01 to 10:17
    overlapping = Incident(at(12, 10, 10), "IG02", "high CPU usage")  # 10:09 to 10:25
    contained = Incident(at(12, 10, 10, 30), "MG01", "high CPU usage")  # 10:09:30 to 10:25:30
    apart = Incident(at(12, 10, 40), "MG02", "high CPU usage")  # 10:39 to 10:55

    left = _normal_period([apart, contained, first, overlapping], window)

    # Covered: 10:01-10:25:30 and 10:39-10:55, so 40.5 minutes of an hour.
    assert left == timedelta(minutes=19, seconds=30)


def test_normal_period_of_no_incident_is_the_whole_window():
    assert _normal_period([], WINDOW) == timedelta(hours=3)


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
                "detected": True,
                "matched_sequence": 0,
                "delay_s": 60.0,
            },
            b
            | {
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
        "detected": False,
        "matched_sequence": None,
        "delay_s": None,
    }
