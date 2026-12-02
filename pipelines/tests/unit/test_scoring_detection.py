"""The detection metric definition (`rca-evaluation` rules 6 to 8 and 12), on synthetic
incidents and detections of production shape: aware instants, components and reasons from
the closed lists of the dataset.

Production t0 is always on the minute (`docs/bank-dataset.md`); an incident whose t0 is off
the minute here (seconds, `- MS`) is a boundary test."""

import math
from datetime import timedelta

import numpy as np
import pytest
from replayer_bronze import at

from ml.evaluation import bootstrap_ci
from replayer.window import ReplayWindow
from scoring.detection import (
    BOOTSTRAP_CONFIDENCE,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    NAB_A_FN,
    NAB_A_FP,
    NAB_A_TP,
    CutWindowError,
    Detection,
    DetectionOutsideReplayError,
    Incident,
    NabParts,
    OverlappingWindowsError,
    Verdict,
    _normal_period,
    cut_incidents,
    exclusions_version,
    match_detections,
    matching_record,
    outcome_breakdown,
    pool_scores,
    require_disjoint_windows,
    require_whole_detection_windows,
    score_detections,
    scoring_params,
)

NO_EXCLUSIONS = ()  # no unlabelled failure is excluded in these tests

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
    score = score_detections(
        [A, B], [detection(0, 10, 13), detection(1, 10, 25)], WINDOW, NO_EXCLUSIONS
    )

    assert verdicts_of(score) == [(0, Verdict.MATCH, A), (1, Verdict.MATCH, B)]
    assert [o.delay for o in score.outcomes] == [timedelta(minutes=1)] * 2
    assert score.metrics["detection.rate"] == 1.0
    assert score.metrics["detection.delay_median_s"] == 60.0
    assert score.metrics["detection.delay_p90_s"] == 60.0


def test_worked_example_three_detections_in_the_first_window_match_once_and_miss_the_second():
    detections = [detection(0, 10, 13), detection(1, 10, 17), detection(2, 10, 21)]

    score = score_detections([A, B], detections, WINDOW, NO_EXCLUSIONS)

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
    score = score_detections([A, B], [detection(0, 10, 13)], WINDOW, NO_EXCLUSIONS)

    assert [o.match is not None for o in score.outcomes] == [True, False]
    assert score.metrics["detection.incidents_missed"] == 1


def test_worked_example_a_detection_far_from_every_window_is_a_false_positive():
    score = score_detections([A, B], [detection(0, 12, 40)], WINDOW, NO_EXCLUSIONS)

    assert verdicts_of(score) == [(0, Verdict.FALSE_POSITIVE, None)]
    assert score.verdicts[0].within == ()
    # Three hours minus the union 10:11-10:39 of the two windows.
    assert score.metrics["detection.normal_period_hours"] == pytest.approx(152 / 60)
    assert score.metrics["detection.false_positives_per_hour"] == pytest.approx(60 / 152)


def test_score_detections_reports_every_metric_with_its_count():
    detections = [detection(0, 10, 13), detection(1, 10, 17), detection(2, 12, 40)]

    metrics = score_detections([A, B], detections, WINDOW, NO_EXCLUSIONS).metrics

    assert metrics == {
        "detection.incidents": 2,
        "detection.incidents_detected": 1,
        "detection.incidents_missed": 1,
        "detection.detections": 3,
        "detection.matches": 1,
        "detection.duplicates": 1,
        "detection.false_positives": 1,
        "detection.excluded": 0,
        "detection.replayed_hours": 3.0,
        "detection.normal_period_hours": pytest.approx(152 / 60),
        "detection.excluded_hours": 0.0,
        "detection.exclusions_strict": 0,
        "detection.exclusions_strict_detected": 0,
        "detection.exclusions_loose": 0,
        "detection.exclusions_loose_detected": 0,
        "detection.rate": 0.5,
        "detection.rate_ci_low": 0.0,
        "detection.rate_ci_high": 1.0,
        "detection.delay_median_s": 60.0,
        "detection.delay_p90_s": 60.0,
        "detection.false_positives_per_hour": pytest.approx(60 / 152),
        # NAB, by hand: A matched at 10:13, y = -14/16, credit tanh(2.1875) / tanh(2.5); the
        # duplicate earns 0; the false positive at 12:40 is 121 minutes after B's window
        # (y > 3), cost 1; B missed. S = credit - 1 x 1 - 1 over N = 2.
        "detection.nab_credit": pytest.approx(0.9883666799890221),
        "detection.nab_false_positive_cost_unweighted": 1.0,
        "detection.nab_missed_cost": 1.0,
        "detection.nab_raw": pytest.approx(-1.011633320010978),
        "detection.nab_score": pytest.approx(24.70916699972555),
        # Two incidents resampled, the false positive cost fixed: from both missed,
        # 100 * (-2 - 1 + 2) / 4, to both found as A was, 100 * (2 credit - 1 + 2) / 4.
        "detection.nab_score_incident_ci_low": pytest.approx(-25.0),
        "detection.nab_score_incident_ci_high": pytest.approx(74.41833399945111),
    }


def test_a_detection_in_the_overlap_goes_to_the_earliest_incident_not_yet_matched():
    # 10:24 lies in both windows: A is already matched, so it is B's.
    detections = [detection(0, 10, 13), detection(1, 10, 24), detection(2, 10, 26)]

    score = score_detections([A, B], detections, WINDOW, NO_EXCLUSIONS)

    assert verdicts_of(score) == [
        (0, Verdict.MATCH, A),
        (1, Verdict.MATCH, B),
        (2, Verdict.DUPLICATE, None),
    ]
    assert score.verdicts[2].within == (A, B)


def test_a_first_detection_in_the_overlap_goes_to_the_earlier_incident():
    score = score_detections([B, A], [detection(0, 10, 24)], WINDOW, NO_EXCLUSIONS)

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

    score = score_detections(
        [lone], [Detection(0, lone.t0 + offset, "skeleton", None)], WINDOW, NO_EXCLUSIONS
    )

    assert score.verdicts[0].verdict is verdict


def test_detection_before_t0_inside_the_window_has_a_negative_delay():
    score = score_detections([A], [detection(0, 10, 11, 30)], WINDOW, NO_EXCLUSIONS)

    assert score.outcomes[0].delay == timedelta(seconds=-30)
    assert score.metrics["detection.delay_median_s"] == -30.0


def test_detections_taken_by_time_first_then_by_sequence():
    # Given out of order: the earliest time wins, then the lowest sequence on a tie.
    detections = [detection(5, 10, 20), detection(9, 10, 14), detection(3, 10, 14)]

    score = score_detections([A], detections, WINDOW, NO_EXCLUSIONS)

    assert verdicts_of(score) == [
        (3, Verdict.MATCH, A),
        (9, Verdict.DUPLICATE, None),
        (5, Verdict.DUPLICATE, None),
    ]


def test_incidents_with_the_same_t0_are_two_incidents_taken_by_component():
    tomcat = Incident(A.t0, "Tomcat01", "high CPU usage")
    apache = Incident(A.t0, "apache01", "network packet loss")

    score = score_detections(
        [tomcat, apache], [detection(0, 10, 13), detection(1, 10, 14)], WINDOW, NO_EXCLUSIONS
    )

    assert verdicts_of(score) == [(0, Verdict.MATCH, tomcat), (1, Verdict.MATCH, apache)]


def test_the_same_incident_given_twice_is_two_incidents_and_one_match_detects_one():
    score = score_detections([A, A], [detection(0, 10, 13)], WINDOW, NO_EXCLUSIONS)

    assert [o.match is not None for o in score.outcomes] == [True, False]
    assert score.metrics["detection.incidents_detected"] == 1


def test_the_component_of_a_detection_is_never_read():
    named = [detection(0, 10, 13, component="Mysql02"), detection(1, 10, 25, component=None)]
    other = [detection(0, 10, 13, component="Tomcat01"), detection(1, 10, 25, component="IG01")]

    assert verdicts_of(score_detections([A, B], named, WINDOW, NO_EXCLUSIONS)) == verdicts_of(
        score_detections([A, B], other, WINDOW, NO_EXCLUSIONS)
    )


def test_zero_detections_give_a_defined_zero_rate_and_no_delay():
    score = score_detections([A, B], [], WINDOW, NO_EXCLUSIONS)

    assert score.verdicts == ()
    assert score.metrics["detection.rate"] == 0.0
    assert score.metrics["detection.false_positives_per_hour"] == 0.0
    assert "detection.delay_median_s" not in score.metrics
    assert score.undefined == {
        "detection.delay_median_s": "no incident is detected",
        "detection.delay_p90_s": "no incident is detected",
    }


def test_zero_incidents_leave_the_rate_undefined_and_count_every_detection_false():
    score = score_detections(
        [], [detection(0, 10, 13), detection(1, 12, 40)], WINDOW, NO_EXCLUSIONS
    )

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
        "detection.nab_score": no_incident,
        "detection.nab_score_incident_ci_low": no_incident,
        "detection.nab_score_incident_ci_high": no_incident,
    }
    assert set(score.undefined).isdisjoint(score.metrics)
    # The parts stay defined: two false positives with no window before them.
    assert score.metrics["detection.nab_false_positive_cost_unweighted"] == 2.0


def test_a_window_holding_one_detection_window_by_a_millisecond_has_a_normal_period():
    window = ReplayWindow(A.window_start, A.window_end + MS)

    score = score_detections([A], [detection(0, 10, 13)], window, NO_EXCLUSIONS)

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
        score_detections([A], [], window, NO_EXCLUSIONS)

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

    score = score_detections([A, B, inside], [], window, NO_EXCLUSIONS)

    assert [o.incident for o in score.outcomes] == [inside]
    assert score.metrics["detection.incidents"] == 1
    assert score.metrics["detection.normal_period_hours"] == pytest.approx(44 / 60)


@pytest.mark.parametrize("moment", [at(12, 13), at(12, 10) - MS])
def test_a_detection_outside_the_replayed_window_raises_naming_it(moment):
    first_instant = Detection(0, at(12, 10), "skeleton", None)

    with pytest.raises(DetectionOutsideReplayError, match="1 detection.*sequence 7"):
        score_detections(
            [A], [first_instant, Detection(7, moment, "skeleton", None)], WINDOW, NO_EXCLUSIONS
        )


def test_delay_quantiles_interpolate_linearly_over_detected_incidents_only():
    c = Incident(at(12, 11), "Tomcat01", "high CPU usage")
    missed = Incident(at(12, 12), "Tomcat02", "high CPU usage")
    detections = [detection(0, 10, 12), detection(1, 10, 25), detection(2, 11, 10)]

    metrics = score_detections([A, B, c, missed], detections, WINDOW, NO_EXCLUSIONS).metrics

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

    metrics = score_detections(
        incidents, detections, ReplayWindow(at(12, 0), at(18, 0)), NO_EXCLUSIONS
    ).metrics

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
    verdicts = match_detections([B, A], [detection(0, 10, 25)], NO_EXCLUSIONS)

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
    params = scoring_params("a-version")

    assert params["scoring.window_before_t0_s"] == 60.0
    assert params["scoring.window_after_t0_s"] == 900.0
    assert params["scoring.bootstrap_seed"] == BOOTSTRAP_SEED
    assert params["scoring.bootstrap_resamples"] == BOOTSTRAP_RESAMPLES
    assert params["scoring.bootstrap_confidence"] == BOOTSTRAP_CONFIDENCE
    assert params["scoring.delay_quantile_method"] == "linear"
    assert (params["scoring.nab_a_tp"], params["scoring.nab_a_fn"]) == (NAB_A_TP, NAB_A_FN)
    assert params.get("scoring.nab_a_fp") == NAB_A_FP
    assert params["scoring.exclusions_sha256"] == "a-version"


def test_matching_record_lists_each_detection_with_its_verdict_and_each_incident_outcome():
    detections = [detection(0, 10, 13), detection(1, 10, 26, component=None)]
    score = score_detections([A, B], detections, WINDOW, NO_EXCLUSIONS)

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
                "exclusion": None,
            },
            {
                "sequence": 1,
                "detected_at": "2021-03-12T02:26:00+00:00",
                "stage": "skeleton",
                "component": None,
                "verdict": "match",
                "incident": b,
                "within": [a, b],
                "exclusion": None,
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
        "exclusions_sha256": exclusions_version(()),
        "exclusions": [],
    }


def test_matching_record_of_a_miss_has_no_match_and_no_delay():
    record = matching_record(score_detections([A], [], WINDOW, NO_EXCLUSIONS))

    assert record["incidents"][0] | {"t0": None} == {
        "t0": None,
        "component": "Tomcat01",
        "reason": "high CPU usage",
        "detected": False,
        "matched_sequence": None,
        "delay_s": None,
    }


# Pooling (`.claude/decisions/evaluation.md`, 2026-12-01). Two runs of unequal size on
# 2021-03-12: a quiet one, one incident found; a busy one, three incidents, one found.
QUIET = ReplayWindow(at(12, 0), at(12, 2))  # 2 hours
BUSY = ReplayWindow(at(12, 10), at(12, 14))  # 4 hours
C = Incident(at(12, 1), "IG01", "high CPU usage")
D = Incident(at(12, 12), "Redis01", "high memory usage")


def unbalanced() -> tuple:
    """The quiet run (C found 2 min late, one false positive) and the busy run (A found
    1 min late, B and D missed, two false positives)."""
    quiet = score_detections([C], [detection(0, 1, 2), detection(1, 0, 10)], QUIET, NO_EXCLUSIONS)
    busy = score_detections(
        [A, B, D],
        [detection(0, 10, 13), detection(1, 11, 30), detection(2, 13, 30)],
        BUSY,
        NO_EXCLUSIONS,
    )
    return quiet, busy


def test_pool_nab_score_sums_the_runs_parts_each_false_positive_placed_in_its_own_run():
    # The second run opens with a false positive 24 minutes after A's window, which is in
    # the first run: in its own run no window came before it, so it costs the whole weight
    # (1), not s(24/16) as a flat pool of the incidents would make it.
    first = score_detections(
        [A], [detection(0, 10, 11)], ReplayWindow(at(12, 10), at(12, 10, 50)), NO_EXCLUSIONS
    )
    second = score_detections(
        [], [detection(0, 10, 51)], ReplayWindow(at(12, 10, 50), at(12, 11)), NO_EXCLUSIONS
    )

    pooled = pool_scores([first, second])

    assert pooled.nab == NabParts(1, 1.0, 1.0, 0)
    assert pooled.metrics["detection.nab_score"] == pytest.approx(100 * (2 - NAB_A_FP) / 2)


def test_pool_of_one_run_has_the_run_metrics():
    quiet, _ = unbalanced()

    pooled = pool_scores([quiet])

    assert (pooled.metrics, pooled.undefined) == (quiet.metrics, quiet.undefined)


def test_pool_rate_is_over_every_incident_not_the_mean_of_the_run_rates():
    quiet, busy = unbalanced()

    pooled = pool_scores([quiet, busy])

    rates = [quiet.metrics["detection.rate"], busy.metrics["detection.rate"]]
    assert rates == [1.0, pytest.approx(1 / 3)]
    assert pooled.metrics["detection.incidents"] == 4
    assert pooled.metrics["detection.incidents_detected"] == 2
    assert pooled.metrics["detection.rate"] == 0.5  # 2 of 4 incidents
    assert pooled.metrics["detection.rate"] != pytest.approx(np.mean(rates))  # 2/3


def test_pool_false_positives_per_hour_are_over_the_summed_normal_period():
    quiet, busy = unbalanced()

    pooled = pool_scores([quiet, busy]).metrics

    quiet_normal = 2 - 16 / 60  # one detection window of 16 minutes
    busy_normal = 4 - (28 + 16) / 60  # A and B overlap: 10:11 to 10:39, then D
    assert pooled["detection.normal_period_hours"] == pytest.approx(quiet_normal + busy_normal)
    assert pooled["detection.replayed_hours"] == 6.0
    assert pooled["detection.false_positives"] == 3
    assert pooled["detection.false_positives_per_hour"] == pytest.approx(
        3 / (quiet_normal + busy_normal)
    )
    mean_of_rates = np.mean(
        [
            quiet.metrics["detection.false_positives_per_hour"],
            busy.metrics["detection.false_positives_per_hour"],
        ]
    )
    assert pooled["detection.false_positives_per_hour"] != pytest.approx(mean_of_rates)


def test_pool_delay_quantiles_are_over_every_detected_incident():
    quiet = score_detections([C], [detection(0, 1, 10)], QUIET, NO_EXCLUSIONS)  # 10 minutes late
    busy = score_detections(
        [A, D], [detection(0, 10, 13), detection(1, 12, 1)], BUSY, NO_EXCLUSIONS
    )  # 1 minute late each

    pooled = pool_scores([quiet, busy]).metrics

    delays = [600.0, 60.0, 60.0]
    assert pooled["detection.delay_median_s"] == 60.0
    assert pooled["detection.delay_p90_s"] == pytest.approx(float(np.quantile(delays, 0.9)))
    per_run_p90 = [quiet.metrics["detection.delay_p90_s"], busy.metrics["detection.delay_p90_s"]]
    assert pooled["detection.delay_p90_s"] != pytest.approx(np.quantile(per_run_p90, 0.9))


def twenty_incidents(day: int, found: int):
    """A 12-hour run of 2021-03-<day> with 20 incidents 30 minutes apart, the first `found`
    of them detected one minute late."""
    incidents = [
        Incident(at(day, 0, 10) + i * timedelta(minutes=30), "IG01", "x") for i in range(20)
    ]
    detections = [
        Detection(i, incident.t0 + timedelta(minutes=1), "skeleton", None)
        for i, incident in enumerate(incidents[:found])
    ]
    return score_detections(
        incidents, detections, ReplayWindow(at(day, 0), at(day, 12)), NO_EXCLUSIONS
    )


def test_nab_interval_resamples_each_incident_points_holding_the_false_positive_cost():
    # Twenty incidents 20 minutes apart; the i-th of the first 17 found i minutes after its
    # window's start, y = (i - 16) / 16, credit tanh(5 (16 - i) / 32) / tanh(2.5); the last
    # three missed (-1 each); one false positive before every window (cost 1). Each
    # resample: 100 * (sum of its points - NAB_A_FP * 1 + 20) / 40.
    incidents = [
        Incident(at(12, 10) + i * timedelta(minutes=20), "Tomcat01", "high CPU usage")
        for i in range(20)
    ]
    found = [
        Detection(i, incidents[i].window_start + timedelta(minutes=i), "skeleton", None)
        for i in range(17)
    ]
    points = [math.tanh(5 * (16 - i) / 32) / math.tanh(2.5) for i in range(17)] + [-1.0] * 3
    window = ReplayWindow(at(12, 9), at(12, 17))

    metrics = score_detections(
        incidents, [detection(17, 9, 30), *found], window, NO_EXCLUSIONS
    ).metrics

    low, high = bootstrap_ci(
        lambda _labels, sample: 100 * (float(np.sum(sample)) - NAB_A_FP + 20) / 40,
        np.ones(20),
        np.array(points),
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
        confidence=BOOTSTRAP_CONFIDENCE,
    )
    assert metrics["detection.nab_score_incident_ci_low"] == pytest.approx(low)
    assert metrics["detection.nab_score_incident_ci_high"] == pytest.approx(high)


def test_pool_interval_is_resampled_over_the_pooled_incidents():
    mostly, rarely = twenty_incidents(12, 15), twenty_incidents(13, 5)

    pooled = pool_scores([mostly, rarely]).metrics

    low, high = bootstrap_ci(
        lambda _labels, scores: float(np.mean(scores)),
        np.ones(40),
        np.array([1.0] * 15 + [0.0] * 5 + [1.0] * 5 + [0.0] * 15),  # earliest window first
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
        confidence=BOOTSTRAP_CONFIDENCE,
    )
    assert pooled["detection.rate"] == 0.5
    assert (pooled["detection.rate_ci_low"], pooled["detection.rate_ci_high"]) == (low, high)
    for bound in ("detection.rate_ci_low", "detection.rate_ci_high"):
        runs = [mostly.metrics[bound], rarely.metrics[bound]]
        assert pooled[bound] not in runs
        assert pooled[bound] != pytest.approx(np.mean(runs), abs=0.01)


def test_pool_counts_every_verdict_of_every_run():
    quiet, busy = unbalanced()

    pooled = pool_scores([busy, quiet])

    assert pooled.metrics["detection.detections"] == 5
    assert pooled.metrics["detection.matches"] == 2
    assert pooled.metrics["detection.duplicates"] == 0
    assert [o.incident for o in pooled.outcomes] == [C, A, B, D]
    assert pooled.scores == (quiet, busy)
    assert pooled.verdicts == quiet.verdicts + busy.verdicts


def test_pool_does_not_depend_on_the_order_of_the_runs():
    quiet, busy = unbalanced()

    assert pool_scores([busy, quiet]) == pool_scores([quiet, busy])


def test_pool_of_runs_without_incident_leaves_the_rate_undefined():
    empty = score_detections([], [detection(0, 0, 10)], QUIET, NO_EXCLUSIONS)

    pooled = pool_scores([empty])

    assert "detection.rate" not in pooled.metrics
    assert pooled.undefined.get("detection.rate") == "no incident has its t0 in the replayed window"


def test_pool_of_no_run_raises():
    with pytest.raises(ValueError, match="^No replay run to pool"):
        pool_scores([])


def test_pool_of_overlapping_runs_raises_naming_both_windows():
    quiet, _ = unbalanced()
    overlapping = score_detections([], [], ReplayWindow(at(12, 1, 30), at(12, 3)), NO_EXCLUSIONS)

    with pytest.raises(OverlappingWindowsError, match=r"a run on \[2021-03-11T16:00:00\+00:00"):
        pool_scores([overlapping, quiet])


def test_windows_that_only_touch_are_disjoint():
    require_disjoint_windows([("later", ReplayWindow(at(12, 2), at(12, 3))), ("earlier", QUIET)])


def test_windows_sharing_a_millisecond_overlap_naming_them_earliest_first():
    later = ReplayWindow(QUIET.end - MS, at(12, 3))

    with pytest.raises(OverlappingWindowsError, match="^earlier .* and later .* overlap"):
        require_disjoint_windows([("later", later), ("earlier", QUIET)])


def test_outcome_breakdown_counts_detected_and_missed_per_reason_and_component():
    quiet, busy = unbalanced()

    breakdown = outcome_breakdown(pool_scores([quiet, busy]).outcomes)

    assert breakdown == {
        "reason": {
            "high CPU usage": {"incidents": 2, "detected": 2, "missed": 0},
            "high memory usage": {"incidents": 1, "detected": 0, "missed": 1},
            "network latency": {"incidents": 1, "detected": 0, "missed": 1},
        },
        "component": {
            "IG01": {"incidents": 1, "detected": 1, "missed": 0},
            "Mysql02": {"incidents": 1, "detected": 0, "missed": 1},
            "Redis01": {"incidents": 1, "detected": 0, "missed": 1},
            "Tomcat01": {"incidents": 1, "detected": 1, "missed": 0},
        },
    }
