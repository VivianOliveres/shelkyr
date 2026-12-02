"""NAB's score (`.claude/decisions/evaluation.md`, 2026-12-02) on the verdicts of the scoring,
with expected values computed by hand from `s(y) = 2 / (1 + exp(5 y)) - 1 = -tanh(5 y / 2)`.

A detection window is 16 minutes long, so a minute is 1/16 of a window."""

import pytest
from replayer_bronze import at

from replayer.window import ReplayWindow
from scoring.detection import (
    NAB_A_FN,
    NAB_A_FP,
    NAB_A_TP,
    Detection,
    Incident,
    NabParts,
    nab_metrics,
    nab_neutral_fp_weight,
    nab_parts,
    nab_sigmoid,
    pool_nab_parts,
    score_detections,
)

NO_EXCLUSIONS = ()  # no unlabelled failure is excluded in these tests

A = Incident(at(12, 10, 12), "Tomcat01", "high CPU usage")  # window 10:11 to 10:27
B = Incident(at(12, 10, 24), "Mysql02", "network latency")  # window 10:23 to 10:39
C = Incident(at(12, 11), "Redis01", "high memory usage")  # window 10:59 to 11:15
WINDOW = ReplayWindow(at(12, 10), at(12, 13))
# Hand values: tanh(2.5), tanh(1.25), tanh(5/32), tanh(65/32), tanh(7.5).
S_START = 0.9866142981514303
MID_CREDIT = 0.8482836399575129 / S_START  # y = -1/2
ONE_MINUTE_AFTER = 0.1549907303716235  # y = 1/16
THIRTEEN_MINUTES_AFTER = 0.966170173466547  # y = 13/16
AT_THREE_WINDOWS_AFTER = 0.9999993881955461  # y = 3, the last position on the curve


def parts(incidents: list[Incident], *moments: tuple, window: ReplayWindow = WINDOW) -> NabParts:
    """NAB's parts of one run: detections at UTC+8 wall times (hour, minute) of 2021-03-12,
    scored by `score_detections`, the incidents those of its window."""
    detections = [
        Detection(sequence, at(12, *moment), "skeleton", "Tomcat01")
        for sequence, moment in enumerate(moments)
    ]
    score = score_detections(incidents, detections, window, NO_EXCLUSIONS)
    return nab_parts([outcome.incident for outcome in score.outcomes], score.verdicts)


def test_nab_sigmoid_at_the_window_start_end_and_far_after_takes_nab_values():
    assert nab_sigmoid(-1.0) == pytest.approx(S_START, rel=1e-12)
    assert nab_sigmoid(0.0) == 0.0
    assert nab_sigmoid(3.0) == pytest.approx(-AT_THREE_WINDOWS_AFTER, rel=1e-12)
    assert nab_sigmoid(3.0001) == -1.0


def test_nab_match_at_the_window_start_earns_exactly_a_tp():
    assert parts([A], (10, 11)) == NabParts(1, NAB_A_TP, 0.0, 0)


def test_nab_match_at_the_window_end_earns_zero():
    assert parts([A], (10, 27)) == NabParts(1, 0.0, 0.0, 0)


def test_nab_match_mid_window_earns_the_scaled_sigmoid():
    result = parts([A], (10, 19))  # 8 minutes before the end: y = -1/2

    assert result.credit == pytest.approx(MID_CREDIT, rel=1e-12)
    assert result.missed == 0


def test_nab_false_positive_with_no_window_before_it_costs_the_whole_weight():
    result = parts([A], (10, 5))  # before A's window, and no window ended before it

    assert (result.false_positive_cost, result.missed) == (1.0, 1)


def test_nab_false_positive_just_after_a_window_costs_little():
    result = parts([A], (10, 11), (10, 28))  # one minute after A's window: y = 1/16

    assert result.false_positive_cost == pytest.approx(ONE_MINUTE_AFTER, rel=1e-12)
    assert result.credit == NAB_A_TP


def test_nab_false_positive_far_after_a_window_costs_the_whole_weight():
    at_three = parts([A], (11, 15))  # 48 minutes after A's window: y = 3
    beyond = parts([A], (11, 16))  # 49 minutes after: y > 3

    assert at_three.false_positive_cost == pytest.approx(AT_THREE_WINDOWS_AFTER, rel=1e-12)
    assert beyond.false_positive_cost == 1.0


def test_nab_false_positive_after_overlapping_windows_is_placed_after_the_latest():
    result = parts([A, B], (10, 40))  # 13 minutes after A's end, one after B's

    assert result.false_positive_cost == pytest.approx(ONE_MINUTE_AFTER, rel=1e-12)


def test_nab_false_positive_ignores_a_window_that_ends_after_it():
    result = parts([A, C], (10, 40))  # C's window ends at 11:15, after it; A's ended 10:27

    assert result.false_positive_cost == pytest.approx(THIRTEEN_MINUTES_AFTER, rel=1e-12)


def test_nab_missed_incident_costs_a_fn_whatever_the_weight():
    result = parts([A])

    assert result == NabParts(1, 0.0, 0.0, 1)
    assert result.raw(0.0) == result.raw(5.0) == -NAB_A_FN


def test_nab_duplicate_earns_and_costs_nothing():
    assert parts([A], (10, 11), (10, 12)) == parts([A], (10, 11))


def test_nab_score_of_a_detector_that_never_fires_is_zero():
    metrics, undefined = nab_metrics(parts([A, B]))

    assert (metrics["detection.nab_score"], undefined) == (0.0, {})


def test_nab_score_of_a_detection_at_every_window_start_and_no_false_positive_is_100():
    metrics, _ = nab_metrics(parts([A, B], (10, 11), (10, 23)))

    assert metrics["detection.nab_score"] == 100.0


def test_nab_metrics_hold_the_raw_parts_and_the_score_at_the_stored_weight():
    # A found at its window's start (1), B missed (-1), a false positive with no window
    # before it (-w): S = -w, S_null = -2, S_perfect = 2.
    metrics, _ = nab_metrics(parts([A, B], (10, 5), (10, 11)))

    assert metrics == {
        "detection.nab_raw": pytest.approx(-NAB_A_FP),
        "detection.nab_credit": 1.0,
        "detection.nab_false_positive_cost_unweighted": 1.0,
        "detection.nab_missed_cost": 1.0,
        "detection.nab_score": pytest.approx(100 * (2 - NAB_A_FP) / 4),
    }


def test_nab_one_false_positive_cancels_one_incident_found_at_its_window_start():
    # The owner's weight (evaluation.md, 2026-12-02): A and C found at their window's start
    # (2), two false positives with no window before them (2 at the whole weight). At w = 1,
    # S = 2 - 2 = 0, halfway between never firing (-2) and perfect (2): 100 * (0 + 2) / 4.
    # Fails if NAB_A_FP moves from 1.
    metrics, _ = nab_metrics(parts([A, C], (10, 2), (10, 5), (10, 11), (10, 59)))

    assert metrics["detection.nab_raw"] == 0.0
    assert metrics["detection.nab_score"] == 50.0


def test_nab_score_without_incident_is_undefined_and_its_parts_defined():
    metrics, undefined = nab_metrics(parts([], (10, 5)))

    assert undefined == {
        "detection.nab_score": "no incident has its t0 in the replayed window",
    }
    assert metrics == {
        "detection.nab_raw": -NAB_A_FP,
        "detection.nab_credit": 0.0,
        "detection.nab_false_positive_cost_unweighted": 1.0,
        "detection.nab_missed_cost": 0.0,
    }


def test_nab_pooled_score_normalises_the_summed_parts_never_a_mean_of_runs():
    # Run 1: A found at its window's start, B missed: 100 * (1 - 1 + 2) / 4 = 50. Run 2:
    # three incidents, all missed: 0. Mean of the runs: 25. Pooled: S = 1 - 4 = -3 over
    # N = 5, so 100 * (-3 + 5) / (5 + 5) = 20.
    first = parts([A, B], (10, 11), window=ReplayWindow(at(12, 10), at(12, 10, 50)))
    second_incidents = [Incident(at(12, hour), "Mysql01", "network loss") for hour in (11, 12, 13)]
    second = parts(second_incidents, window=ReplayWindow(at(12, 10, 50), at(12, 14)))

    pooled = pool_nab_parts([first, second])

    assert pooled == NabParts(5, 1.0, 0.0, 4)
    assert nab_metrics(first)[0]["detection.nab_score"] == 50.0
    assert nab_metrics(second)[0]["detection.nab_score"] == 0.0
    assert nab_metrics(pooled)[0]["detection.nab_score"] == 20.0


def test_nab_raw_score_is_linear_in_the_false_positive_weight():
    # A found at its window's start (1), two false positives with no window before them
    # (2 unweighted), B missed (1): S(w) = 1 - 2 w - 1 = -2 w.
    result = parts([A, B], (10, 2), (10, 5), (10, 11))

    assert [result.raw(w) for w in (0.0, 0.5, 2.0)] == [0.0, -1.0, -4.0]


def test_nab_neutral_fp_weight_makes_the_score_zero():
    # Three incidents, one missed: (credit + A_FN * detected) / cost = (1 + 2) / 6; at it,
    # S = 1 - 0.5 * 6 - 1 = -3 = S_null.
    result = NabParts(3, 1.0, 6.0, 1)

    assert nab_neutral_fp_weight(result) == 0.5
    assert result.raw(0.5) == -3.0


def test_nab_neutral_fp_weight_of_a_cost_below_one_false_positive_is_defined():
    # One false positive just after a window costs less than 1: (1 + 1) / 0.5.
    assert nab_neutral_fp_weight(NabParts(1, 1.0, 0.5, 0)) == 4.0


def test_nab_neutral_fp_weight_without_false_positive_cost_raises():
    with pytest.raises(ValueError, match="False positive cost 0.0"):
        nab_neutral_fp_weight(NabParts(1, 1.0, 0.0, 0))
