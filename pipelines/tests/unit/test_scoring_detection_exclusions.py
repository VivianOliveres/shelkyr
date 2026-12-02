"""The exclusions of unlabelled user-facing failures in the detection score
(`scoring.detection`; `.claude/decisions/evaluation.md`, 2026-12-02, the last two entries),
on synthetic incidents, exclusions and detections of production shape (aware instants, times
on the minute)."""

from datetime import timedelta

import pytest
from replayer_bronze import at

from replayer.window import ReplayWindow
from scoring.detection import (
    Detection,
    Exclusion,
    ExclusionCategory,
    Incident,
    MixedExclusionsError,
    OverlappingExclusionsError,
    Verdict,
    exclusion_breakdown,
    exclusions_version,
    match_detections,
    matching_record,
    pool_scores,
    score_detections,
)

STRICT, LOOSE = ExclusionCategory.STRICT, ExclusionCategory.LOOSE
A = Incident(at(12, 10, 12), "Tomcat01", "high CPU usage")  # window 10:11 to 10:27
WINDOW = ReplayWindow(at(12, 10), at(12, 13))  # three hours
# First wrong 11:00, back at level 11:10: window 10:59 to 11:25, both bounds included.
OUTAGE = Exclusion(at(12, 11), at(12, 11, 10), "2021-03-12-1100", STRICT)
# First wrong 10:20 (inside A's window 10:11 to 10:27), back 10:30: window 10:19 to 10:45.
AROUND_A = Exclusion(at(12, 10, 20), at(12, 10, 30), "2021-03-12-1020", LOOSE)
HOUR = timedelta(hours=1)
MINUTE = timedelta(minutes=1)


def detection(sequence: int, *moment: float) -> Detection:
    """A detection of 2021-03-12 at a UTC+8 wall time (hour, minute[, second])."""
    return Detection(sequence, at(12, *moment), "skeleton", "Tomcat01")  # type: ignore[arg-type]


def test_a_detection_inside_an_exclusion_is_excluded_neither_match_nor_false_positive():
    score = score_detections([A], [detection(0, 11, 5)], WINDOW, [OUTAGE])

    (verdict,) = score.verdicts
    assert (verdict.verdict, verdict.incident, verdict.exclusion) == (
        Verdict.EXCLUDED,
        None,
        OUTAGE,
    )
    m = score.metrics
    assert (m["detection.excluded"], m["detection.false_positives"]) == (1, 0)
    assert (m["detection.matches"], m["detection.duplicates"], m["detection.detections"]) == (
        0,
        0,
        1,
    )
    # It earns and costs nothing: NAB sees A missed and nothing else.
    assert (score.nab.credit, score.nab.false_positive_cost, score.nab.missed) == (0.0, 0.0, 1)
    assert m["detection.nab_score"] == 0.0


def test_an_exclusion_window_holds_both_its_bounds_and_nothing_beyond():
    detections = [
        detection(0, 10, 58, 59.999),  # just before first_wrong - 1 min
        detection(1, 10, 59),  # first_wrong - 1 min
        detection(2, 11, 25),  # back_at_level + 15 min
        detection(3, 11, 25, 0.001),
    ]

    verdicts = match_detections([], detections, [OUTAGE])

    assert [v.verdict for v in verdicts] == [
        Verdict.FALSE_POSITIVE,
        Verdict.EXCLUDED,
        Verdict.EXCLUDED,
        Verdict.FALSE_POSITIVE,
    ]


def test_inside_a_labelled_window_the_labelled_window_wins():
    # 10:21 and 10:25 lie in A's window and in AROUND_A's: a match, then a duplicate; 10:30
    # lies in AROUND_A's only.
    detections = [detection(0, 10, 21), detection(1, 10, 25), detection(2, 10, 30)]

    score = score_detections([A], detections, WINDOW, [AROUND_A])

    assert [v.verdict for v in score.verdicts] == [
        Verdict.MATCH,
        Verdict.DUPLICATE,
        Verdict.EXCLUDED,
    ]
    assert [v.exclusion for v in score.verdicts] == [None, None, AROUND_A]


def test_the_excluded_time_leaves_the_normal_period_outside_the_labelled_windows_only():
    # Labelled: A's 16 minutes. AROUND_A 10:19 to 10:45 outside A's: 10:27 to 10:45, 18 min;
    # OUTAGE 10:59 to 11:25, 26 min.
    score = score_detections([A], [detection(0, 12)], WINDOW, [AROUND_A, OUTAGE])

    m = score.metrics
    assert m["detection.excluded_hours"] == pytest.approx(44 / 60)
    assert m["detection.normal_period_hours"] == pytest.approx((180 - 16 - 44) / 60)
    assert m["detection.false_positives_per_hour"] == pytest.approx(1 / ((180 - 16 - 44) / 60))
    assert [o.excluded_time for o in score.exclusions] == [18 * MINUTE, 26 * MINUTE]


def test_an_exclusion_crossing_the_replayed_window_counts_its_part_inside_only():
    early = ReplayWindow(at(12, 11, 5), at(12, 12))  # OUTAGE's window from 11:05: 20 minutes

    score = score_detections([], [], early, [OUTAGE])

    assert score.metrics["detection.excluded_hours"] == pytest.approx(20 / 60)
    assert score.metrics["detection.normal_period_hours"] == pytest.approx(35 / 60)
    assert score.metrics["detection.exclusions_strict"] == 1


def test_an_exclusion_outside_the_window_or_hidden_by_labelled_windows_is_not_scored():
    # Two incident windows, 10:39 to 10:55 and 10:51 to 11:07, cover all of 10:40 to 10:57.
    first = Incident(at(12, 10, 40), "Mysql01", "high CPU usage")
    second = Incident(at(12, 10, 52), "Redis01", "high memory usage")
    hidden = Exclusion(at(12, 10, 41), at(12, 10, 42), "hidden", LOOSE)  # 10:40 to 10:57
    elsewhere = Exclusion(at(12, 14), at(12, 14, 5), "later", STRICT)
    partly = Exclusion(at(12, 11, 1), at(12, 11, 2), "partly", STRICT)  # 11:00 to 11:17

    score = score_detections(
        [first, second], [], ReplayWindow(at(12, 10), at(12, 11, 30)), [hidden, elsewhere, partly]
    )

    assert [o.exclusion for o in score.exclusions] == [partly]
    assert score.exclusions[0].excluded_time == 10 * MINUTE  # 11:07 to 11:17
    assert score.metrics["detection.exclusions_loose"] == 0


def test_an_exclusion_whose_last_instant_starts_the_window_counts_when_detected_there():
    after = ReplayWindow(at(12, 11, 25), at(12, 12))  # OUTAGE's window ends at 11:25, included

    detected = score_detections([], [detection(0, 11, 25)], after, [OUTAGE])
    quiet = score_detections([], [], after, [OUTAGE])

    assert [(o.exclusion, o.excluded_time, o.detections) for o in detected.exclusions] == [
        (OUTAGE, timedelta(0), 1)
    ]
    assert detected.metrics["detection.exclusions_strict_detected"] == 1
    assert quiet.exclusions == ()


def test_score_counts_per_category_the_exclusions_with_an_excluded_detection():
    detections = [detection(0, 10, 30), detection(1, 10, 31), detection(2, 12)]

    m = score_detections([A], detections, WINDOW, [AROUND_A, OUTAGE]).metrics

    assert (m["detection.exclusions_loose"], m["detection.exclusions_loose_detected"]) == (1, 1)
    assert (m["detection.exclusions_strict"], m["detection.exclusions_strict_detected"]) == (1, 0)
    assert m["detection.excluded"] == 2


def test_exclusion_breakdown_counts_each_category_in_order():
    score = score_detections([A], [detection(0, 10, 30)], WINDOW, [AROUND_A, OUTAGE])

    assert exclusion_breakdown(score.exclusions) == {
        "strict": {"episodes": 1, "detected": 0, "detections": 0},
        "loose": {"episodes": 1, "detected": 1, "detections": 1},
    }


def test_a_false_positive_after_an_exclusion_is_discounted_from_the_labelled_windows_only():
    # 11:26 is one minute after OUTAGE's window: no labelled window ended before it, so it
    # costs the whole weight, as without the exclusion.
    with_it = score_detections([], [detection(0, 11, 26)], WINDOW, [OUTAGE])
    without = score_detections([], [detection(0, 11, 26)], WINDOW, [])

    assert with_it.nab.false_positive_cost == without.nab.false_positive_cost == 1.0


def test_pool_counts_an_exclusion_reached_by_two_runs_once():
    first = ReplayWindow(at(12, 10, 50), at(12, 11, 5))
    second = ReplayWindow(at(12, 11, 5), at(12, 11, 40))
    one = score_detections([], [], first, [OUTAGE])
    two = score_detections([], [detection(0, 11, 20)], second, [OUTAGE])

    pooled = pool_scores([one, two])

    (outcome,) = pooled.exclusions
    assert (outcome.exclusion, outcome.excluded_time, outcome.detections) == (
        OUTAGE,
        26 * MINUTE,
        1,
    )
    m = pooled.metrics
    assert (m["detection.exclusions_strict"], m["detection.exclusions_strict_detected"]) == (1, 1)
    assert m["detection.excluded_hours"] == pytest.approx(26 / 60)
    assert m["detection.normal_period_hours"] == pytest.approx((50 - 26) / 60)
    assert pooled.exclusions_version == exclusions_version([OUTAGE])


def test_pool_refuses_runs_scored_with_different_lists_of_exclusions():
    one = score_detections([], [], ReplayWindow(at(12, 10), at(12, 11)), [OUTAGE])
    two = score_detections([], [], ReplayWindow(at(12, 11), at(12, 12)), [OUTAGE, AROUND_A])

    with pytest.raises(MixedExclusionsError, match=exclusions_version([OUTAGE])):
        pool_scores([one, two])


def test_score_refuses_two_exclusions_that_share_an_instant_naming_both():
    touching = Exclusion(at(12, 11, 26), at(12, 11, 30), "2021-03-12-1126", LOOSE)  # from 11:25

    with pytest.raises(OverlappingExclusionsError, match="2021-03-12-1100 .* and 2021-03-12-1126"):
        score_detections([], [], WINDOW, [touching, OUTAGE])
    apart = Exclusion(at(12, 11, 27), at(12, 11, 30), "2021-03-12-1127", LOOSE)  # from 11:26
    assert len(score_detections([], [], WINDOW, [apart, OUTAGE]).exclusions) == 2


def test_exclusions_version_ignores_the_order_and_follows_every_field():
    base = exclusions_version([OUTAGE, AROUND_A])

    assert base == exclusions_version([AROUND_A, OUTAGE])
    assert base != exclusions_version([OUTAGE])
    changed = [
        Exclusion(OUTAGE.first_wrong, OUTAGE.back_at_level + MINUTE, OUTAGE.name, STRICT),
        Exclusion(OUTAGE.first_wrong - MINUTE, OUTAGE.back_at_level, OUTAGE.name, STRICT),
        Exclusion(OUTAGE.first_wrong, OUTAGE.back_at_level, "renamed", STRICT),
        Exclusion(OUTAGE.first_wrong, OUTAGE.back_at_level, OUTAGE.name, LOOSE),
    ]
    assert len({base, *(exclusions_version([c, AROUND_A]) for c in changed)}) == 5


def test_matching_record_names_the_exclusion_of_each_excluded_detection():
    score = score_detections([A], [detection(0, 11, 5)], WINDOW, [OUTAGE])

    record = matching_record(score)

    assert record["detections"][0]["verdict"] == "excluded"
    assert record["detections"][0]["exclusion"] == "2021-03-12-1100"
    assert record["exclusions_sha256"] == exclusions_version([OUTAGE])
    assert record["exclusions"] == [
        {
            "name": "2021-03-12-1100",
            "category": "strict",
            "window_start": "2021-03-12T02:59:00+00:00",
            "window_end": "2021-03-12T03:25:00+00:00",
            "excluded_s": 26 * 60.0,
            "detections": 1,
        }
    ]


# A window inside detection and exclusion windows only, as the scenario 2021-03-09-01 inside
# the 03-09 morning: A's window 10:11 to 10:27, the rest under COVERING (09:49 to 10:35).
COVERING = Exclusion(at(12, 9, 50), at(12, 10, 20), "2021-03-12-0950", LOOSE)
COVERED = ReplayWindow(at(12, 10), at(12, 10, 30))
NO_NORMAL = "no normal period: the window lies inside detection and exclusion windows"


@pytest.mark.parametrize("found", [[], [detection(0, 10, 5), detection(1, 10, 13)]])
def test_a_window_without_normal_period_leaves_the_false_positive_rate_undefined(found):
    score = score_detections([A], found, COVERED, [COVERING])

    m = score.metrics
    assert m["detection.normal_period_hours"] == 0.0
    assert "detection.false_positives_per_hour" not in m
    assert score.undefined["detection.false_positives_per_hour"] == NO_NORMAL
    assert m["detection.false_positives"] == 0
    assert m["detection.excluded"] == len(found) // 2


def test_a_pool_without_normal_period_leaves_the_rate_undefined_and_with_one_defines_it():
    covered = score_detections([A], [], COVERED, [COVERING])
    later = score_detections(
        [], [detection(0, 11)], ReplayWindow(at(12, 10, 30), at(12, 11, 30)), [COVERING]
    )

    alone = pool_scores([covered])
    both = pool_scores([covered, later])

    assert alone.undefined["detection.false_positives_per_hour"] == NO_NORMAL
    assert "detection.false_positives_per_hour" not in alone.metrics
    # 10:35 to 11:30 of normal period, one false positive.
    assert both.metrics["detection.false_positives_per_hour"] == pytest.approx(60 / 55)
    assert "detection.false_positives_per_hour" not in both.undefined
