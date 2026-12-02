"""The calibration of NAB's false positive weight (`scoring.calibrate_nab`), on synthetic runs
whose expectation is computed by hand, and its reading of the labels from real Parquet under
`tmp_path`. Hand values use `s(y) = -tanh(5 y / 2)`."""

import math
from datetime import timedelta

import pytest
from replayer_bronze import at
from scoring_labels import D12, label, write_labels

from replayer.window import ReplayWindow
from scoring.calibrate_nab import (
    CALIBRATION_SEED,
    EXIT_DISAGREES,
    CalibrationRun,
    RandomDetector,
    calibrate,
    check_constant,
    read_runs,
    render,
    rounded_weight,
    ticks,
)
from scoring.detection import NAB_A_FP, Incident
from scoring.scenarios import Scenario, ScenarioKind
from storage.paths import RAW_BANK_TELEMETRY
from storage.s3_client import S3Client

MINUTE = timedelta(minutes=1)
A = Incident(at(12, 10, 12), "Tomcat01", "high CPU usage")  # window 10:11 to 10:27
# One hour, 60 ticks of a minute: 11 before A's window (no window before them: cost 1 each),
# 17 inside it, 32 after it at y = k/16 for k = 1..32 (all below 3).
RUN = CalibrationRun("2021-03-12-day", ReplayWindow(at(12, 10), at(12, 11)), (A,))
FALSE_POSITIVE_COST = 11 + sum(math.tanh(5 * k / 32) for k in range(1, 33))
S_START = math.tanh(2.5)


def test_ticks_are_the_multiples_of_the_step_inside_the_window_end_excluded():
    assert ticks(ReplayWindow(at(12, 10, 0, 30), at(12, 10, 3)), MINUTE) == [
        at(12, 10, 1),
        at(12, 10, 2),
    ]
    assert ticks(ReplayWindow(at(12, 10, 52), at(12, 11, 1)), 5 * MINUTE) == [
        at(12, 10, 55),
        at(12, 11),
    ]
    assert ticks(ReplayWindow(at(12, 10), at(12, 10, 1)), timedelta(seconds=30)) == [
        at(12, 10),
        at(12, 10, 0, 30),
    ]


def test_calibrate_a_detector_firing_at_every_tick_gives_the_hand_computed_weight():
    # Every tick fires: A is found at its window's start (credit 1, detected 1), and every
    # tick outside it is a false positive. w = (1 + 1) / cost.
    calibration = calibrate([RUN], RandomDetector(MINUTE, 1.0), trials=3)

    assert calibration.weight == pytest.approx(2 / FALSE_POSITIVE_COST, rel=1e-12)
    assert calibration.weight_se == 0.0
    assert calibration.expected_false_positives == 43
    assert calibration.expected.credit == 1.0
    assert calibration.expected.missed == 0.0
    assert calibration.expected.false_positive_cost == pytest.approx(FALSE_POSITIVE_COST)
    assert calibration.expected_score == pytest.approx(
        100 * (2 - NAB_A_FP * FALSE_POSITIVE_COST) / 2
    )


def test_calibrate_a_random_detector_estimates_the_exact_weight_within_its_standard_error():
    # A is found at the j-th tick of its window (j = 0..16) with probability p (1 - p)^j,
    # earning s((j - 16) / 16) / s(-1) and A_FN; the cost is exact: p times every false
    # positive tick's.
    p = 0.5
    numerator = sum(
        p * (1 - p) ** j * (math.tanh(5 * (16 - j) / 32) / S_START + 1) for j in range(17)
    )
    exact = numerator / (p * FALSE_POSITIVE_COST)

    calibration = calibrate([RUN], RandomDetector(MINUTE, p), trials=4000)

    assert calibration.expected.false_positive_cost == pytest.approx(p * FALSE_POSITIVE_COST)
    assert calibration.expected_false_positives == p * 43
    assert 0 < calibration.weight_se < 0.01 * exact
    assert abs(calibration.weight - exact) < 4 * calibration.weight_se


def test_calibrate_twice_gives_the_same_weight():
    detector = RandomDetector(MINUTE, 0.5)

    first, second = (calibrate([RUN], detector, trials=50) for _ in range(2))

    assert first == second


def test_calibrate_pools_the_runs():
    later = CalibrationRun(
        "2021-03-13-day",
        ReplayWindow(at(13, 10), at(13, 11)),
        (Incident(at(13, 10, 12), "Mysql02", "network latency"),),
    )

    calibration = calibrate([RUN, later], RandomDetector(MINUTE, 1.0), trials=2)

    assert calibration.expected.incidents == 2
    assert calibration.weight == pytest.approx(4 / (2 * FALSE_POSITIVE_COST), rel=1e-12)


def test_rounded_weight_keeps_two_decimals():
    assert (rounded_weight(0.17948), rounded_weight(0.1749)) == (0.18, 0.17)


@pytest.mark.parametrize("offset", [0.0, 0.004, -0.004])
def test_check_constant_of_a_weight_rounding_to_the_stored_one_exits_zero(offset):
    assert check_constant(NAB_A_FP + offset) == 0


@pytest.mark.parametrize("offset", [0.006, -0.006])
def test_check_constant_of_a_weight_rounding_elsewhere_exits_disagreeing(offset):
    assert check_constant(NAB_A_FP + offset) == EXIT_DISAGREES


def test_read_runs_reads_the_incidents_of_the_day_scenarios_only(tmp_path):
    s3 = S3Client.for_directory(tmp_path / "lake")
    (tmp_path / "lake" / RAW_BANK_TELEMETRY / "2021_03_12").mkdir(parents=True)
    later = Incident(at(12, 15), "Redis01", "high memory usage")
    write_labels(s3, D12, [label(i.t0, i.component, i.reason) for i in (later, A)])
    day = Scenario("2021-03-12-day", ScenarioKind.DAY, D12, at(12, 0), at(13, 0), 2, False)
    incident = Scenario(
        "2021-03-12-01", ScenarioKind.INCIDENT, D12, at(12, 9, 42), at(12, 10, 32), 1, False
    )

    runs = read_runs(s3, {day.name: day, incident.name: incident})

    assert runs == [CalibrationRun(day.name, day.window, (A, later))]


def test_render_prints_one_line_per_step_with_its_weight():
    detectors = [RandomDetector(step, 1.0) for step in (MINUTE, 5 * MINUTE, MINUTE / 2)]
    calibrations = [calibrate([RUN], detector, trials=2) for detector in detectors]

    text = render([RUN], calibrations)

    assert "over 1 day scenario(s), 1 incident(s), 1.0 h replayed" in text
    assert f"probability 1.0; 2 trials, seed {CALIBRATION_SEED};" in text
    rows = [line.split() for line in text.splitlines() if line.lstrip()[:2] in {"1 ", "5 ", "30"}]
    assert [row[:3] for row in rows] == [
        ["1", "min", f"{calibrations[0].weight:.4f}"],
        ["5", "min", f"{calibrations[1].weight:.4f}"],
        ["30", "s", f"{calibrations[2].weight:.4f}"],
    ]


def test_render_prints_the_expected_counts_and_score_of_a_step():
    # Every tick fires: both incidents found at their window's start (credit 2); false
    # positives: 11 ticks before A's window, 11 between the two, 4 after D's.
    later = Incident(at(12, 10, 40), "Mysql02", "network latency")  # window 10:39 to 10:55
    run = CalibrationRun("2021-03-12-day", RUN.window, (A, later))
    calibration = calibrate([run], RandomDetector(MINUTE, 1.0), trials=2)

    row = render([run], [calibration]).splitlines()[4].split()

    assert row[3:] == [
        "0.00000",
        f"{rounded_weight(calibration.weight):.2f}",
        "1.000",
        "26.0",
        "2.00",
        f"{calibration.expected.false_positive_cost:.2f}",
        f"{calibration.expected_score:.2f}",
    ]
