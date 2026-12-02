"""Calibrate NAB's false positive weight on the dataset: `just calibrate-nab`
(`.claude/decisions/evaluation.md`, 2026-12-02).

The weight `w` (`scoring.detection.NAB_A_FP`) is the one at which a detector firing at random
scores 0 on average, as NAB calibrates its profiles. The random detector: over each day
scenario of the catalogue, every tick of the replayed window (an instant that is a whole
multiple of `RANDOM_STEP` since the UTC epoch: every whole minute) fires independently with
probability `RANDOM_PROBABILITY`, one detection at that tick. Each scenario is scored as one
run by `scoring.detection` (its matching and `nab_parts`), and the runs are pooled.

The raw score is linear in `w`, so the expected pooled score is 0 at
`w = E[credit + NAB_A_FN * detected] / E[unweighted false positive cost]`
(`nab_neutral_fp_weight`, on the expected parts):

- the denominator is exact. Whether a detection is a false positive depends on its time
  alone, so the expected cost is the probability times the cost of every tick that would be
  one, all of them scored at once;
- the numerator is a Monte Carlo mean over `CALIBRATION_TRIALS` draws, seeded with
  `CALIBRATION_SEED`. A draw covers the ticks inside a detection window only: a false
  positive matches no incident, so leaving it out changes no match. Its standard error is
  reported with `w`'s.

Read only: it reads the catalogue and the labels of the day scenarios (scoring code, which may
read every day's labels), writes nothing and replays nothing. It prints `w` at `RANDOM_STEP`,
and for the owner at the steps of `STEPS_SHOWN`, which are not stored (the step is the open
point of the decision).

Exit codes: 0, `NAB_A_FP` is the calibration at `RANDOM_STEP` rounded to `NAB_A_FP_DECIMALS`
decimals (`rounded_weight`); 3 (`EXIT_DISAGREES`), it is not; 1, a refusal this command raises
on purpose (`EXPECTED_ERRORS`), logged without a traceback. Any other exception is a bug.
"""

import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np

from config import get_config
from replayer.isolation import ForeignEndpointError, require_shelkyr_endpoints
from replayer.window import ReplayWindow
from scoring.catalogue import (
    DAY_SCENARIOS,
    CatalogueError,
    catalogue_path,
    read_catalogue,
    select_scenarios,
)
from scoring.detection import (
    NAB_A_FP,
    CutWindowError,
    Detection,
    Incident,
    NabParts,
    Verdict,
    match_detections,
    nab_metrics,
    nab_neutral_fp_weight,
    nab_parts,
    pool_nab_parts,
)
from scoring.replay_run import ExpectedIncidentsError, read_scenario_incidents
from scoring.scenarios import Scenario
from storage.s3_client import MissingPartitionError, S3Client
from utils.logging import get_logger

logger = get_logger(__name__)

# The random detector of the calibration: NAB's rate, one draw per minute, the grain of the
# labels and of the business KPIs (evaluation.md, 2026-12-02).
RANDOM_STEP = timedelta(minutes=1)
RANDOM_PROBABILITY = 0.1
# Printed beside RANDOM_STEP to show how much the step moves w; never stored.
STEPS_SHOWN = (timedelta(minutes=5), timedelta(seconds=30))
CALIBRATION_SEED = 42
# Enough for a standard error of w below 1e-4 at the one-minute step (measured: 7e-5).
CALIBRATION_TRIALS = 10_000
# NAB_A_FP is stored rounded to this many decimals.
NAB_A_FP_DECIMALS = 2
EXIT_FAILED = 1
EXIT_DISAGREES = 3
# The refusals this command raises on purpose, each with a message saying what is wrong.
EXPECTED_ERRORS: tuple[type[Exception], ...] = (
    ForeignEndpointError,  # an endpoint is not Shelkyr's
    CatalogueError,  # the catalogue cannot be read
    MissingPartitionError,  # a labels day is absent
    CutWindowError,  # the labels changed since: a scenario now cuts a detection window
    ExpectedIncidentsError,  # the labels changed since: another count than the scenario's
)
_RANDOM_STAGE = "random"
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


@dataclass(frozen=True)
class CalibrationRun:
    """A day scenario as the calibration scores it: its window and its incidents."""

    name: str
    window: ReplayWindow
    incidents: tuple[Incident, ...]


@dataclass(frozen=True)
class RandomDetector:
    step: timedelta
    probability: float


@dataclass(frozen=True)
class Calibration:
    detector: RandomDetector
    trials: int
    expected: NabParts  # the expected parts, pooled over the runs
    expected_false_positives: float
    weight: float  # w: the expected pooled score is 0 at it
    weight_se: float  # the Monte Carlo standard error of w

    @property
    def expected_score(self) -> float:
        """The random detector's expected pooled score at NAB_A_FP (linear in the parts)."""
        return nab_metrics(self.expected)[0]["detection.nab_score"]


@dataclass(frozen=True)
class _Ticks:
    """One run's ticks, scored all fired at once."""

    run: CalibrationRun
    false_positives: int  # ticks that are false positives
    false_positive_cost: float  # their summed unweighted cost
    inside: tuple[Detection, ...]  # the ticks inside a detection window, as detections


def ticks(window: ReplayWindow, step: timedelta) -> list[datetime]:
    """The instants of `[start, end)` that are whole multiples of `step` since the UTC epoch."""
    first = -((_EPOCH - window.start) // step)  # the ceiling of (start - epoch) / step
    moments = []
    moment = _EPOCH + first * step
    while moment < window.end:
        moments.append(moment)
        moment += step
    return moments


def calibrate(runs: Sequence[CalibrationRun], detector: RandomDetector, trials: int) -> Calibration:
    """`w` for `detector` over `runs`, each scored as a run and pooled (module docstring)."""
    every = [_score_every_tick(run, detector.step) for run in runs]
    cost = detector.probability * sum(t.false_positive_cost for t in every)
    rng = np.random.default_rng(CALIBRATION_SEED)
    draws = [_draw(every, detector.probability, rng) for _ in range(trials)]
    incidents = sum(len(run.incidents) for run in runs)
    # The cost is exact, so each draw's w is its numerator over it, and w is their mean.
    weights = [nab_neutral_fp_weight(_with_cost(draw, cost)) for draw in draws]
    expected = NabParts(
        incidents,
        float(np.mean([draw.credit for draw in draws])),
        cost,
        float(np.mean([draw.missed for draw in draws])),
    )
    return Calibration(
        detector,
        trials,
        expected,
        detector.probability * sum(t.false_positives for t in every),
        nab_neutral_fp_weight(expected),
        float(np.std(weights, ddof=1) / np.sqrt(trials)),
    )


def rounded_weight(weight: float) -> float:
    """`weight` as NAB_A_FP stores it."""
    return round(weight, NAB_A_FP_DECIMALS)


def check_constant(weight: float) -> int:
    """The exit code: 0 when NAB_A_FP is `weight` rounded as stored, EXIT_DISAGREES when not."""
    calibrated = rounded_weight(weight)
    if calibrated != NAB_A_FP:
        logger.error(
            "NAB_A_FP is %s in scoring/detection.py, the calibration gives %s (w = %.5f). "
            "Expected them equal: the weight is fixed once, before any method reading "
            "telemetry is scored (evaluation.md, 2026-12-02)",
            NAB_A_FP,
            calibrated,
            weight,
        )
        return EXIT_DISAGREES
    logger.info(
        "NAB_A_FP = %s is the calibration rounded to %d decimals", NAB_A_FP, NAB_A_FP_DECIMALS
    )
    return 0


def read_runs(s3: S3Client, scenarios: dict[str, Scenario]) -> list[CalibrationRun]:
    """The day scenarios of the catalogue `scenarios`, with their incidents read from the
    labels and checked as before a replay."""
    days = select_scenarios([DAY_SCENARIOS], scenarios)
    return [
        CalibrationRun(
            scenario.name,
            scenario.window,
            tuple(read_scenario_incidents(s3, scenario.window, scenario.expected_incidents)),
        )
        for scenario in days
    ]


def render(runs: Sequence[CalibrationRun], calibrations: Sequence[Calibration]) -> str:
    """The calibration as printed: one line per step."""
    incidents = sum(len(run.incidents) for run in runs)
    hours = sum((run.window.end - run.window.start for run in runs), timedelta(0)) / timedelta(
        hours=1
    )
    first = calibrations[0]
    lines = [
        f"NAB false positive weight: a random detector over {len(runs)} day scenario(s), "
        f"{incidents} incident(s), {hours:.1f} h replayed",
        f"each tick fires with probability {first.detector.probability}; {first.trials} "
        f"trials, seed {CALIBRATION_SEED}; stored NAB_A_FP = {NAB_A_FP}",
        "",
        f"{'step':>8} {'w':>8} {'w s.e.':>8} {'rounded':>8} {'found':>7} {'false pos.':>10} "
        f"{'credit':>8} {'fp cost':>9} {'score at NAB_A_FP':>18}",
    ]
    for calibration in calibrations:
        expected = calibration.expected
        lines.append(
            f"{_step_text(calibration.detector.step):>8} {calibration.weight:>8.4f} "
            f"{calibration.weight_se:>8.5f} {rounded_weight(calibration.weight):>8.2f} "
            f"{expected.detected / expected.incidents:>7.3f} "
            f"{calibration.expected_false_positives:>10.1f} {expected.credit:>8.2f} "
            f"{expected.false_positive_cost:>9.2f} {calibration.expected_score:>18.2f}"
        )
    lines += [
        "",
        f"found: the expected share of the {incidents} incidents detected; false pos., credit, "
        "fp cost (unweighted): expected pooled values; score: the expected pooled NAB score",
        f"stored: the first step ({_step_text(RANDOM_STEP)}); the others are shown, not stored",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    config = get_config()
    try:
        require_shelkyr_endpoints(config)
        runs = read_runs(S3Client.from_config(config), read_catalogue(catalogue_path()))
    except EXPECTED_ERRORS as error:
        logger.error("Calibration refused by %s: %s", type(error).__name__, error)
        return EXIT_FAILED
    calibrations = [
        calibrate(runs, RandomDetector(step, RANDOM_PROBABILITY), CALIBRATION_TRIALS)
        for step in (RANDOM_STEP, *STEPS_SHOWN)
    ]
    sys.stdout.write(render(runs, calibrations))
    sys.stdout.flush()  # the table before the verdict, which goes to stderr
    return check_constant(calibrations[0].weight)


def _score_every_tick(run: CalibrationRun, step: timedelta) -> _Ticks:
    detections = [
        Detection(sequence, moment, _RANDOM_STAGE, None)
        for sequence, moment in enumerate(ticks(run.window, step))
    ]
    verdicts = match_detections(run.incidents, detections)
    false = [verdict for verdict in verdicts if verdict.verdict is Verdict.FALSE_POSITIVE]
    inside = tuple(v.detection for v in verdicts if v.verdict is not Verdict.FALSE_POSITIVE)
    return _Ticks(run, len(false), nab_parts(run.incidents, false).false_positive_cost, inside)


def _draw(every: Sequence[_Ticks], probability: float, rng: np.random.Generator) -> NabParts:
    """One draw of the random detector over the ticks inside a window, scored run by run and
    pooled: its false positive cost is 0, the exact expectation replacing it."""
    parts = []
    for run_ticks in every:
        fired = rng.random(len(run_ticks.inside)) < probability
        detections = [d for d, fires in zip(run_ticks.inside, fired, strict=True) if fires]
        incidents = run_ticks.run.incidents
        parts.append(nab_parts(incidents, match_detections(incidents, detections)))
    return pool_nab_parts(parts)


def _with_cost(parts: NabParts, cost: float) -> NabParts:
    return NabParts(parts.incidents, parts.credit, cost, parts.missed)


def _step_text(step: timedelta) -> str:
    seconds = int(step.total_seconds())
    return f"{seconds // 60} min" if seconds % 60 == 0 else f"{seconds} s"


if __name__ == "__main__":
    raise SystemExit(main())
