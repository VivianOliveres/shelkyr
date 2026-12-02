"""NAB's false positive weight is the calibration on the day scenarios: the stored constant
cannot drift from the labels (`.claude/decisions/evaluation.md`, 2026-12-02).

Needs `just up` and the bronze labels (`normalize_bank`), and the environment of
`infra-local/.env` (`just test-integration` loads it). Reads only; about ten seconds.
"""

import pytest
from replayer_stack import checked_config

from scoring.calibrate_nab import (
    CALIBRATION_TRIALS,
    RANDOM_PROBABILITY,
    RANDOM_STEP,
    RandomDetector,
    calibrate,
    check_constant,
    read_runs,
)
from scoring.catalogue import catalogue_path, read_catalogue
from storage.s3_client import S3Client

pytestmark = pytest.mark.integration


def test_the_stored_false_positive_weight_is_the_calibration_on_the_day_scenarios():
    runs = read_runs(S3Client.from_config(checked_config()), read_catalogue(catalogue_path()))

    calibration = calibrate(
        runs, RandomDetector(RANDOM_STEP, RANDOM_PROBABILITY), CALIBRATION_TRIALS
    )

    assert check_constant(calibration.weight) == 0, (
        f"w = {calibration.weight:.5f}: run `just calibrate-nab`"
    )
