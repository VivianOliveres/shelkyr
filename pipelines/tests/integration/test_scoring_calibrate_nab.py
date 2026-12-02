"""The report of `just calibrate-nab` runs against the stack and reproduces the weight measured
on 2026-12-02 (`docs/scoring.md`, "The weight of a false positive"): the page's numbers stay
true while the labels and the scoring do not change.

Needs `just up` and the bronze labels (`normalize_bank`), and the environment of
`infra-local/.env` (`just test-integration` loads it). Reads only; about thirty seconds.
"""

import pytest

from scoring.calibrate_nab import main

pytestmark = pytest.mark.integration

# The weight at which the random detector scores 0 at a one-minute step, measured on
# 2026-12-02 (standard error 7e-5) with the exclusions of `scenarios/bank-exclusions.toml`:
# 0.1795 before them, when a tick inside an unlabelled failure was a false positive.
MEASURED_WEIGHT = 0.1948
# The seed fixes the draws, so unchanged labels and code print the same value. The tolerance,
# about seven standard errors, lets a new random stream of numpy pass and fails on a change of
# the labels, the matching or the score that moves the weight more than its noise could.
TOLERANCE = 0.0005


def test_the_report_runs_on_the_day_scenarios_and_reproduces_the_measured_weight(capsys):
    assert main() == 0

    rows = [line.split() for line in capsys.readouterr().out.splitlines()]
    (one_minute,) = [row for row in rows if row[:2] == ["1", "min"]]
    assert abs(float(one_minute[2]) - MEASURED_WEIGHT) < TOLERANCE, one_minute
