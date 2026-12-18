"""Options of the whole test suite.

`--eval-days-granted-by-owner` (`scoring.day_roles.EVAL_DAYS_FLAG`, the spelling of every
command that can score an eval day): an integration case that reads the eval days' labels is
skipped unless it is given, on the owner's grant for that run.
"""

import pytest

from scoring.day_roles import EVAL_DAYS_FLAG


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        EVAL_DAYS_FLAG,
        action="store_true",
        help="Run the integration cases that read the eval days' labels (the owner's grant)",
    )


@pytest.fixture
def eval_days_granted(request: pytest.FixtureRequest) -> bool:
    """Whether this run may read the eval days' labels."""
    return bool(request.config.getoption(EVAL_DAYS_FLAG))
