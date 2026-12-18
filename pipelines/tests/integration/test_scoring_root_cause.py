"""The closed lists of the root-cause scoring (`scoring.root_cause`) hold every label of the
dataset: a label off them would be refused at scoring time, and the lists would be wrong.

One test per day role, so that a run can leave out the eval days' labels: reading them here
scores nothing and chooses nothing, but whether to read them is the owner's call
(`pytest -k "train or tuning"`).

Needs `just up` and the bronze labels (`normalize_bank`), and the environment of
`infra-local/.env` (`just test-integration` loads it). Reads only.
"""

import pytest
from replayer_stack import checked_config

from scoring.day_roles import DAY_ROLES, DayRole
from scoring.labels import read_dataset_incidents
from scoring.root_cause import COMPONENTS, REASONS
from storage.s3_client import S3Client

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("role", list(DayRole), ids=[role.value for role in DayRole])
def test_every_label_of_the_days_of_a_role_is_on_the_closed_lists(role):
    days = sorted(day for day, known in DAY_ROLES.items() if known is role)
    # The span from the first to the last day of a role holds no day of another role.
    incidents = read_dataset_incidents(S3Client.from_config(checked_config()), days)

    assert incidents, f"no incident read on the {role} days {days}"
    assert sorted({i.component for i in incidents} - set(COMPONENTS)) == []
    assert sorted({i.reason for i in incidents} - set(REASONS)) == []
