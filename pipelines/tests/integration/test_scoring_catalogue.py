"""The committed scenario catalogue is what the labels give: it cannot drift from them. The
roles of the days are given to exactly the dataset's days.

Needs `just up`, the raw telemetry directories and the bronze labels (`normalize_bank`), and
the environment of `infra-local/.env` (`just test-integration` loads it). Reads only.
"""

import difflib

import pytest
from replayer_stack import checked_config

from scoring.build_catalogue import build
from scoring.catalogue import catalogue_path, render
from scoring.day_roles import DAY_ROLES
from scoring.labels import dataset_days
from storage.s3_client import S3Client

pytestmark = pytest.mark.integration


def test_the_committed_catalogue_equals_what_the_labels_give():
    committed = catalogue_path().read_text(encoding="utf-8")

    derived = render(build(S3Client.from_config(checked_config())))

    difference = "".join(
        difflib.unified_diff(
            committed.splitlines(keepends=True),
            derived.splitlines(keepends=True),
            "committed",
            "derived",
            n=1,
        )
    )
    assert not difference, f"Regenerate it with `just scenarios`:\n{difference[:3000]}"


def test_every_dataset_day_has_a_role_and_no_other_day_has_one():
    days = dataset_days(S3Client.from_config(checked_config()))

    assert sorted(days) == sorted(DAY_ROLES)
