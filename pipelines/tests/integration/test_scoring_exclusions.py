"""Every user-facing episode the two rules of `scoring.user_episodes` find on the ten days lies
inside an incident's detection window or a committed exclusion's window: an episode the
exclusion file forgets fails here instead of being scored as a false positive.

Needs `just up` and the bronze business KPIs and labels (`normalize_bank`), and the
environment of `infra-local/.env` (`just test-integration` loads it). Reads only, one day at
a time.
"""

import pytest
from replayer_stack import checked_config

from scoring.day_roles import DAY_ROLES
from scoring.episode_cases import APP_ROWS, DAY_MARGIN, episodes_of, read_rows
from scoring.exclusions import exclusions_path, read_exclusions
from scoring.labels import read_dataset_incidents
from scoring.user_episodes import covered
from storage.paths import partition_bounds, partition_timezone
from storage.s3_client import S3Client

pytestmark = pytest.mark.integration


def test_every_episode_of_the_ten_days_is_labelled_or_excluded():
    s3 = S3Client.from_config(checked_config())
    days = sorted(DAY_ROLES)
    incidents = read_dataset_incidents(s3, days)
    windows = [(i.window_start, i.window_end) for i in incidents]
    windows += [(e.window_start, e.window_end) for e in read_exclusions(exclusions_path())]
    found, uncovered = 0, []
    for day in days:
        start, end = partition_bounds(day)
        app = read_rows(s3, APP_ROWS, (start - DAY_MARGIN, end + DAY_MARGIN))
        for episode in episodes_of(app):
            found += 1
            span = (episode.start, episode.end)
            if covered(span, windows) != episode.end - episode.start:
                local = [moment.astimezone(partition_timezone()) for moment in span]
                uncovered.append(f"{episode.rule} {local[0]} to {local[1]}")

    assert found > 0  # the check is not vacuous
    assert uncovered == [], "Episodes neither labelled nor excluded:\n" + "\n".join(uncovered)
