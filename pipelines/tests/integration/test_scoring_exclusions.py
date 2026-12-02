"""Every user-facing episode the two rules of `scoring.user_episodes` find on the ten days lies
inside an incident's detection window or a committed exclusion's window: an episode the
exclusion file forgets fails here instead of being scored as a false positive. And every
scenario of the committed catalogue can be scored against the committed exclusions, its
normal period empty or not.

Needs `just up` and the bronze business KPIs and labels (`normalize_bank`), and the
environment of `infra-local/.env` (`just test-integration` loads it). Reads only, one day at
a time.
"""

import pytest
from replayer_stack import checked_config

from scoring.catalogue import catalogue_path, read_catalogue
from scoring.day_roles import DAY_ROLES
from scoring.detection import score_detections
from scoring.episode_cases import APP_ROWS, DAY_MARGIN, episodes_of, read_rows
from scoring.exclusions import exclusions_path, read_exclusions
from scoring.labels import read_dataset_incidents
from scoring.replay_run import read_scenario_incidents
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


def test_every_scenario_of_the_catalogue_scores_with_the_committed_exclusions():
    s3 = S3Client.from_config(checked_config())
    exclusions = read_exclusions(exclusions_path())
    scenarios = read_catalogue(catalogue_path())
    without_normal = []
    for scenario in scenarios.values():
        incidents = read_scenario_incidents(s3, scenario.window, scenario.expected_incidents)
        score = score_detections(incidents, [], scenario.window, exclusions)
        if "detection.false_positives_per_hour" in score.undefined:
            without_normal.append(scenario.name)

    assert len(scenarios) == 79
    # Incident scenarios inside the 03-09 morning: detection and exclusion windows only.
    assert without_normal == ["2021-03-09-01", "2021-03-09-02", "2021-03-09-03", "2021-03-09-04"]
