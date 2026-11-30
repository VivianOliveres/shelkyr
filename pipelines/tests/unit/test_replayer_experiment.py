import hashlib
import json
from pathlib import Path

import pytest
from replayer_bronze import REPO

from replayer.experiment import ExperimentFileError, load_experiment

CONFIG = """
# The skeleton detector.
[detector]
algorithm = "skeleton"
window_minutes = 5
"""


def write(directory: Path, name: str, text: str) -> Path:
    path = directory / f"{name}.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_load_experiment_takes_its_name_from_the_file_stem(tmp_path):
    experiment = load_experiment(write(tmp_path, "skeleton", CONFIG))

    assert experiment.name == "skeleton"
    assert experiment.config == {
        "name": "skeleton",
        "detector": {"algorithm": "skeleton", "window_minutes": 5},
    }


def test_load_experiment_id_is_the_sha256_prefix_of_the_canonical_json(tmp_path):
    experiment = load_experiment(write(tmp_path, "skeleton", CONFIG))

    canonical = '{"detector":{"algorithm":"skeleton","window_minutes":5},"name":"skeleton"}'
    assert experiment.config_json == canonical
    assert experiment.experiment_id == hashlib.sha256(canonical.encode()).hexdigest()[:16]


def test_load_experiment_with_comments_and_layout_changed_keeps_the_id(tmp_path):
    first = load_experiment(write(tmp_path, "skeleton", CONFIG))
    reformatted = '[detector]\nwindow_minutes=5   # minutes\nalgorithm="skeleton"\n'
    second = load_experiment(write(tmp_path, "skeleton", reformatted))

    assert second.experiment_id == first.experiment_id


def test_load_experiment_with_a_value_changed_changes_the_id(tmp_path):
    first = load_experiment(write(tmp_path, "skeleton", CONFIG))
    second = load_experiment(write(tmp_path, "skeleton", CONFIG.replace("5", "6")))

    assert second.experiment_id != first.experiment_id


def test_load_experiment_with_the_same_content_under_another_name_changes_the_id(tmp_path):
    first = load_experiment(write(tmp_path, "skeleton", CONFIG))
    second = load_experiment(write(tmp_path, "skeleton-copy", CONFIG))

    assert second.experiment_id != first.experiment_id


def test_load_experiment_with_unicode_keeps_it_in_the_canonical_json(tmp_path):
    experiment = load_experiment(write(tmp_path, "skeleton", 'note = "délai"\n'))

    assert json.loads(experiment.config_json) == {"name": "skeleton", "note": "délai"}
    assert "délai" in experiment.config_json


def test_load_experiment_with_a_name_key_is_refused(tmp_path):
    with pytest.raises(ExperimentFileError, match="file name"):
        load_experiment(write(tmp_path, "skeleton", 'name = "other"\n'))


def test_load_experiment_with_invalid_toml_names_the_file(tmp_path):
    path = write(tmp_path, "broken", "[detector\n")

    with pytest.raises(ExperimentFileError, match="broken.toml"):
        load_experiment(path)


WHY = (
    "An experiment holds no window, scenario or instant: its whole configuration reaches the "
    "services in the start-of-replay message, and a scenario's bounds come from the labels. "
    "Give the window to the replayer (--scenario, or --start and --end)"
)


@pytest.mark.parametrize("key", ["scenario", "window", "window_start", "window_end", "Window"])
def test_load_experiment_with_a_window_key_is_refused_naming_file_path_and_why(tmp_path, key):
    path = write(tmp_path, "leaky", f'[detector]\nalgorithm = "skeleton"\n{key} = 5\n')

    with pytest.raises(ExperimentFileError) as refused:
        load_experiment(path)

    assert str(refused.value) == (
        f"Experiment file {path}: key 'detector.{key}' names a replay window or scenario. {WHY}"
    )


def test_load_experiment_with_a_window_key_at_the_top_level_names_it(tmp_path):
    with pytest.raises(ExperimentFileError, match=r": key 'scenario' names a replay window"):
        load_experiment(write(tmp_path, "leaky", 'scenario = "2021-03-04-02"\n'))


def test_load_experiment_with_a_window_key_deep_in_an_array_of_tables_names_its_path(tmp_path):
    text = '[[detector.stages]]\nalgorithm = "a"\n[[detector.stages]]\n[detector.stages.fit]\n'
    text += "window_end = 2\n"

    with pytest.raises(ExperimentFileError, match=r"key 'detector\.stages\[1\]\.fit\.window_end'"):
        load_experiment(write(tmp_path, "leaky", text))


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        ("2021-03-04", "'detector.since' is a TOML date (2021-03-04)"),
        (
            "2021-03-04T10:00:00+08:00",
            "'detector.since' is a TOML datetime (2021-03-04 10:00:00+08:00)",
        ),
        ("2021-03-04T10:00:00", "'detector.since' is a TOML datetime (2021-03-04 10:00:00)"),
        ("10:00:00", "'detector.since' is a TOML time (10:00:00)"),
    ],
)
def test_load_experiment_with_an_instant_value_is_refused_naming_its_path(tmp_path, value, shown):
    path = write(tmp_path, "dated", f"[detector]\nsince = {value}\n")

    with pytest.raises(ExperimentFileError) as refused:
        load_experiment(path)

    assert str(refused.value) == f"Experiment file {path}: {shown}. {WHY}"


def test_load_experiment_with_an_instant_in_a_list_names_its_index(tmp_path):
    with pytest.raises(ExperimentFileError, match=r"'detector\.days\[1\]' is a TOML date"):
        load_experiment(write(tmp_path, "dated", "[detector]\ndays = [1, 2021-03-04]\n"))


def test_load_experiment_with_several_window_entries_names_each(tmp_path):
    with pytest.raises(ExperimentFileError) as refused:
        load_experiment(write(tmp_path, "leaky", "window = 2021-03-04\n"))

    assert "key 'window' names a replay window or scenario; 'window' is a TOML date" in str(
        refused.value
    )


def test_load_experiment_with_a_key_only_containing_window_is_accepted(tmp_path):
    experiment = load_experiment(write(tmp_path, "sized", "[detector]\nwindow_minutes = 5\n"))

    assert experiment.config["detector"] == {"window_minutes": 5}


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_load_experiment_with_a_value_json_cannot_hold_is_refused(tmp_path, value):
    with pytest.raises(ExperimentFileError, match="JSON"):
        load_experiment(write(tmp_path, "skeleton", f"[detector]\nthreshold = {value}\n"))


def test_load_experiment_with_missing_file_names_it(tmp_path):
    with pytest.raises(ExperimentFileError, match="absent.toml"):
        load_experiment(tmp_path / "absent.toml")


def test_load_experiment_with_another_suffix_is_refused(tmp_path):
    path = tmp_path / "skeleton.json"
    path.write_text("{}")

    with pytest.raises(ExperimentFileError, match=r"\.toml"):
        load_experiment(path)


def test_the_skeleton_experiment_of_the_repository_loads():
    experiment = load_experiment(REPO / "experiments" / "skeleton.toml")

    assert experiment.config["detector"]["algorithm"] == "skeleton"


# The ids of the committed experiments: a change to the loader that moves one makes every
# replay run recorded under it unfindable.
COMMITTED_IDS = {"skeleton": "bedd6a91aa47e0e2", "publish-only": "74224da3db1bc032"}


@pytest.mark.parametrize(("name", "experiment_id"), COMMITTED_IDS.items())
def test_the_committed_experiments_keep_their_ids(name, experiment_id):
    assert load_experiment(REPO / "experiments" / f"{name}.toml").experiment_id == experiment_id


def test_every_experiment_of_the_repository_loads():
    paths = sorted((REPO / "experiments").glob("*.toml"))

    assert paths
    assert all(load_experiment(path).name == path.stem for path in paths)
