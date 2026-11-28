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


def test_load_experiment_with_a_date_value_is_refused(tmp_path):
    with pytest.raises(ExperimentFileError, match="JSON"):
        load_experiment(write(tmp_path, "dated", "since = 2021-03-04\n"))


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
