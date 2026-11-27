import hashlib
import random
import subprocess

import mlflow
import numpy as np
import pytest
import torch

from ml.reproducibility import file_sha256, log_run_provenance, set_seeds


def _draws() -> tuple[float, float, float]:
    return random.random(), float(np.random.rand()), float(torch.rand(1))


def test_set_seeds_with_same_seed_reproduces_random_numpy_and_torch_draws():
    set_seeds(7)
    first = _draws()
    set_seeds(7)

    assert _draws() == first


def test_set_seeds_with_other_seed_changes_every_generator():
    set_seeds(7)
    first = _draws()
    set_seeds(8)

    assert all(a != b for a, b in zip(first, _draws(), strict=True))


def test_file_sha256_matches_hashlib_on_content(tmp_path):
    path = tmp_path / "data.bin"
    path.write_bytes(b"abc" * 1000)

    assert file_sha256(path) == hashlib.sha256(b"abc" * 1000).hexdigest()


def _git(repo, *args):
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.invalid"]
    subprocess.run(["git", "-C", str(repo), *identity, *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    """A one-commit git repository with a lockfile."""
    root = tmp_path / "repo"
    root.mkdir()
    (root / "uv.lock").write_text("locked = 1\n")
    _git(root, "init", "--quiet")
    _git(root, "add", "uv.lock")
    _git(root, "commit", "--quiet", "--no-gpg-sign", "-m", "init")
    return root


@pytest.fixture
def mlflow_run(tmp_path):
    # MLflow 3 refuses the plain-directory store; SQLite is its local backend.
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    with mlflow.start_run() as run:
        yield run


def _logged_params(run) -> dict[str, str]:
    return mlflow.get_run(run.info.run_id).data.params


def test_log_run_provenance_on_clean_tree_logs_sha_lock_hash_and_dataset(repo, mlflow_run):
    provenance = log_run_provenance("dataset-v3", repo_dir=repo, lockfile=repo / "uv.lock")

    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert _logged_params(mlflow_run) == provenance
    assert provenance == {
        "git_sha": head,
        "git_dirty": "false",
        "lockfile_sha256": hashlib.sha256(b"locked = 1\n").hexdigest(),
        "dataset_version": "dataset-v3",
    }


def test_log_run_provenance_with_uncommitted_change_flags_dirty_tree(repo, mlflow_run):
    (repo / "uv.lock").write_text("locked = 2\n")

    log_run_provenance("dataset-v3", repo_dir=repo, lockfile=repo / "uv.lock")

    assert _logged_params(mlflow_run)["git_dirty"] == "true"


def test_log_run_provenance_outside_git_repository_raises(tmp_path, mlflow_run, monkeypatch):
    lockfile = tmp_path / "uv.lock"
    lockfile.write_text("locked = 1\n")
    # Stops git from walking up into a repository that happens to contain tmp_path.
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))

    with pytest.raises(RuntimeError, match="Cannot read git state"):
        log_run_provenance("dataset-v3", repo_dir=tmp_path, lockfile=lockfile)


def test_log_run_provenance_with_empty_dataset_version_raises(repo, mlflow_run):
    with pytest.raises(ValueError, match="dataset_version"):
        log_run_provenance("", repo_dir=repo, lockfile=repo / "uv.lock")


def test_log_run_provenance_with_missing_lockfile_raises(repo, mlflow_run):
    with pytest.raises(FileNotFoundError):
        log_run_provenance("dataset-v3", repo_dir=repo, lockfile=repo / "absent.lock")
