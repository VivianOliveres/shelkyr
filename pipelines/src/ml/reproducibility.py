"""Seeds and run provenance: what makes a logged number traceable to code and data."""

import hashlib
import random
import subprocess
from pathlib import Path

from utils.logging import get_logger

logger = get_logger(__name__)

_PIPELINES_DIR = Path(__file__).resolve().parents[2]
_HASH_CHUNK_BYTES = 1 << 20


def set_seeds(seed: int) -> None:
    """Seed random, numpy, torch and torch.cuda. Call before any data loading or model init."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Documented as a silent no-op without CUDA, so no availability check is needed.
    torch.cuda.manual_seed_all(seed)


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file's content, read in chunks. Usable as a dataset content hash."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _git(repo_dir: Path, *args: str) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_dir), *args], capture_output=True, text=True, check=True
        )
    except (subprocess.CalledProcessError, FileNotFoundError) as error:
        raise RuntimeError(
            f"Cannot read git state of {repo_dir} (git {' '.join(args)}): a run without a "
            "commit cannot be reproduced. Run from inside the repository."
        ) from error
    return result.stdout.strip()


def log_run_provenance(
    dataset_version: str,
    *,
    repo_dir: str | Path | None = None,
    lockfile: str | Path | None = None,
) -> dict[str, str]:
    """Log to the active MLflow run what is needed to rebuild it, and return it.

    Params logged: `git_sha`, `git_dirty` (uncommitted or untracked files: the SHA alone
    does not describe the code that ran), `lockfile_sha256` (default `uv.lock` of this
    project) and `dataset_version` (a version name or a content hash, e.g. `file_sha256`).
    Raises outside a git repository or without a lockfile: no silent "unknown".
    """
    import mlflow

    repo = Path(repo_dir) if repo_dir is not None else _PIPELINES_DIR
    lock_path = Path(lockfile) if lockfile is not None else _PIPELINES_DIR / "uv.lock"
    if not dataset_version:
        raise ValueError("dataset_version is empty: pass a version name or a content hash.")
    provenance = {
        "git_sha": _git(repo, "rev-parse", "HEAD"),
        "git_dirty": str(bool(_git(repo, "status", "--porcelain"))).lower(),
        "lockfile_sha256": file_sha256(lock_path),
        "dataset_version": dataset_version,
    }
    if provenance["git_dirty"] == "true":
        logger.warning("ANOMALY: run logged from a dirty tree at %s", provenance["git_sha"])
    mlflow.log_params(provenance)
    return provenance
