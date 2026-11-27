"""One lock per (step, partition), so a scheduled run and a manual re-run cannot overlap."""

import fcntl
from collections.abc import Generator
from contextlib import contextmanager

from config import get_config
from utils.logging import get_logger

logger = get_logger(__name__)


class LockHeldError(RuntimeError):
    """Another run holds the lock for this step and partition."""


@contextmanager
def step_lock(step: str, partition: str) -> Generator[None]:
    """Hold the lock for the body; raise `LockHeldError` at once if it is already held.

    Limit: an advisory `flock` on a local file, so it only excludes runs on the same host.
    """
    lock_dir = get_config().lock_dir
    lock_dir.mkdir(parents=True, exist_ok=True)
    path = lock_dir / f"{step}__{partition}.lock"
    with path.open("w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise LockHeldError(
                f"Step '{step}' is already running on partition '{partition}' (lock {path})"
            ) from error
        logger.info("Lock taken: %s", path.name)
        # The kernel releases the flock when the handle closes, including on a crash.
        yield
