import pytest

from config import get_config
from storage.locks import LockHeldError, step_lock


@pytest.fixture(autouse=True)
def lock_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("SHELKYR_PIPELINE_LOCK_DIR", str(tmp_path / "locks"))
    get_config.cache_clear()
    yield tmp_path / "locks"
    get_config.cache_clear()


def test_step_lock_when_free_runs_body_and_can_be_taken_again():
    with step_lock("step", "2026-03-01"):
        pass
    with step_lock("step", "2026-03-01"):
        pass


def test_step_lock_when_same_step_and_partition_held_fails_fast():
    with step_lock("step", "2026-03-01"):
        with pytest.raises(LockHeldError, match="already running on partition '2026-03-01'"):
            with step_lock("step", "2026-03-01"):
                pytest.fail("the body of an overlapping run must not start")


def test_step_lock_on_other_partition_or_step_is_independent():
    with step_lock("step", "2026-03-01"):
        with step_lock("step", "2026-03-02"), step_lock("other", "2026-03-01"):
            pass


def test_step_lock_after_body_raised_is_released():
    with pytest.raises(RuntimeError):
        with step_lock("step", "2026-03-01"):
            raise RuntimeError("crash")

    with step_lock("step", "2026-03-01"):
        pass
