-- replay_run_status_scoring
--
-- A service writes a run while its finished_at is null, and the replayer sets finished_at
-- only after the score: a detector restarted between the replayer's read of a run's
-- detection rows and that update reads the run again from its start and writes its rows
-- again, and the run ends `done` with rows that are not the ones it was scored on
-- (.claude/decisions/architecture.md, 2026-12-01). The status `scoring`, between `published`
-- and `done`, marks the read: a service writes a run only while it is `started` or
-- `published`. finished_at stays null at `scoring`: the run has not ended.
--
-- The constraint keeps the name Postgres gave the inline CHECK of 000001,
-- replay_run_status_check. The status column gets its meaning as a comment, where a reader
-- of the table finds it.
--
-- Locks, held until COMMIT: ACCESS EXCLUSIVE on replay_run, and one scan of its rows to
-- validate the new CHECK. replay_run is a registry of a few rows, so the hold is short.

BEGIN;

ALTER TABLE replay_run DROP CONSTRAINT replay_run_status_check;

ALTER TABLE replay_run
    ADD CONSTRAINT replay_run_status_check
    CHECK (status IN ('started', 'published', 'scoring', 'done', 'failed'));

COMMENT ON COLUMN replay_run.status IS
    'started, then published; a scored run then scoring (its rows are being read) and done; '
    'failed from any of them. A service writes the run only while it is started or published. '
    'finished_at is set at done and at failed only.';

COMMIT;
