-- detection_experiment_of_replay_run
--
-- Migration 000003 repeats the experiment id on detection although replay_run gives it
-- (.claude/decisions/architecture.md, 2026-11-26), and nothing held the two equal: a writer
-- could file a detection under another experiment than its replay run's, and an aggregate by
-- experiment would count it there. A composite foreign key to replay_run makes that row
-- impossible.
--
-- The composite key needs a unique constraint on exactly its referenced columns, so
-- replay_run gets one, although its primary key already makes the pair unique.
--
-- The single-column key to replay_run is dropped: both columns are NOT NULL, so the
-- composite key checks every row, finds a replay_run row with that replay_run_id, and blocks
-- the same deletes and updates (both NO ACTION). The key to experiment is kept: it is only
-- implied through replay_run_experiment_id_fkey, a constraint of another table, and costs one
-- primary-key lookup per insert.
--
-- Locks, held until COMMIT: ACCESS EXCLUSIVE on replay_run (the unique index build and the
-- removal of the dropped key's triggers) and on detection. replay_run is a registry of a few
-- rows and detection was empty when this was written, so the hold is short. The new key's
-- lookups from replay_run use detection_pkey, whose leading column is replay_run_id: no new
-- index.

BEGIN;

ALTER TABLE replay_run
    ADD CONSTRAINT replay_run_replay_run_id_experiment_id_key
    UNIQUE (replay_run_id, experiment_id);

ALTER TABLE detection
    ADD CONSTRAINT detection_replay_run_id_experiment_id_fkey
    FOREIGN KEY (replay_run_id, experiment_id)
    REFERENCES replay_run (replay_run_id, experiment_id);

ALTER TABLE detection
    DROP CONSTRAINT detection_replay_run_id_fkey;

COMMENT ON COLUMN detection.experiment_id IS
    'The experiment of the replay run, repeated from replay_run for queries by hand; '
    'the foreign key detection_replay_run_id_experiment_id_fkey holds it equal.';

COMMIT;
