-- Reverts detection_experiment_of_replay_run
--
-- Restores the state of 000003: the single-column key to replay_run under its original name,
-- no composite key, no unique pair on replay_run, the original column comment. No row is
-- dropped. The single-column key is added before the composite one is dropped, so detection
-- is never without a key to replay_run inside the transaction.

BEGIN;

ALTER TABLE detection
    ADD CONSTRAINT detection_replay_run_id_fkey
    FOREIGN KEY (replay_run_id) REFERENCES replay_run (replay_run_id);

ALTER TABLE detection
    DROP CONSTRAINT detection_replay_run_id_experiment_id_fkey;

ALTER TABLE replay_run
    DROP CONSTRAINT replay_run_replay_run_id_experiment_id_key;

COMMENT ON COLUMN detection.experiment_id IS
    'The experiment of the replay run, repeated from replay_run for queries by hand.';

COMMIT;
