-- Reverts experiment_and_replay_run

BEGIN;

DROP TABLE replay_run;
DROP TABLE experiment;

COMMIT;
