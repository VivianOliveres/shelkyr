-- Reverts replay_run_window_comments

BEGIN;

COMMENT ON COLUMN replay_run.window_start IS NULL;
COMMENT ON COLUMN replay_run.window_end IS NULL;

COMMIT;
