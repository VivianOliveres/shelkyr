-- replay_run_window_comments
--
-- Migration 000001 describes the window of a replay run as event time in a source comment.
-- Since bronze carries an availability time (.claude/decisions/storage-layout.md,
-- 2026-11-27), a window selects on available time. The comments are stored on the columns,
-- where a reader of the table finds them.

BEGIN;

COMMENT ON COLUMN replay_run.window_start IS
    'Start of the replayed window, included, in available time (UTC).';
COMMENT ON COLUMN replay_run.window_end IS
    'End of the replayed window, excluded, in available time (UTC).';

COMMIT;
