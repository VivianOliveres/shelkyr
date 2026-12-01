-- Reverts replay_run_status_scoring
--
-- Restores the CHECK of 000001 under the same name and removes the column comment. A row at
-- `scoring` is not rewritten: neither `published` nor `failed` would be true of it (it may
-- be scored a moment later, or its replay may have died while scoring). While one exists the
-- migration raises, naming the runs, and changes nothing. Let its replay end, or end the run
-- by hand (run state: a hand-back), then roll back again. golang-migrate leaves the database
-- dirty at version 5 after the failure: `just migrate force 5` marks it clean, since nothing
-- was changed.
--
-- Locks, held until COMMIT: ACCESS EXCLUSIVE on replay_run from the first statement, so no
-- run can become `scoring` between the check and the new CHECK's validation.

BEGIN;

LOCK TABLE replay_run IN ACCESS EXCLUSIVE MODE;

DO $$
DECLARE
    scoring_runs text;
BEGIN
    SELECT string_agg(replay_run_id, ', ' ORDER BY replay_run_id) INTO scoring_runs
    FROM replay_run WHERE status = 'scoring';
    IF scoring_runs IS NOT NULL THEN
        RAISE EXCEPTION 'replay_run rows at status scoring: %. Expected none: the CHECK of '
            '000001 does not accept it. End those runs first; nothing was changed', scoring_runs;
    END IF;
END
$$;

ALTER TABLE replay_run DROP CONSTRAINT replay_run_status_check;

ALTER TABLE replay_run
    ADD CONSTRAINT replay_run_status_check
    CHECK (status IN ('started', 'published', 'done', 'failed'));

COMMENT ON COLUMN replay_run.status IS NULL;

COMMIT;
