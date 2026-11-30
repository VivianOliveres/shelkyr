-- detection
--
-- The detections of a replay run: the contract between the detector, which writes them, and
-- the scoring, which reads them (.claude/decisions/architecture.md, 2026-11-26: typed for
-- shared outputs, the per-algorithm part as JSON evidence). The column meanings are stored
-- as comments on the table, where a reader of the table finds them.

BEGIN;

CREATE TABLE detection (
    replay_run_id text NOT NULL REFERENCES replay_run (replay_run_id),
    -- A negative value can only come from a writer bug; refusing it keeps the order total
    -- from 0.
    sequence      bigint NOT NULL CHECK (sequence >= 0),
    -- Also given by replay_run: repeated because the owner asked for it, for queries by
    -- hand (same decision entry).
    experiment_id text NOT NULL REFERENCES experiment (experiment_id),
    stage         text NOT NULL,
    detected_at   timestamptz NOT NULL,
    component     text,
    score         double precision,
    evidence      jsonb NOT NULL DEFAULT '{}'::jsonb,
    -- Also the scoring's only query: every row of one replay run, ordered by sequence. Its
    -- leading column serves the foreign key to replay_run as well, so no other index.
    PRIMARY KEY (replay_run_id, sequence)
);

COMMENT ON TABLE detection IS
    'One detection emitted by the detector during a replay run.';
COMMENT ON COLUMN detection.replay_run_id IS
    'The replay run the detection was emitted in.';
COMMENT ON COLUMN detection.sequence IS
    'Order of emission within the replay run, from 0.';
COMMENT ON COLUMN detection.experiment_id IS
    'The experiment of the replay run, repeated from replay_run for queries by hand.';
COMMENT ON COLUMN detection.stage IS
    'The algorithm of the experiment''s architecture that emitted the detection.';
COMMENT ON COLUMN detection.detected_at IS
    'The replay clock when the detector decided: an available time (UTC), never the wall clock.';
COMMENT ON COLUMN detection.component IS
    'The component (cmdb_id) the detection names; NULL for a system-level detection.';
COMMENT ON COLUMN detection.score IS
    'Score on the emitting algorithm''s own scale, not comparable across stages; may be NULL.';
COMMENT ON COLUMN detection.evidence IS
    'Algorithm-specific evidence (anomalies, series, values) as a JSON object.';

COMMIT;
