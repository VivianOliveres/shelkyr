-- experiment_and_replay_run
--
-- The two registry tables every run-scoped table will reference
-- (.claude/decisions/architecture.md, 2026-11-26). Times are event or wall instants in UTC.

BEGIN;

-- One configuration under test. The id is derived from a hash of the configuration, so the
-- same id is always the same configuration.
CREATE TABLE experiment (
    experiment_id text PRIMARY KEY,
    name          text NOT NULL,
    config        jsonb NOT NULL,
    created_at    timestamptz NOT NULL DEFAULT now()
);

-- One execution of an experiment on one time window. The id is the MLflow run id.
CREATE TABLE replay_run (
    replay_run_id   text PRIMARY KEY,
    experiment_id   text NOT NULL REFERENCES experiment (experiment_id),
    -- The replayed window, in event time: [window_start, window_end).
    window_start    timestamptz NOT NULL,
    window_end      timestamptz NOT NULL,
    status          text NOT NULL DEFAULT 'started'
        CHECK (status IN ('started', 'published', 'done', 'failed')),
    -- Build version reported by each service on its status endpoint: {"<service>": "<version>"}.
    service_versions jsonb NOT NULL DEFAULT '{}'::jsonb,
    started_at      timestamptz NOT NULL DEFAULT now(),
    finished_at     timestamptz,
    CHECK (window_end > window_start)
);

-- "All the replay runs of one experiment" is the query that aggregates a result.
CREATE INDEX replay_run_experiment_id_idx ON replay_run (experiment_id);

COMMIT;
