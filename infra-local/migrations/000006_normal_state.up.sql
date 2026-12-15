-- normal_state
--
-- The first normal state: what history says is normal, fitted offline on train days and
-- shared by the experiments that name its version (.claude/decisions/architecture.md,
-- 2026-11-26 for the layout, 2026-12-15 for the first kind, the spread of a series). The
-- version is typed; what one algorithm keeps per series is a JSON payload behind fixed key
-- columns, its shape named by payload_kind. A version is immutable once written: the step
-- that fits it refuses an existing version id and writes the version and its rows in one
-- transaction. The column meanings are stored as comments, where a reader of the table finds
-- them.

BEGIN;

CREATE TABLE normal_state_version (
    version_id   text PRIMARY KEY,
    kind         text NOT NULL,
    -- A version fitted on no day is a writer bug: refused here as well.
    days         date[] NOT NULL CHECK (cardinality(days) > 0),
    code_version text NOT NULL,
    created_at   timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE normal_state (
    version_id   text NOT NULL REFERENCES normal_state_version (version_id),
    component    text NOT NULL,
    series       text NOT NULL,
    payload_kind text NOT NULL,
    -- The reader deserializes an object into the struct payload_kind names.
    payload      jsonb NOT NULL CHECK (jsonb_typeof(payload) = 'object'),
    -- Also the one query: every row of one version, read by the detector at the start of a
    -- run. Its leading column serves the foreign key to normal_state_version too, so no
    -- other index.
    PRIMARY KEY (version_id, component, series)
);

COMMENT ON TABLE normal_state_version IS
    'One normal state fitted offline on train days; immutable once written.';
COMMENT ON COLUMN normal_state_version.version_id IS
    'The id an experiment names to use this normal state, chosen when it is fitted.';
COMMENT ON COLUMN normal_state_version.kind IS
    'What was fitted, e.g. series_spread; the rows say the shape of their payload.';
COMMENT ON COLUMN normal_state_version.days IS
    'The dataset days fitted on (UTC+8 day partitions), every one a train day.';
COMMENT ON COLUMN normal_state_version.code_version IS
    'The git commit of the fitting code; suffixed .dirty when the tree had uncommitted changes.';
COMMENT ON COLUMN normal_state_version.created_at IS
    'When the version was written (wall clock, UTC).';

COMMENT ON TABLE normal_state IS
    'What one normal state version holds for one series of one component.';
COMMENT ON COLUMN normal_state.version_id IS
    'The normal state version the row belongs to.';
COMMENT ON COLUMN normal_state.component IS
    'The component (cmdb_id) of the series, as in the replay message.';
COMMENT ON COLUMN normal_state.series IS
    'The series of the component, as the detector keys it (kpi_name for a container metric).';
COMMENT ON COLUMN normal_state.payload_kind IS
    'The shape and version of payload, e.g. series_spread.v1; one struct per kind in the reader.';
COMMENT ON COLUMN normal_state.payload IS
    'The fitted values of the series as a JSON object of the shape payload_kind names.';

COMMIT;
