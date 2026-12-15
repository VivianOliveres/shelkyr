-- Reverts normal_state
--
-- Drops both tables with their rows: run against a database whose normal state versions
-- matter (an experiment names one), this is a destructive operation
-- (.claude/rules/lang/sql-migrations.md) and is handed to the owner. The rows first, then
-- the versions they refer to.

BEGIN;

DROP TABLE normal_state;
DROP TABLE normal_state_version;

COMMIT;
