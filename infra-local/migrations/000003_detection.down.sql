-- Reverts detection
--
-- Drops the table with its rows: run against a database whose detections matter, this is a
-- destructive operation (.claude/rules/lang/sql-migrations.md) and is handed to the owner.

BEGIN;

DROP TABLE detection;

COMMIT;
