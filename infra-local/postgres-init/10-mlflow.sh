#!/bin/sh
# MLflow gets its own role and database, so its tables never share a schema with the
# application's migrations.
#
# No `set -e` here: the entrypoint SOURCES a non-executable script, and shell options set
# in it would leak into the entrypoint. ON_ERROR_STOP makes psql fail instead.
# The password travels as a psql variable, quoted by psql, never spliced into the SQL text.
psql --set ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \
    --set mlflow_password="$MLFLOW_DB_PASSWORD" <<'SQL'
CREATE ROLE mlflow LOGIN PASSWORD :'mlflow_password';
CREATE DATABASE mlflow OWNER mlflow;
SQL
