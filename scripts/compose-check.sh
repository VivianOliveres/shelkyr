#!/usr/bin/env bash
# Validate the compose file with every profile enabled, then run the compose lint on it.
# .env.example supplies the variable names, so no real secret is needed.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
compose=(docker compose -f infra-local/docker-compose.yml --env-file infra-local/.env.example --profile '*')
"${compose[@]}" config --quiet
"${compose[@]}" config --format json | python3 pipelines/src/devtools/compose_lint.py
