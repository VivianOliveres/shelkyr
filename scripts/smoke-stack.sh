#!/usr/bin/env bash
# Smoke test of the local stack: every login works, a wrong one is refused, and the stack
# is isolated (its own container prefix and port range). Run it through `just smoke`, which
# loads infra-local/.env. Secrets travel by environment and are never printed.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

compose=(docker compose -f infra-local/docker-compose.yml)
# Shelkyr's published ports all sit in this range: a standard port is never ours.
readonly PORT_MIN=20000 PORT_MAX=29999

failures=0
check() {
    local name="$1" output
    shift
    if output="$("$@" 2>&1)"; then
        printf 'ok    %s\n' "${name}"
    else
        printf 'FAIL  %s\n%s\n' "${name}" "${output}" | sed '2,$s/^/        /'
        failures=$((failures + 1))
    fi
}

refused() { ! "$@"; }

required_variables() {
    local name missing=0
    for name in SHELKYR_POSTGRES_DB SHELKYR_POSTGRES_USER SHELKYR_POSTGRES_PASSWORD \
        SHELKYR_MLFLOW_DB_PASSWORD SHELKYR_DATABASE_URL SHELKYR_S3_BUCKET \
        SHELKYR_KAFKA_BOOTSTRAP_SERVERS SHELKYR_SCHEMA_REGISTRY_URL; do
        if [[ -z "${!name:+x}" ]]; then
            echo "${name} is not set"
            missing=1
        fi
    done
    return "${missing}"
}

container_names_prefixed() {
    local project names
    project="$("${compose[@]}" config --format json | jq -r .name)"
    names="$("${compose[@]}" ps --all --format '{{.Name}}')"
    [[ -n "${names}" ]] || { echo "no container: is the stack up?"; return 1; }
    ! grep -v "^${project}-" <<<"${names}"
}

ports_isolated() {
    local published bad=0 address port
    published="$("${compose[@]}" ps --format json | jq -r '.Publishers[]? | select(.PublishedPort > 0) | "\(.URL) \(.PublishedPort)"')"
    [[ -n "${published}" ]] || { echo "no published port: is the stack up?"; return 1; }
    while read -r address port; do
        if [[ "${address}" != "127.0.0.1" ]] || ((port < PORT_MIN || port > PORT_MAX)); then
            echo "${address}:${port} is not a loopback port in ${PORT_MIN}-${PORT_MAX}"
            bad=1
        fi
    done <<<"${published}"
    return "${bad}"
}

# A throwaway container of the postgres service: it reaches the server over the compose
# network, where a password is required (a loopback connection inside the server's own
# container is trusted and would prove nothing).
postgres_login() {
    local user="$1" database="$2" password="$3"
    PGPASSWORD="${password}" "${compose[@]}" run --rm --no-deps -T -e PGPASSWORD -e PGCONNECT_TIMEOUT=5 \
        --entrypoint psql postgres \
        -h postgres -U "${user}" -d "${database}" -Atc 'SELECT current_user'
}

broker_round_trip() {
    local topic="smoke-$$-${RANDOM}" rpk=("${compose[@]}" exec -T redpanda rpk) status=0
    "${rpk[@]}" topic create "${topic}" >/dev/null
    echo "probe" | "${rpk[@]}" topic produce "${topic}" >/dev/null || status=1
    "${rpk[@]}" topic consume "${topic}" --num 1 --offset start --format '%v' | grep -q probe || status=1
    # The topic this function created itself, never another one.
    "${rpk[@]}" topic delete "${topic}" >/dev/null
    return "${status}"
}

host_port_open() {
    local hostport="${1##*//}"
    timeout 3 bash -c "exec 3<>/dev/tcp/${hostport%%:*}/${hostport##*:}"
}

check "environment: required variables are set" required_variables
check "isolation: every container carries the project prefix" container_names_prefixed
check "isolation: every published port is loopback, ${PORT_MIN}-${PORT_MAX}" ports_isolated

check "postgres: application login" \
    postgres_login "${SHELKYR_POSTGRES_USER}" "${SHELKYR_POSTGRES_DB}" "${SHELKYR_POSTGRES_PASSWORD}"
check "postgres: mlflow login on its own database" \
    postgres_login mlflow mlflow "${SHELKYR_MLFLOW_DB_PASSWORD}"
check "postgres: a wrong password is refused" \
    refused postgres_login "${SHELKYR_POSTGRES_USER}" "${SHELKYR_POSTGRES_DB}" "wrong-password"
check "postgres: SHELKYR_DATABASE_URL works from the host" infra-local/migrate.sh version

check "redpanda: produce and consume one message" broker_round_trip
check "redpanda: Kafka listener reachable from the host" \
    host_port_open "${SHELKYR_KAFKA_BOOTSTRAP_SERVERS}"
check "redpanda: schema registry answers" \
    curl -fsS --max-time 5 "${SHELKYR_SCHEMA_REGISTRY_URL}/subjects"

# The object store and MLflow are checked from the host with the pipelines' own configuration.
check "object store and mlflow (pytest, integration)" \
    bash -c 'cd pipelines && uv run pytest tests/integration/test_stack_smoke.py -q'

if ((failures > 0)); then
    printf '\n%d check(s) failed\n' "${failures}"
    exit 1
fi
printf '\nall checks passed\n'
