#!/usr/bin/env bash
# Schema migrations through golang-migrate, run from a pinned, disposable container.
# The connection comes from SHELKYR_DATABASE_URL in the environment and is never printed.
#
#   set -a; . infra-local/.env; set +a
#   infra-local/migrate.sh status | up [N] | down N | create <name> | version | force <V>

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly MIGRATIONS_DIR="${SCRIPT_DIR}/migrations"
readonly MIGRATE_IMAGE="migrate/migrate:v4.17.0"

die() {
    printf 'migrate.sh: %s\n' "$1" >&2
    exit 1
}

usage() {
    cat <<'EOF'
Usage: migrate.sh <command> [arg]

  status          current version, then the migration files on disk
  version         current version only
  up [N]          apply all pending migrations, or the next N
  down N          roll back the last N migrations (N is required)
  create <name>   scaffold the next NNNNNN_<name>.up.sql / .down.sql pair
  force <V>       mark version V as applied and clean, WITHOUT running anything:
                  recovery from a failed ("dirty") migration only

SHELKYR_DATABASE_URL must be set, e.g.:  set -a; . infra-local/.env; set +a
EOF
}

require_number() {
    [[ "${1:-}" =~ ^[0-9]+$ ]] || die "$2 (got '${1:-}')"
}

# --network host: SHELKYR_DATABASE_URL names the host's loopback, where Postgres is published.
run_migrate() {
    [[ -n "${SHELKYR_DATABASE_URL:-}" ]] || die "SHELKYR_DATABASE_URL is not set. Load infra-local/.env first."
    docker run --rm --network host \
        --volume "${MIGRATIONS_DIR}:/migrations:ro" \
        "${MIGRATE_IMAGE}" \
        -path=/migrations -database "${SHELKYR_DATABASE_URL}" "$@"
}

next_version() {
    local last
    last="$(find "${MIGRATIONS_DIR}" -maxdepth 1 -name '[0-9]*.sql' -printf '%f\n' \
        | sed -E 's/^([0-9]+).*/\1/' | sort -n | tail -n 1)"
    # 10#: a leading zero would otherwise make bash read the number as octal.
    printf '%06d' "$((10#${last:-0} + 1))"
}

create_migration() {
    local name="${1:-}"
    [[ "${name}" =~ ^[a-z0-9_]+$ ]] || die "name must be snake_case [a-z0-9_]+ (got '${name}')"
    local base
    base="${MIGRATIONS_DIR}/$(next_version)_${name}"
    printf -- '-- %s\n\nBEGIN;\n\n\nCOMMIT;\n' "${name}" >"${base}.up.sql"
    printf -- '-- Reverts %s\n\nBEGIN;\n\n\nCOMMIT;\n' "${name}" >"${base}.down.sql"
    printf 'Created:\n  %s\n  %s\n' "${base}.up.sql" "${base}.down.sql"
}

show_status() {
    echo "Current version:"
    # golang-migrate exits non-zero on a database with no migration applied yet.
    run_migrate version || echo "  (none applied, or the database is unreachable: see above)"
    echo "Migrations on disk:"
    find "${MIGRATIONS_DIR}" -maxdepth 1 -name '*.up.sql' -printf '  %f\n' | sort
}

main() {
    local command="${1:-help}"
    shift || true
    case "${command}" in
        status) show_status ;;
        version) run_migrate version ;;
        up)
            [[ $# -eq 0 ]] || require_number "$1" "up takes an optional count"
            run_migrate up "$@"
            ;;
        down)
            # Without a count golang-migrate rolls back EVERYTHING.
            require_number "${1:-}" "down needs an explicit count, e.g. 'down 1'"
            run_migrate down "$1"
            ;;
        create) create_migration "${1:-}" ;;
        force)
            require_number "${1:-}" "force needs a version number"
            run_migrate force "$1"
            ;;
        help | -h | --help) usage ;;
        *)
            usage >&2
            die "unknown command '${command}'"
            ;;
    esac
}

main "$@"
