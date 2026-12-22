---
paths:
  - "infra-local/**"
  - "**/Dockerfile*"
  - "**/docker-compose*.yml"
  - "**/compose*.yml"
  - ".dockerignore"
---

# Docker Compose and local infrastructure

`just compose-check` (pre-commit) runs `docker compose config` on every profile and the
compose lint, which rejects a service with: an image without an exact version tag, no
healthcheck, a published port not bound to `127.0.0.1`, no log rotation, no memory limit.
A one-shot service has `restart: "no"` and a dependant waiting on its completion, or the
label `compose-lint.one-shot: "true"`.

What the lint cannot hold:

- **The stack collides with nothing, by construction**: no `container_name`, no standard
  published port (the ports of `.env.example` are Shelkyr's own range), no bind mount
  outside this repository except two read-only ones, the Bank dataset and the host's Hugging
  Face cache for the `llm` service, the project name a literal, and every interpolated
  variable named `SHELKYR_*` (a shell variable wins over the env file, so an unprefixed name
  can take a value that is not Shelkyr's).

- Reuse the `x-service`, `x-one-shot`, `x-logging` and `x-healthcheck` anchors of the
  compose file: they state the common settings once.
- An optional service goes behind a `profiles:` entry; the default stack stays small.
- Initialisation (a bucket, a role, a topic) is a one-shot service that is idempotent: a
  second run exits 0 and changes nothing. Dependants wait on
  `condition: service_completed_successfully`, and on `service_healthy` for a server.
- No secret literal and no default secret in the compose file: `${SHELKYR_VAR:?}`, with the name
  added to `.env.example`.
- State lives in a named volume. A volume holding data that matters has a backup command
  AND a restore that was run once into a scratch volume: an untested backup is a hope.
- A service runs as a non-root user wherever its image allows. Prefer an image variant
  without a shell: its healthcheck is the server's own probe, and its initialisation runs
  from a separate pinned client image.
- A GPU is reserved explicitly per service (`deploy.resources.reservations.devices`); a
  service that does not need one gets none.
- A client image (`psql`, `pg_dump`) has the server's major version.
- Mount configuration as a directory, not a single file: a file replaced atomically gets a
  new inode and the container keeps the old one. After editing a mounted file, recreate the
  service and verify through its API.

## Dockerfiles

- Multi-stage: a builder on the pinned toolchain image, a slim runtime stage with only the
  binary, running as a non-root user.
- The build context has a `.dockerignore`; a crate that includes files from outside its
  directory uses the repository root as context.

## After any change

Report `docker compose ps` health for the services touched and how the change was verified
(a command and its output). A build that succeeds is not a service that works.
