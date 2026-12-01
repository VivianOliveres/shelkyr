---
paths:
  - "**/*.rs"
  - "**/Cargo.toml"
  - "**/clippy.toml"
---

# Rust

The online detector, `service-anomaly-detector`, is Rust, with its own small HTTP API.
Python trains, benchmarks and runs the replayer (the test bench), and never serves; the
language of `service-explainer` is open (`.claude/decisions/architecture.md`). Another language only when a critical
library has no Rust equivalent, and that is the owner's decision. Default stack: `tokio`,
`axum`, `sqlx` (Postgres), `reqwest`, `rdkafka` with Avro, `serde`, `tracing` (JSON),
`prometheus`.

## Time is the event's, never the machine's

A replayed day runs faster or slower than real time, so the wall clock means nothing to the
logic.

- Windows, timeouts on missing data, ordering and detection times are computed from event
  timestamps (UTC). `SystemTime::now()` and `Instant::now()` are for logs, metrics of the
  service itself and I/O timeouts only.
- The clock is a value passed in (the latest event time seen, or a trait), so a test drives
  it. A function that reads the wall clock for logic cannot be replayed.
- A service is deterministic for a given input stream: no iteration over a `HashMap` where
  order reaches the output, a defined order for events with equal timestamps, a seeded
  generator when randomness is needed.
- A service handles the replay protocol of the `replay` skill: every message carries a
  replay run id, the end-of-replay marker closes a run, and the status endpoint reports a
  run as done only once that marker has been processed.

## A model crosses the language boundary with a parity test

Python fits a model; a Rust service scores with it. The feature computation then exists
twice, which is the one duplication this project accepts, so it is pinned:

- The training run exports, beside the model artifact, a manifest (feature names in order,
  window lengths, units, model version) and a **parity fixture**: input events and the
  feature vectors and scores Python computed for them.
- The Rust crate has a test that reads the fixture and reproduces features and scores
  within a stated tolerance. A model without a passing parity test is not served.
- The service checks the manifest at load time and refuses to start on a mismatch.
- Thresholds and model versions come from the one configuration the backtest also reads,
  never from a constant in the crate.

## Lints hold the prohibitions

Every crate carries this configuration; clippy runs in pre-commit with `-D warnings`.

```toml
# Cargo.toml
[lints.clippy]
unwrap_used = "deny"            # a request or message path never panics
expect_used = "deny"
await_holding_lock = "deny"     # no lock guard held across an .await
too_many_lines = "warn"

# clippy.toml
allow-unwrap-in-tests = true
allow-expect-in-tests = true
too-many-lines-threshold = 30
too-many-arguments-threshold = 4
excessive-nesting-threshold = 3
```

`main()` start-up may `#[allow(clippy::expect_used)]` where a crash is the right outcome.

## Every service

- Configuration is parsed once at start-up from the environment into a typed struct. A
  missing variable fails the start, naming the variable and never its value. Every variable
  is named `SHELKYR_*` and none has a default endpoint: the shell of this machine exports
  another project's `DATABASE_URL` and `POSTGRES_*`.
- One `reqwest::Client` and one `PgPool`, created at start-up and shared. **Every outbound
  call and the pool acquisition have a timeout** (`Client::builder().timeout`,
  `PgPoolOptions::acquire_timeout`): the defaults wait forever or too long.
- **Graceful shutdown on SIGTERM**: stop accepting, drain in-flight work, then exit
  (`axum::serve(..).with_graceful_shutdown(signal)`; a consumer finishes its message and
  commits).
- Library errors are `thiserror` enums; `anyhow` only at the binary boundary.
- CPU-bound or blocking work goes through `tokio::task::spawn_blocking`. Channels between
  tasks are bounded.
- `#[instrument]` records every argument: `skip` anything sensitive. A struct holding a
  secret does not derive `Debug` (wrap the field in `secrecy::SecretString`).
- **sqlx queries are compile-time checked** (`query!` / `query_as!`), with the `.sqlx`
  directory from `cargo sqlx prepare` committed so the build needs no database, and
  `cargo sqlx prepare --check` in the test recipe. Dynamic SQL uses `QueryBuilder` with
  binds, never `format!`. Multi-statement changes run in a transaction.

## REST (axum)

- `/health` says the process is alive; `/ready` says its dependencies answer (database,
  broker). Orchestration probes `/ready`; they are two routes.
- A request body size limit is set explicitly (`DefaultBodyLimit::max`), not left to the
  default.
- A handler maps an error to a status code and a user-safe message; the internal error is
  logged, not returned.
- A new public endpoint or a change to an API contract is the owner's decision.
- **Handler tests run in-process**: build the `Router` and call it with
  `tower::ServiceExt::oneshot`. No port is opened, no server task spawned.

## Avro over Kafka

- A producer serializes with Avro and registers the schema; the schema file lives next to
  the producing code, and a consumer reads that same file (the replay topic's is the
  replayer's, in `pipelines/src/replayer/`). Evolve it backward-compatibly: an
  incompatible change breaks the downstream sink.
- A topic a service produces to is delivered at-least-once: the handler is idempotent and
  the offset is committed after the work, never before. A redelivered event must not
  produce a second detection.
- The replay topic is the exception, by decision (`.claude/decisions/architecture.md`,
  2026-11-27 and 2026-11-28): one topic with one partition and no key, so the broker's
  order is the order of the stream; it is never deleted, the replayer empties it by
  deleting its records, and offsets only grow. Its consumer assigns the partition by
  hand, commits nothing, and ignores the messages of any replay run but the current one.
- Every message carries its times in UTC; on any other topic the key is the component, so
  one component's events stay ordered within a partition.
- Decide explicitly what one undecodable message does (skip and count, or stop): a `?` on
  decode kills the consumer on the first bad payload.
- A polling collector keeps its poll loop and its produce loop in separate tasks joined by
  a bounded channel.
- Tests use in-process fakes: no real broker and no external API in `cargo test`.

## Database tests

sqlx's test harness gives each test an ephemeral database with every migration applied.
`service-anomaly-detector` calls it through its own `database_test!` macro (`src/store.rs`),
not `#[sqlx::test]`: the macro first refuses a `DATABASE_URL` that is not a Shelkyr
database, and the crate's `.cargo/config.toml` forces that variable to the test cluster
and sqlx's query macros offline, on the committed `.sqlx/` (`just sqlx-prepare` rewrites it
after a query or a migration changes, and needs `sqlx-cli` at the version of `sqlx` in
`Cargo.lock`). The harness needs a bootstrapped cluster, or every database test fails and
reads as "the suite is broken":

- roles and databases that migrations name (`GRANT ... TO app`) must exist first;
- a grant on a cluster-shared object makes parallel ephemeral databases race
  (`tuple concurrently updated`): then `--test-threads=1` is required.

```bash
# The single copy of the bootstrap. Image major = the compose `postgres` service.
docker run -d --name shelkyr-postgres-test -e POSTGRES_PASSWORD=test -p 127.0.0.1:25433:5432 postgres:17.12
docker exec shelkyr-postgres-test psql -U postgres -c "CREATE ROLE app LOGIN PASSWORD 'app';"
docker exec shelkyr-postgres-test psql -U postgres -c "CREATE DATABASE app;"
# On the command, never exported and never inherited: a DATABASE_URL found in the shell is not Shelkyr's.
DATABASE_URL="postgres://postgres:test@localhost:25433/postgres" cargo test -- --test-threads=1
```

The cluster is shared by every `cargo test` on the machine: `scripts/cargo-each.sh` and
`scripts/mutate-diff.sh` take one lock around it, so pre-commit, `just test-rust` and
`just mutate` wait for each other. A bare `cargo test` does not take it.
