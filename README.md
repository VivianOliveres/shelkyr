# Shelkyr

A proof-of-concept Root Cause Analysis platform built on the
[OpenRCA](https://github.com/microsoft/OpenRCA) Bank dataset, to learn the domain: telemetry,
anomaly detection, root cause analysis and how to evaluate them.

| part | what it does |
|---|---|
| dataset preparation (one shot, **done**) | the dataset is copied by hand to `raw/Bank/`; the step `normalize_bank` (Python) normalises it to `bronze/Bank/` |
| replayer (Python, the orchestrator of a replay) | empties the replay topic, emits one time window of `bronze/Bank/` as a stream in available-time order, waits for the services to finish, scores them against the labels |
| `service-anomaly-detector` (Rust, models fitted in Python) | scores the stream and publishes detections |
| `service-explainer` (not designed yet) | consumes detections one at a time and proposes ranked root causes (component, reason, time) with their evidence |
| backtest (Python) | scores detections and root causes against the labelled incidents |
| knowledge base (optional, later) | past incidents, to test how much history helps |

What is measured: the incidents detected inside `[t0 - 1 min, t0 + 15 min]`, the detection
delay, and the false positives on normal periods.

| area | choice |
|---|---|
| services | Rust (axum, sqlx), Avro over Kafka (Redpanda) |
| data engineering | Python, Polars, Parquet on MinIO, layers bronze / silver / gold / ml |
| ML | PyTorch, HuggingFace, scikit-learn, MLflow; local LLM inference through vLLM |
| live data | Postgres |
| local DevOps | Docker Compose |
| workflow | commits on `master`, a decision log, tests gated before every commit, a mutation report on the diff |

**Status.** The dataset preparation is done: the local stack runs, `raw/Bank/` holds the
byte copy of the dataset and `bronze/Bank/` its normalised form, with the incidents under
`bronze/labels/Bank/incident/` (`.claude/decisions/storage-layout.md`). The replayer
resets, publishes a window, closes it and waits for the services under test (`just
replay`, the `replay` skill); it does not score them yet. `service-anomaly-detector` is a
skeleton that consumes the replay topic and reports each run done (`just detector`); it
detects nothing yet. Nothing else in the table exists yet. The build order is in `.claude/decisions/architecture.md`.

To rebuild bronze from `raw/Bank/`: `just step normalize_bank --start-date <d> --end-date <d>`
(the days of the dataset are listed in `docs/bank-dataset.md`).

## Prerequisites

`git`, `python3` (3.12+, runs the guard hook), `uv`, `pre-commit`, `just`, Docker with
Compose v2, and for the Rust services `cargo` plus `cargo install --locked cargo-mutants`
(it needs a recent toolchain). Claude Code v2.1.295 or later (the guard hook relies on
`onFailure`). The Python environment is about 6 GB (`torch` and `mlflow` are main
dependencies).

The Bank dataset (about 25 GB) is not in the repository: `SHELKYR_BANK_DATASET_DIR` in
`infra-local/.env` names its directory. Its structure is described in
`docs/bank-dataset.md`.

## Setup

1. `git init`.
2. `just setup`: creates the Python environment, installs the pre-commit git hook and runs
   the guard hook's test bench.
3. `cp infra-local/.env.example infra-local/.env`, replace every `change-me`, then
   `just up`. Do this by hand: agents can neither read nor write `.env` files.
4. Make the first commit: `git add <paths> && git commit -m "[infra] init"`.
5. **Check that the gate works**: break one assertion in `pipelines/tests/unit/`, stage it
   and try to commit. The commit must be refused. Restore the test.
6. In the first Claude Code session, run `/context` after opening a `.py` file, a file
   under `pipelines/` and a file under `infra-local/`, and check that the scoped rules
   loaded.

**The stack is isolated by design.** It uses its own compose project name, its own port
range, its own volumes and `SHELKYR_*` variables (`.claude/decisions/infrastructure.md`),
so it cannot meet another stack on the same machine; keep it so.

## Map

| path | what it is | when Claude loads it |
|---|---|---|
| `CLAUDE.md` | project facts: glossary, components, where each fact lives | every session |
| `.claude/rules/core/` | conduct, routing and isolation of the stack, git, testing, security, code quality | every session and agent |
| `.claude/rules/lang/python.md`, `rust.md`, `sql-migrations.md` | language conventions; the Rust rule holds event time and the model parity test | on a matching file |
| `.claude/rules/pipelines/data-engineering.md`, `data-privacy.md` | pipeline rules | on a file under `pipelines/` (privacy: also migrations) |
| `.claude/rules/devops/compose.md` | compose and Dockerfile conventions | on a file under `infra-local/`, a Dockerfile |
| `.claude/skills/replay` | how a replay runs: the two ids, the six steps, the contract of a service | on demand |
| `.claude/skills/rca-evaluation` | replay integrity, detection and root-cause metrics, baselines | preloaded in the `ml-python` agent |
| `.claude/skills/ml-experiments`, `llm-inference` | ML and LLM rules, the explainer | preloaded in the `ml-python` agent |
| `.claude/skills/commit`, `tdd` | procedures | on demand |
| `.claude/agents/` | `data-engineer-python`, `ml-python`, `backend-rust`, `devops-local`, `code-reviewer` | when delegated to |
| `.claude/commands/` | `/audit-de`, `/audit-ml`, `/code-review` | when invoked |
| `.claude/decisions/` | the decision log and its method | read before proposing a solution |
| `.claude/settings.json`, `.claude/hooks/` | permissions, the guard hook and its test bench | enforced on every tool call |
| `.pre-commit-config.yaml` | gitleaks, ruff, pyrefly, unit tests, project lints, cargo, shellcheck, compose check | on every commit |
| `justfile` | the commands: `just --list` | |
| `pipelines/` | Python code, below | |
| `infra-local/` | compose stack, `.env.example`, `migrate.sh` | |
| `scripts/` | `mutate-diff.sh` and its test, `smoke-stack.sh` (`just smoke`: every login works, the stack is isolated), `compose-check.sh`, `cargo-each.sh` | |
| `docs/bank-dataset.md` | profile of the raw dataset | when a rule or an agent points to it |
| `docs/ml-glossary.md` | ML and RCA vocabulary for human readers | never |

### What enforces what

| requirement | mechanism |
|---|---|
| no force push, no hook bypass, no volume deletion, no `rm -rf /` | guard hook (blocks) |
| no read and no write of a `.env` file (the `.example`, `.sample`, `.template` files stay open) | `Read` and `Edit` deny rules, and the guard hook for Bash commands |
| no collision with another stack on the machine | compose project name, port range and `SHELKYR_*` variable names; the conduct rule for a command run by hand |
| branch, worktree, `git push`, `git reset --hard` | guard hook (asks the owner) |
| tests, lints and secret scan before a commit | pre-commit; the guard hook refuses a commit when the git hook is not installed |
| function length, parameter count, nesting, no pandas | ruff (`pipelines/pyproject.toml`); clippy for Rust |
| Parquet IO through one client, joins with a cardinality, no per-row Python | `dataset-io` lint |
| a secret reaching help text, a log or an exception | `secret-hygiene` lint |
| schema, natural key, sorted output, missing partition | `storage/` code, at run time |
| train/eval overlap, invalid metrics, wrong positive rate | `ml/training_sanity.py` guards |
| pinned images, healthchecks, loopback ports, log rotation, memory limits | compose lint |
| tests that can fail | the testing rule only (each new test is seen failing); `just mutate` reports the mutants of the changed lines that no test kills, and blocks nothing |
| no label in the stream | `tests/unit/test_replayer_labels_guard.py` (the import graph of the replayer) and the replayer's own tests (the datasets it reads) |
| no read past the replay clock | **nothing yet**: the `rca-evaluation` skill states it; the services and the scoring module must hold it in code |

### Python code (`pipelines/src/`)

| module | holds |
|---|---|
| `config.py` | the one typed configuration object |
| `storage/` | path builder, dataset registry and `build_frame`, `S3Client` (the single IO door, backup-and-rollback), join/cast/control-total helpers, step lock |
| `steps/` | the CLI helper, `normalize_bank` (raw to bronze), an example idempotent backfill and an example fail-open gate |
| `replayer/` | the replayer: message contract (`replay_message.avsc`), experiment ids, endpoint isolation, topic reset, publishing, the wait for the services, the `experiment` and `replay_run` rows |
| `ml/` | training-sanity guards, evaluation (metrics, sweep, baselines, bootstrap interval, calibration), seeds and run provenance |
| `llm/` | cost logging, sampling parameters |
| `devtools/` | the three lints and the mutation wrapper |

## Still the template's

Shipped as examples, to be replaced when the first real code arrives:

- `pipelines/src/storage/datasets.py`: the example dataset `bronze_items`, next to the five
  Bank datasets.
- `pipelines/src/steps/`: `backfill_example.py` and `gate_example.py`.
- `pipelines/src/llm/cost.py` and `params.py`: the price table and the tuple of models that
  reject `temperature` ship empty.
- `pipelines/tests/unit/test_parameter_coherence.py`: register each production parameter
  and the scripts that measure it.
- `pipelines/src/ml/`: the guards are written for classifiers; the detection and root-cause
  scoring of the `rca-evaluation` skill has no code yet.
- Each Rust crate: the `[lints.clippy]` block and `clippy.toml` of
  `.claude/rules/lang/rust.md`.
- `infra-local/`: no topic (the replayer creates its own), only the first two tables (`experiment`, `replay_run`), no
  volume backup with a tested restore, and no vLLM service (the compose file holds a
  commented GPU example).

## Not verified

- The configuration has been used in sessions, but rule loading and the permission rules of
  `settings.json` (the `!` carve-outs that keep `.env.example` writable) were never checked
  one by one: the `ask` decisions of the hook are covered by its test bench only.
- The Redpanda side of the stack is checked by `just smoke` (one message produced and
  consumed), by the replayer's integration test, which reads the replay topic back, and by
  its end-to-end test, which replays two windows to `service-anomaly-detector`.
- The object store image is `pgsty/silo`, a fork: the official MinIO images are no longer
  published. `rustfs/rustfs` is an alternative. Decide before relying on it.
- The write path of `S3Client` ran against the live object store for the bronze build; its
  backup-and-rollback path is tested on a local directory only.
- The Rust side is one skeleton crate, `service-anomaly-detector`: it follows a replay and
  detects nothing. Its broker wiring is left out of the mutation run
  (`service-anomaly-detector/.cargo/mutants.toml`: `run` and `serve` in `main.rs`; the
  consumer thread's body `consume` and the `/ready` probe `broker_answers` in
  `consumer.rs`): a unit test uses no broker, so that code is covered
  by the end-to-end test only. The decisions inside it (the broker check, the client
  settings, the wait for the topic, the pause after a broker error) are unit-tested.
