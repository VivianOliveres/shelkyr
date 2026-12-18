# Shelkyr

A proof-of-concept Root Cause Analysis platform on the OpenRCA Bank dataset: it replays
incident days as a stream, detects anomalies, explains their root cause and measures both
against the labelled incidents. It is a learning project for its owner, so the constraint
that shapes most decisions is: **every number comes from a replay that could not see the
future**, and a simple method measured honestly beats a clever one measured loosely.

## Glossary

| term | meaning |
|---|---|
| incident | one labelled failure of the dataset: a row of `record.csv` |
| t0 | the root cause occurrence time of an incident (its `timestamp` in `record.csv`) |
| component | a node of the monitored system, named by `cmdb_id` (`Tomcat01`, `Mysql02`, ...) |
| reason | the fault type of an incident, from the closed list of `record.csv` |
| signal | one of the three telemetry kinds: metric, log, trace |
| anomaly | a deviation the detector scores on one component or series; evidence, not an alert |
| detection | the detector's decision, at a replay time, that an incident is under way |
| detection window | the interval around t0 inside which a detection counts as finding the incident |
| detection delay | detection time minus t0, for a detected incident |
| exclusion | the window of an unlabelled failure the users felt, listed by hand; a detection there is neither found nor false |
| normal period | replayed time outside every incident's window and every exclusion; a detection there is a false positive |
| available time | the instant a telemetry row could first be known (`available_time` in bronze): its event time, plus a span's duration or a business KPI's minute |
| replay | emitting the telemetry of a day in available-time order, as if it were live |
| experiment | one configuration under test (algorithms, parameters, normal state, architecture); has an experiment id |
| replay run | one execution of an experiment on one time window; has a replay run id |
| scenario | a named replay window cut in a quiet place, with the number of incidents it is expected to hold; no detection window is cut by its bounds |
| replay clock | the available time the replay has reached; nothing after it may be read |
| pollution | any information from after the replay clock (labels included) reaching a component under test |
| candidate | one (component, reason, time) root cause proposed by the explainer, with its evidence |
| backtest | a replay of labelled days scored against `record.csv` |

## What the detector is aiming at

- **The model is the alerting practice of the Google SRE workbook**, as a Prometheus and
  Grafana set-up would apply it: explicit alert rules, with "is a labelled incident of
  `record.csv`" in place of "impacts the customer".
- **Component first, then source.** The detection is decomposed by component, then by
  metric of each source (CPU, memory, disk, network, logs, traces); for each, the algorithm
  (a static or a moving threshold) and the threshold are the ones that find the component's
  incidents with the fewest false positives. Never one threshold for every component.
- **The target is every incident found and, if possible, no false positive.** Say how far a
  result is from that target; a gain over the previous score is not the goal.
- Where the labels are too few to choose a rule, propose what an on-duty engineer would
  set and mark it as the owner's decision.

The decision and what it replaced: `.claude/decisions/architecture.md`, 2026-12-16.

## Components

| component | location | run |
|---|---|---|
| pipelines (Python): the normalisation of `raw/Bank/` to `bronze/` (step `normalize_bank`, done), training, the replayer (reset, publish, wait, score) | `pipelines/` | `uv run python -m steps.<step> --start-date <d> --end-date <d>` |
| local stack: Postgres, MinIO, MLflow, Redpanda | `infra-local/` | `just up`, `just ps` |
| services: `service-anomaly-detector` (Rust: follows the replay and writes its detections to Postgres; the algorithm is named by the experiment's `[detector]` section), `service-explainer` (not started, language open), each with its own HTTP API | `service-<name>/` | `just detector`; `cargo run --release` |

Commands: `just --list`. Local endpoints and ports: `infra-local/docker-compose.yml`.
Python trains and benchmarks; Rust serves. Why, and the build order:
`.claude/decisions/architecture.md`.

## Where each fact lives

| what | source of truth |
|---|---|
| services, images, ports, volumes | `infra-local/docker-compose.yml` |
| environment variables | `infra-local/.env` (gitignored); names in `infra-local/.env.example` |
| toolchain and dependency versions | `pyproject.toml` / `uv.lock`, `Cargo.toml` / `Cargo.lock` |
| database schema | `infra-local/migrations/` |
| message schemas | the Avro files next to the producing code (the replay topic: `pipelines/src/replayer/`) |
| object-store paths, partition timezone | `pipelines/src/storage/paths.py` |
| datasets, schemas, natural keys | `pipelines/src/storage/datasets.py` |
| raw dataset: files, columns, units, traps | `docs/bank-dataset.md` (a dated profile; the files themselves win) |
| replay scenarios (windows, expected incidents) | `scenarios/bank.toml`, written by `just scenarios`; the rules in `pipelines/src/scoring/scenarios.py` |
| the role of each dataset day (train, tuning, eval) and the eval guard | `DAY_ROLES` in `pipelines/src/scoring/day_roles.py` |
| exclusions (unlabelled failures left out of the score) | `scenarios/bank-exclusions.toml`, written by hand from `just episode-evidence`; read by `pipelines/src/scoring/exclusions.py` only |
| incidents and their labels | the dataset `bronze_labels_bank_incident` of the registry (from `record.csv`) |
| detection metric definitions (window, delay, false positive, excluded detection, the score and its weights) | `pipelines/src/scoring/detection.py`, the ONE detection scoring module; the rules around it in the `rca-evaluation` skill |
| root-cause metric definitions (a right candidate, the number of candidates, the time tolerance, the closed lists of components and reasons) | `pipelines/src/scoring/root_cause.py`, the ONE root-cause scoring module; the supplied triggers and their waits in `pipelines/src/scoring/supplied_trigger.py` |
| the score of an experiment and of the explainer: formula, sources, calibration, limits | `docs/scoring.md` (a dated page; the code wins) |
| experiments (the configurations under test) | `experiments/*.toml`; a file that has replay runs is not edited |
| live models, thresholds, prompt versions | not created yet: the ONE config module the services and the backtest both import |
| replay runs, their status and their detections | the Postgres tables `replay_run` and `detection` |
| normal states fitted offline on train days (versions, days fitted on, per-series payloads) | the Postgres tables `normal_state_version` and `normal_state`, written by the step `fit_series_spread`; each fit is also an MLflow run |
| status and counts of a pipeline step | not created yet: a Postgres table; until then the object store, listed now |
| past experiments and backtests | MLflow |
| experiments kept out of report tables | `EXCLUDED_EXPERIMENTS` in `pipelines/src/scoring/experiment_result.py` |
| why something is the way it is | `.claude/decisions/` |

## Environment

`infra-local/.env` is read by Compose and by every `just` recipe. A command run by hand
by the owner loads it first: `set -a; . infra-local/.env; set +a`. An agent never does (the
guard hook refuses it, and a wrapper script around it is the same read): it runs a `just`
recipe, and a scratch script through `just scratch <script.py>`.

## Storage conventions

- `raw/Bank/` in the bucket is the byte copy of the dataset, written once; `bronze/Bank/`
  is its normalised form and the only input of the replayer; then `silver/ gold/ ml/`.
  Every path comes from the path builder.
- The local dataset directory was copied to `raw/Bank/` by hand, once
  (`.claude/decisions/infrastructure.md`); no code reads it and nothing writes under it.
- Scratch files and logs: `~/.local/state/shelkyr/`, never `/tmp` (wiped at boot).
- Experiment outputs: `ml/experiments/<date>-<short-name>/` in the object store.

## This machine

- **The stack is isolated by construction** (its own compose project name, port range and
  `SHELKYR_*` variables). A standard port or an unprefixed container is not Shelkyr's:
  see "Isolation by design" in `.claude/rules/core/agent-conduct.md`.
- GPU: one card, one tenant at a time, and other work may be using it: check
  `nvidia-smi --query-gpu=memory.used --format=csv` before a GPU job or a vLLM server.
- One day of traces is several GB of CSV: scan lazily, one partition at a time.

## Commit scopes

`pipelines`, `infra`, `db`, `docs`, `claude`, and the name of a Rust crate.
