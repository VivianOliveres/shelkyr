---
name: replay
description: How a replay runs - the replayer resets the environment, publishes a time window of the Bank dataset to Redpanda, waits for the services and scores them. Load before starting a replay, and before writing or reviewing the replayer or the replay side of a service.
---

# Replay

**Status: the six steps are built** (`.claude/decisions/architecture.md`, 2026-11-27): the
replayer resets, starts, publishes, closes, waits for the services under test, sets the run
`scoring` and scores their detections, then leaves the run `done` (or `published`,
unscored and never `scoring`, when no service is under test). Root causes are not scored
yet: there is no explainer.

```
just detector    # in another terminal, when the experiment has a [detector] section
just replay experiments/skeleton.toml --scenario 2021-03-04-02 [--speed 60] [--wait-timeout 600]
just replay experiments/publish-only.toml \
    --start 2021-03-04T10:00:00+08:00 --end 2021-03-04T11:00:00+08:00
just scenarios   # regenerate scenarios/bank.toml from the labels
just replay-scenarios experiments/fixed-rate-15min.toml 2021-03-04-02 2021-03-04-04  # one after the other
just replay-scenarios experiments/NAME.toml tuning   # the day scenarios of the tuning days
just aggregate experiments/fixed-rate-15min.toml 2021-03-04-02 2021-03-04-04  # the result
just aggregate experiments/NAME.toml train           # the result over the train days
```

`just replay-scenarios` checks the whole list against the catalogue (`days` names every day
scenario, `train` and `tuning` the day scenarios of that role), then replays one scenario
after the other and stops at the first replay that fails, with its exit code.

**Eval days are refused.** The role of each day is `DAY_ROLES` in
`pipelines/src/scoring/day_roles.py`. A scenario of an eval day (`days` holds them) is
refused by `just replay`, `just replay-scenarios` (for the whole list, before the first
replay) and `just aggregate`: exit 1, one line naming the eval scenarios and saying that
scoring the eval days is the owner's decision each time, no traceback, before the reset and
before anything is read. Only the owner lifts it, per command, with
`--eval-days-granted-by-owner` (`replay-scenarios` passes it on to every replay); the run
and the result are then tagged `eval_days_scored=true`, and the result's table says so on
its first line (question 3 below). A window given by hand (`--start/--end`, publish-only,
never scored) is not checked.

A replay runs on a **scenario**, a named window of the catalogue `scenarios/bank.toml` that
cuts no incident's detection window (`.claude/decisions/evaluation.md`, 2026-11-30;
derivation and constants in `pipelines/src/scoring/scenarios.py`). Incident scenarios
(`<day>-NN`) are for developing and for reading misses; day scenarios (`<day>-day`) give
the reported numbers. `--scenario` and `--start/--end` exclude each other, and a run with
a service under test is scored and requires `--scenario`: a window given by hand is for an
experiment without one (`experiments/publish-only.toml`). The catalogue
is never edited by hand: `just scenarios` writes it, and a test holds that it equals what
the labels give.

Exit codes (`replayer/__main__.py`): 0 the run is `done` or `published`; 1 the replay
stopped, with a one-line message and no traceback when the stop is one the replayer raises
on purpose (a refusal before the reset, an eval scenario without the grant, a wait timeout:
`EXPECTED_ERRORS`) and with a
traceback when it is a bug; 2 a usage error, which includes a scored run without
`--scenario` and an experiment file holding a window, a scenario or an instant; 143 SIGTERM.

The window is `[start, end)` on available time; both bounds need a UTC offset (a naive
value is refused). Without `--speed` the replay goes as fast as the broker accepts. The
code is `pipelines/src/replayer/`; its entry point is `__main__.py`.

The metric definitions and the integrity rules are in `rca-evaluation`; this skill is the
procedure and the contract between the replayer and the services.

## What a replay is

One run of the replayer (Python, under `pipelines/`), bound to one **time window** of
available time (a day, or a window around an incident). It is the only way a detection or root-cause
number is produced. The replayer defines two ids and sends both to the services:

| id | names | relation |
|---|---|---|
| **experiment id** | one configuration under test: algorithms or models, their parameters and windows, the normal state used, the architecture (one algorithm, several, a cascade), the explainer's model and prompt | one experiment, many replay runs |
| **replay run id** | one execution of an experiment on one time window | one per day replayed, and one per repeat |

A result is compared across experiments and aggregated over the replay runs of one: the
latest `done` run on each scenario of a list, pooled (`just aggregate`; the rule is in
`rca-evaluation`, rule 12). A run is recognised as a scenario's by its exact window, since
`replay_run` stores the window and not the scenario's name. Runs made by different builds of
a service (`service_versions`) are refused unless `--allow-mixed-builds` is given.

- An experiment is a configuration file in git, `experiments/<name>.toml`; its name is the
  file name, and its id a prefix of the SHA-256 of its canonical JSON (the parsed file plus
  its name: `replayer/experiment.py`), so one id is always one configuration and a comment
  does not change it.
- The replay run id is the MLflow run id of the replay (MLflow experiment
  `replay.MLFLOW_EXPERIMENT`; the experiment id and name are tags of the run).
- Not in an experiment: the scoring parameters (the detection window, the list of exclusions), which are the
  same for every experiment compared, and the replay speed, which must not change a result.
  A result that moves with the speed is a bug to find.

## The steps, in order

1. **Reset** (`replayer/isolation.py`, `replayer/broker.py`). Check that every endpoint is
   Shelkyr's own ("Isolation by design" in the working agreement): loopback hosts, ports in
   Shelkyr's range, the database URL as libpq reads it (every host, hostaddr and port; no
   service), the brokers the cluster advertises, and no variable that redirects a
   connection (`config.REDIRECTING_VARIABLES`: libpq's `PG*`, the HTTP proxies). A message
   names a variable, never a value of the database URL. A missing topic is created first,
   with one partition and `broker.TOPIC_SETTINGS` (no retention limit). Before any
   deletion, the topic must have one partition and, as the broker reports them
   (`describe_configs`), the values of `TOPIC_SETTINGS`: a setting changed by hand would
   otherwise stay, since the topic is never recreated. The reset never alters a setting;
   a mismatch stops the replay with nothing deleted, its error naming each setting, the
   value found and the one expected, and fixing the topic is a hand-back. Then empty the
   replay topic by deleting its records up to its high watermark (DeleteRecords), and check
   it empty (low watermark equal to high watermark). The topic is never deleted: a long-lived
   librdkafka consumer stalls silently on a topic deleted and created again
   (`.claude/decisions/architecture.md`, 2026-11-28). So the topic id is stable and offsets
   grow across replays: a replay starts at the offset the reset returns (MLflow param
   `topic_start_offset`), never at 0, and a reader starts at the low watermark. A topic
   with another partition count stops the replay with nothing deleted: deleting it is a
   hand-back. Postgres is not emptied: run-state rows are keyed by replay run id, so earlier runs stay
   readable, and the normal-state tables are reference data. Removing old run state is an
   explicit cleanup. Before the reset, the partitions of the window are listed (a missing
   one stops the replay with nothing touched) and counted, and the experiment id is checked
   against the `experiment` table. A scored run is refused there too, with nothing
   touched, when its window cuts an incident's detection window, when the labels do not
   give the scenario's expected number of incidents, when a dataset day on the window's
   margin has no labels, or when the exclusion file is invalid (`scoring/replay_run.py`, `check_replay_window`). From the reset to the close the replayer holds a lock
   on the topic (`storage.locks.step_lock`, this host only): a second replay is refused.
2. **Start** (`replayer/replay.py`, `replayer/run_registry.py`). Register the schema, write
   the `experiment` row (once per id), open the MLflow run, write the `replay_run` row as
   `started`, and publish the start-of-replay message: the two ids, the experiment's name
   and canonical configuration, and the window's start. Never its end: a scenario's end is
   derived from the labels, so a service learns it from the end marker only. For the same
   reason an experiment file holds no window and no scenario name.
3. **Publish** (`replayer/publish.py`). Read the window from `bronze/Bank/` slice by slice
   (`SLICE_WIDTH` of available time each) and publish one message per row in the order of
   the stream: available time, then the signal (the order of `contract.SIGNALS`), then the
   natural key. Every message carries the experiment
   id and the replay run id. The count per signal must equal the bronze count of the window.
4. **Close** (`replayer/replay.py`). Flush the rows (any delivery error fails the replay
   before the marker exists), publish the end-of-replay marker with both ids and the count
   per signal, flush it, set the run to `published` and log the counts to MLflow. On any
   error, Ctrl-C and SIGTERM included, the run becomes `failed` (exit code 143 on SIGTERM).
   A SIGTERM stops the replay only inside the steps it can interrupt (the reset, the
   publication, the wait, the score): one that arrives while the run's row is written (its insert, the
   failure handler) waits for the next such step, and a second SIGTERM is ignored, so the
   row never stays `started`, `published` or `scoring` without `finished_at`.
5. **Wait** (`replayer/wait.py`). The services under test come from the experiment file: a
   `[detector]` section puts `service-anomaly-detector` under test (`just detector`, its
   API on `127.0.0.1:$SHELKYR_ANOMALY_DETECTOR_PORT`); an experiment without one waits for
   no service. Before the reset, each service under test must answer `GET /ready`, and its
   `GET /status` must show `schema_sha256` equal to the SHA-256 of the schema file's raw
   bytes (`contract.schema_sha256`), or the replay stops with nothing touched: a service
   built on another schema, or before the field existed, is rebuilt first. The replayer
   speaks plain HTTP to the service's loopback port only, follows no redirect and bounds
   each request in total time. After the close, still under the lock, `GET /status`
   is polled until it reports THIS run done: **compare `replay_run_id` with the run's id,
   never `done` alone**, since right after a new replay starts a service can still show the
   previous run done. A service is done when it has processed the marker and everything
   before it, not when it has merely read the last event. The run then fails unless the
   status has `counts_match` true, `decode_errors` and `ignored` at 0, `counts` equal to
   what the replayer published, `start_offset` equal to the offset the reset returned (MLflow
   param `topic_start_offset`: the service read this run from its first message) and the
   same `schema_sha256`. A status of this run showing an `error` (its configuration was
   refused, a write failed, the run is unknown to the service's database or no longer open)
   fails the wait at once with that message, whatever `done` shows; another run's error is
   waited past. `detections`, the rows the service committed for the run, must be an
   integer of at least 0. Every value is compared with its JSON type: `true` is not `1`,
   `0.0` is not `0`. A malformed or slow answer is retried like a missing one. The wait has
   a timeout per service (`--wait-timeout`, default `wait.WAIT_TIMEOUT_S`), which no single
   request outlasts by more than a poll period, and a timeout fails the replay with the
   status it last showed. The build version each service reports goes to
   `replay_run.service_versions` and to MLflow (param `<service>.build_version`, metrics
   `<service>.messages_<signal>`, tag `<service>.build_committed`: `false` for a build with
   uncommitted changes (`.dirty`) or without git (`unknown`), which also logs a warning; it
   is recorded, not refused, since development runs are dirty by nature). The status
   contract is the service's source (`service-anomaly-detector/src/tracker.rs`, `Status`).
6. **Score** (`scoring/replay_run.py`, definitions in `scoring/detection.py`). Once every
   service under test is accepted, and before any row is read, the run is set `scoring`,
   `finished_at` still null (`.claude/decisions/architecture.md`, 2026-12-01): from then
   on a service that follows the contract below writes nothing to the run, so one restarted
   during the score cannot rewrite the rows being scored. The update takes the row lock, so
   it waits for a service's write in progress. Only a run with a score step passes through
   `scoring`. Then read the
   `detection` rows of this replay run id, score them against the labelled incidents with
   the ONE scoring module, and log to the replay's own MLflow run the `detection.*`
   metrics, the `scoring.*` params and the matching as the artifact
   `scoring/matching.json` (`rca-evaluation`, rule 14). A metric with no defined value (a
   rate over no incident) is left out and named by a tag `undefined.<metric>`; a day of
   labels missing on the window's margin is named by the tag `scoring.label_days_missing`.
   A scenario's name, kind, day, role and expected number of incidents are params of the run.
   The rows read must be exactly as many as the `detections` the services reported, or
   the run fails before anything is scored or logged (`DetectionCountError`): another
   writer on the run, or rows not committed when it was reported done. The reported count
   is also the metric `<service>.detections`.
   The run becomes `done`, with its `finished_at`, only once scored, and `failed` if the
   score fails. The publishing code never imports the label reader
   (`tests/unit/test_replayer_labels_guard.py`).

## The replay topic

One topic (`contract.TOPIC` in `pipelines/src/replayer/contract.py`) with ONE partition:
the broker's order is the order of the stream. Its values are Avro in the Confluent wire
format (magic byte, schema id, body), schema `pipelines/src/replayer/replay_message.avsc`,
registered under the topic's value subject (`contract.SUBJECT`). The key is empty.

- Envelope: `experiment_id`, `replay_run_id`, `event_time`, `available_time` (UTC,
  timestamp-millis) and a `payload` union: `MetricApp`, `MetricContainer`, `LogService`,
  `TraceSpan` (the bronze source columns, names kept), `ReplayStart`, `ReplayEnd`.
- A signal row carries its bronze times. `ReplayStart` carries the window start as both
  times, `ReplayEnd` the window end: `available_time` never decreases along the stream.
- The source `timestamp` is kept as the file had it, in seconds or milliseconds depending
  on the signal and the day: a consumer reads the envelope's times.
- Two replays of one window publish the same messages in the same order; only
  `replay_run_id` differs.

## Contract of a service under replay

- It configures itself from the start-of-replay message, selecting its algorithms by name
  from the experiment's configuration, and resets its in-memory state.
- It processes messages of the current replay run id only.
- It never emits a detection on the end-of-replay marker: the marker carries no
  telemetry, and the scorer fails a run holding a detection outside `[start, end)`.
- Every row it stores for a run is committed before its status reports that run done: the
  replayer scores the run as soon as it is done, and a row written later is never scored.
- It writes the experiment id and the replay run id as columns of every row it stores for
  a run, and in every message it publishes.
- It exposes a status endpoint: both ids, its build version, latest available time processed,
  done or not, `start_offset` (the offset on the replay topic of the current run's start
  message, null before the first start) and `schema_sha256` (lowercase hex SHA-256 of the
  raw bytes of `replay_message.avsc` as compiled in, always present), `detections` (the
  rows it committed for the run) and `error` (null, or why the run cannot be valid). A run
  in error is never done. `/ready` answers only when its consumer runs and the broker and
  the database answer.
- It writes a run (the delete of the run's own rows when it processes the run's start
  message, each insert) only while that run's `replay_run` row is `started` or
  `published`, checked in the writing statement under a share lock on the row
  (`.claude/decisions/architecture.md`, 2026-12-01): a run read again from its start ends
  with the same rows once, and never while the replayer reads them. A run found `scoring`,
  `done` or `failed` at its start is followed without writing; one found so at an insert
  is in error. A run unknown to its database is an error (the service is not on the
  replayer's database). `service-anomaly-detector` binds the two writable statuses into
  each writing statement (`src/store.rs`, `WRITABLE_STATUSES`).
- An algorithm and its parameters come from the `[detector]` section of the experiment;
  an unknown algorithm or key is an error of the run, never a default.
- A service that is behind when the next reset deletes the records it was reading resets
  to the topic's earliest offset, the next run's start message, and reports that run done:
  the previous run is superseded, never reported done
  (`tests/integration/test_replayer_lagging_service.py`).
- `service-explainer` handles one detection at a time, in the order of the detection topic.
  Open question (`.claude/decisions/architecture.md`): how what it reads besides the
  detection message is kept from showing it events later than the detection, since the
  stream has moved on while it was working. Ask the owner before designing that part.

## Postgres: two kinds of data

| kind | content | written by | at a replay start |
|---|---|---|---|
| run state | the internal state of a service during a replay (running aggregates, open episodes), keyed by experiment id and replay run id | the service | kept; a new run writes its own rows |
| normal state | what history says is normal (ranges, thresholds, seasonal profiles), with its own version: several experiments can share one | an offline computation, or a recomputation during the replay | kept |

The schema is in `infra-local/migrations/` once the first service exists; the reasons are
in `.claude/decisions/architecture.md`. The rules that shape it:

- **What every algorithm shares is typed**: the experiments, the replay runs, the
  detections, the root-cause candidates. The scoring and the explainer read those whatever
  produced them.
- **What belongs to one algorithm is a JSON payload behind fixed key columns** (run state:
  replay run id, stage, component, series; normal state: version, component, series), with
  a `payload_kind` naming its shape and version. Each algorithm has ONE struct for its
  payload, and a row that does not deserialize into it is an error, never a default. No
  table per algorithm until one is kept.
- A stage is one algorithm of the experiment's architecture: a cascade writes several
  stages under the same replay run.
- Run state is the latest checkpoint, one row per key, overwritten; no history by default.
- A fitted model or any large artifact is in the object store through MLflow; its row
  holds the location and a hash.
- A normal state is fitted offline on train days and logged by version in each backtest.
  Anything recomputed during a replay comes from that run's stream: it is run state,
  written under the replay run id with its available time.

## Running the tests

The detector integration modules start their own detector and refuse to start while one
answers on the default port or on the ports they pick from: two detectors on the topic
would both write the same runs. Stop `just detector` first. The crate's database tests use
the test cluster of `.claude/rules/lang/rust.md`, and one lock makes concurrent
`cargo test` runs (pre-commit, `just test-rust`, `just mutate`) wait for each other.

## Before starting a replay

1. Which experiment, which window, which speed? Is it a new replay run of an existing
   experiment, or a new experiment?
2. Is the stack up (`just ps`), is each service under test running (`just detector`), and
   is the GPU free if the explainer runs?
3. Is this a scored run on eval days? That is the owner's decision each time: without
   their grant for this command, `--eval-days-granted-by-owner` is not passed.
