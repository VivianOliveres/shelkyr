---
name: replay
description: How a replay runs - the replayer resets the environment, publishes a time window of the Bank dataset to Redpanda, waits for the services and scores them. Load before starting a replay, and before writing or reviewing the replayer or the replay side of a service.
---

# Replay

**Status: specification.** The replayer is not built yet (`.claude/decisions/architecture.md`).
When it exists, the command that starts a replay replaces this paragraph, and each step
below names the module that implements it.

The metric definitions and the integrity rules are in `rca-evaluation`; this skill is the
procedure and the contract between the replayer and the services.

## What a replay is

One run of the replayer (Python, under `pipelines/`), bound to one **time window** of event
time (a day, or a window around an incident). It is the only way a detection or root-cause
number is produced. The replayer defines two ids and sends both to the services:

| id | names | relation |
|---|---|---|
| **experiment id** | one configuration under test: algorithms or models, their parameters and windows, the normal state used, the architecture (one algorithm, several, a cascade), the explainer's model and prompt | one experiment, many replay runs |
| **replay run id** | one execution of an experiment on one time window | one per day replayed, and one per repeat |

A result is compared across experiments and aggregated over the replay runs of one.

- An experiment is a configuration file in git; its id is derived from a hash of that file,
  so one id is always one configuration.
- The replay run id is the MLflow run id of the replay.
- Not in an experiment: the scoring parameters (detection window, merge gap), which are the
  same for every experiment compared, and the replay speed, which must not change a result.
  A result that moves with the speed is a bug to find.

## The steps, in order

1. **Reset.** Empty the replay topics, after checking that every endpoint is Shelkyr's own
   ("Isolation by design" in the working agreement). Postgres is not emptied: run-state
   rows are keyed by replay run id, so earlier runs stay readable, and the normal-state
   tables are reference data. Removing old run state is an explicit cleanup.
2. **Start.** Open the MLflow run and publish the start-of-replay message: the two ids and
   the experiment's configuration.
3. **Publish.** Read the window from `bronze/Bank/` and publish it to Redpanda in
   available-time order, at the requested speed. Every message carries the experiment id and
   the replay run id.
4. **Close.** Publish the end-of-replay marker, with both ids, on every topic.
5. **Wait.** Poll the status endpoint of each service until it reports the run as done. A
   service is done when it has processed the marker and everything before it, not when it
   has merely read the last event. The wait has a timeout, and a timeout fails the replay.
   Log the build version each service reports.
6. **Score.** Read what the services produced for this replay run id, score it against
   `record.csv` with the ONE scoring module, and log the MLflow run (`rca-evaluation`, rule 14).

## Contract of a service under replay

- It configures itself from the start-of-replay message, selecting its algorithms by name
  from the experiment's configuration, and resets its in-memory state.
- It processes messages of the current replay run id only.
- It writes the experiment id and the replay run id as columns of every row it stores for
  a run, and in every message it publishes.
- It exposes a status endpoint: both ids, its build version, latest available time processed,
  done or not.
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

## Before starting a replay

1. Which experiment, which window, which speed? Is it a new replay run of an existing
   experiment, or a new experiment?
2. Is the stack up (`just ps`), and is the GPU free if the explainer runs?
3. Is this a scored run on eval days? That is the owner's decision each time.
