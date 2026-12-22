# Architecture

## 2026-11-25: Rust serves everything on the live path, including the anomaly detector; Python trains, explains and scores

*The list of services and the place of normalisation are superseded by the 2026-11-26
entry below; the language boundary stands.*

**Problem**: the platform has a live path (replay, ingestion, detection, API) and an
experimental one (models, benchmarks, the explainer, the backtest). The boundary between
the two languages had to be fixed before the first crate, because it decides where a
fitted model runs.
**Decided**: Rust services, one crate each: the replayer, ingestion and normalisation, the
online anomaly detector, the API. Python (`pipelines/`): ingestion of the raw files to
Parquet, training and benchmarking of detection models, the root-cause explainer, the
backtest scoring. A model fitted in Python is exported with a manifest and a parity fixture
and served by the Rust detector (`.claude/rules/lang/rust.md`). Decided by the owner.
**Rejected**:
- Rust around, Python inside (detection running in Python): simpler, no train/serve
  boundary, but the owner wants the serving side of a detector in Rust as part of what the
  project teaches.
- Deciding later: the rules and the agents would have stayed generic.
**Open**: whether the explainer ever moves behind a Rust service; which detection methods
can be served in Rust without a Python runtime (an ONNX export, a hand-written scorer).

## 2026-11-25: The replay reaches the detector through the broker from day one

**Problem**: a backtest can replay a day inside one process over Parquet, or publish it as
a stream that services consume.
**Decided**: streaming from the start. The replayer publishes events to Redpanda in
event-time order (Avro, schemas next to the producing crate) and the detector consumes
them. Redpanda is in the default compose stack; Kafka Connect stays behind the `connect`
profile. Decided by the owner.
**Rejected**:
- Batch first, streaming later (a simulated clock over Parquet in one process): a first
  metric sooner, but it postpones what a production platform has to solve (ordering,
  redelivery, time).
- Batch only, removing the broker.
**Open**: the speed of the replay (real time, accelerated, as fast as possible) and how the
scoring code learns that a replay run is complete; the topic layout per signal.

## 2026-11-26: Five build steps; two Rust services, each with its own API

**Problem**: the 2026-11-25 entry listed four Rust services (replayer, ingestion, online
detector, API), a split proposed by Claude. Claude then proposed to start with two crates
and normalisation inside the replayer. The owner replaced both with the plan below.
**Decided** (by the owner), in build order:

0. **Dataset preparation**: a one-shot Python pipeline copies the Bank dataset to
   `raw/Bank/` in the bucket and writes its normalised form to `bronze/Bank/`, ready for the
   replayer. Normalisation happens here, once, in batch.
1. **Replay reset**: a script that empties the Redpanda topics and the Postgres live data,
   so that a replay scenario starts from a clean environment; delivered with a skill under
   `.claude/skills/` that describes when and how to run it.
2. **`service-replayer`** (Rust): reads `bronze/Bank/` and publishes normalised events to
   Redpanda. A small REST API asks for the replay of one day or of one incident at a given
   speed. Every replay start empties the topics first, so no event is published twice.
3. **`service-anomaly-detector`** (Rust): consumes the replayer's output and decides
   whether there is an anomaly. Its internal live data (the computations of a window, for
   example; the detail depends on the algorithm under test) is stored in Postgres. On an
   API call it produces a report of what it detected.
4. **Explainer**: not designed yet; probably a mix of Rust, Python, vLLM and a hosted LLM
   API, explaining a detected anomaly.

**Rejected**:
- A separate ingestion service on the stream: the dataset is frozen, so normalisation is a
  batch step (step 0).
- Normalisation as a module inside the replayer (Claude's proposal): same reason, and the
  replayer stays a reader of bronze.
- A separate API service: each service exposes its own.

**Open** (the owner's call, raised by Claude on 2026-11-26):
- Where the scoring against `record.csv` (the three detection metrics, the baselines) is
  built: it is in none of the five steps. Claude recommends right after step 3.
- "Replay one incident": the replayer must not read the labels, so the API would take a
  time range computed by the caller, starting early enough for the detector to build state.
- What a new replay resets on the detector side (consumer offsets, in-memory and Postgres
  state), and whether the step 1 script and the replayer's own reset share one
  implementation.
- What the detector writes to Postgres per event versus per window: a day of traces is
  tens of millions of spans.

## 2026-11-26: The replayer is Python and orchestrates a replay end to end

**Problem**: the previous entry made the replayer a Rust service with a REST API, the reset
a separate script, and left the scoring in no step. The owner reconsidered the same day.
**Decided** (by the owner; supersedes steps 1 and 2 of the previous entry, step 0 and the
Rust detector stand):

- The replayer is Python and is the orchestrator of a replay: it resets the environment
  (Redpanda topics, run-state tables in Postgres), publishes a time window of `bronze/Bank/`
  to Redpanda, waits for `service-anomaly-detector` and `service-explainer` to finish, then
  scores both. It is the test bench, not a served part of the platform.
- Every replay has a replay run id and is bound to a time window.
- The replayer closes a replay with an end-of-replay marker; each service exposes a status
  endpoint that the replayer polls and that reports the run as done once the marker is
  processed (proposed by Claude, accepted by the owner).
- Detections go from the detector to the explainer through Redpanda, and the explainer
  handles one message at a time.
- Postgres holds two kinds of data for the services: their internal state, and the normal
  state computed from history, which can be recomputed from time to time. What exactly is
  stored depends on the algorithm; many will be tested.
- The procedure is the `replay` skill (`.claude/skills/replay/SKILL.md`), a specification
  until the replayer exists.

**Rejected**:
- A Rust `service-replayer` with a REST API, and a separate reset script: the reset, the
  publishing, the wait and the scoring belong to one run, so one process owns them.
- Polling "the latest event timestamp seen" as the completion signal: a service can have
  read the last event and still be computing.
- Claude's objection that Postgres would not keep up with one write per event: it rested
  on a wrong reading of what is stored.

**Open**:
- Where the explainer reads its evidence. The detection topic orders the detections, but
  while the explainer works on one, the detector goes on consuming: anything the explainer
  reads besides the detection message (the detector's tables, the telemetry) has to be
  bounded by the detection's event time. Raised by Claude; the owner's call.
- The language of `service-explainer`.
- The shape of the two kinds of Postgres tables when algorithms differ (one table per
  algorithm, or a generic keyed table with a JSON payload).

## 2026-11-26: An experiment id and a replay run id, both defined by the replayer

**Problem**: many things will be tested on the detector and on the explainer: different
algorithms or models (a random forest, DeBERTa, an LLM), time windows, normal states,
architectures (several algorithms, a cascade). What the services store in Postgres depends
on what is under test, and results have to be traced back to it.
**Decided**: the replayer defines two ids and sends both to the services, which write them
as columns in Postgres and carry them in their messages. The **experiment id** names one
configuration under test; the **replay run id** names one execution of an experiment on
one time window. One experiment has many replay runs (one per day replayed, one per
repeat). The experiment id is the owner's idea; the split into two ids was proposed by
Claude and accepted by the owner. The contract is in the `replay` skill.
**Rejected**: a single experiment id, which cannot tell two days or two repeats of the same
configuration apart; a single replay run id, which cannot group them.

Also decided (proposed by Claude, accepted by the owner the same day):
- An experiment is a configuration file in git. The replayer sends it to the services in a
  start-of-replay message, with the two ids; a service selects its algorithms from it.
- The experiment id is derived from a hash of that configuration, so one id is always one
  configuration.
- Each service reports its build version on its status endpoint, and the replayer logs it
  with the run: the same configuration on changed code is a different result.
- The replay run id is the MLflow run id.
- The reset empties the topics. The run state in Postgres is keyed by replay run id, so
  the rows of earlier runs do not disturb a new one: they are kept for inspection and
  removed by an explicit cleanup, not at every replay start.
- The scoring parameters (detection window, merge gap) and the replay speed are not part
  of an experiment: the first define the metric and are the same for every experiment
  compared; the second must not change a result, and a difference is a bug.

## 2026-11-26: Postgres is typed for shared outputs, a JSON payload for per-algorithm state

**Problem**: many algorithms and architectures will be tested, each with its own internal
state and its own idea of a normal state. One table per algorithm means a migration for
every trial, most of which are discarded. This closes the question left open on the table
shape in the entry on the Python replayer.
**Decided** (proposed by Claude, accepted by the owner):

| table | shape | key |
|---|---|---|
| `experiment` | typed | experiment id |
| `replay_run` | typed | replay run id |
| `detection` | typed, evidence as JSON | replay run id + sequence |
| `root_cause_candidate` | typed, evidence as JSON | detection + rank |
| `run_state` | key columns + `payload_kind` + JSON payload | replay run id, stage, component, series |
| `normal_state_version` | typed (kind, days fitted on, code version) | version id |
| `normal_state` | key columns + `payload_kind` + JSON payload | version id, component, series |

- The type of a payload is held in code: one struct per algorithm, named by `payload_kind`.
- `run_state` keeps the latest checkpoint only, one row per key.
- A fitted model or a large artifact stays in the object store; its row holds a location
  and a hash.
- A normal state recomputed during a replay is run state, written under the replay run id:
  `normal_state` only holds what was fitted offline on train days.
- The experiment id is repeated as a column on the run-scoped tables although `replay_run`
  already gives it: the owner asked for the column, and it simplifies queries by hand.
- When an algorithm is kept, its payload may move to a typed table of its own.

The names and columns above are a starting point: the migrations are the source of truth
once written.
**Rejected**:
- One table per algorithm from the start: a migration per trial.
- Everything in JSON, outputs included: the scoring and the explainer need one fixed
  contract to compare experiments.
- Keeping every checkpoint of the run state: large, rarely read; a window can be replayed
  with history when a miss needs it.

## 2026-11-27: One replay topic, three deliveries, a skeleton detector first

**Problem**: the replayer was next to build, with no service to wait for or to score, and
two choices open: the topic layout and the pace of a replay.
**Decided** (by the owner, on options laid out by Claude):
- **One topic, one partition, every signal**: the broker's order is the order of the
  stream. One Avro schema: an envelope with the two ids, `event_time`, `available_time`
  and a union of the message kinds (the four signals, start of replay, end of replay).
  Messages are ordered by `available_time`, then a fixed order of the signals, then the
  natural key, so two replays of one window publish the same bytes. The schema files live
  with the replayer and the Rust services read the same files.
- **Pace**: as fast as the broker accepts by default; an optional `--speed <factor>` paces
  a replay for watching it. The speed never changes a result.
- **Three deliveries**:
  - A: the replayer up to the end marker (schema, experiment file and ids, reset, start,
    publish, close), proven by an integration test that reads the topic back.
  - C (asked by the owner): the crate `service-anomaly-detector` as a skeleton that
    consumes the topic, decodes the messages, follows the start and end messages, logs
    what it receives and exposes the status endpoint; the replayer gains its wait step. It
    writes nothing to Postgres yet and grows into the detector. Proven by an end-to-end
    replay of a short window.
  - B: the ONE scoring module, the baselines and the score step, with the first real
    detector.
**Rejected**:
- One topic per signal with clock messages (Claude's recommendation): closer to a real
  platform and it tells a missing row from a late one, but the detector must merge four
  streams. The owner chose the simpler consumer.
- A throwaway crate for the skeleton: the consumer the architecture names is the detector.
**Open**: how a detector tells a missing business KPI minute from a late one now that no
clock message exists (the next message of any signal moves the clock); the questions on
the explainer of the 2026-11-26 entries.

## 2026-11-28: The replayer's contract: experiment id, encoder, when a run is finished

**Problem**: delivery A of the replayer fixed several things the earlier entries left to the
implementation. Proposed by the implementing agent and by Claude, accepted by the owner.
**Decided**:
- **Experiment id**: a hash of the experiment file's values and of its file name
  (`pipelines/src/replayer/experiment.py`). Comments and layout do not change it; a changed
  value or a renamed file is a new experiment. A file that has replay runs is not edited: a
  new file is added.
- **Encoder**: `fastavro` is a direct dependency. The replayer writes the Confluent wire
  format itself, and the integration test decodes it with the Confluent deserializer
  through the registry, which is what proves another client can read it.
- **`finished_at` of a replay run** is set when the run fails, and stays empty at
  `published`: publishing is not the end of a run once the wait and score steps exist.
- **The window columns of `replay_run` are in available time**; a migration corrects the
  column comments, since an applied migration is not edited.
- **A replay refuses to start** when an endpoint, as the client library would resolve it,
  is not a loopback port of Shelkyr's range, or when a variable that redirects a connection
  (`PG*`, an HTTP proxy) is set in the shell. One replay at a time holds the topic.
**Rejected**:
- Confluent's `AvroSerializer`: slower per message, and it cannot be unit-tested without a
  registry.
- An experiment id from the file's bytes: a comment would make a new experiment.
- Honouring `NO_PROXY` as an exemption to the proxy refusal: one more rule to get wrong for
  a variable this stack never needs.

## 2026-11-28: The reset empties the replay topic by deleting its records, never the topic

**Problem**: the reset deleted the replay topic and created it again before every replay. A
long-lived librdkafka consumer does not survive that: it keeps the fetch position and the
leader epoch of the deleted topic, and when the new partition's leader epoch is older than
the cached one it ignores the new topic's metadata as outdated and stops fetching, with no
error to the application. Found by the Rust agent on librdkafka 2.16 while writing the
`service-anomaly-detector` consumer, which had to work around it (fresh clients after every
quiet period, a probe of the topic's first message, rewinds).
**Decided** (by the owner, on Claude's recommendation): the reset deletes the records of the
topic up to its high watermark (Kafka DeleteRecords, `AdminClient.delete_records`), then
checks the topic empty (low watermark equal to high watermark) with one partition; a
missing topic is created first, with the settings it always had. The replayer never deletes
the topic (`pipelines/src/replayer/broker.py`). Consequences a consumer can rely on: the
topic id is stable, offsets only grow across replays, a replay's start message is at the
offset the reset returns (MLflow param `topic_start_offset`), and a consumer positioned below
the new low watermark gets "offset out of range" and resets by its `auto.offset.reset`
(`earliest`: the start of the new replay). Checked on this stack's Redpanda on 2026-11-28, on
a scratch topic: the deletion is immediate, closed segments are freed at once, and the
active segment (at most `segment.bytes`, 128 MiB here) stays on disk until it rolls, so a
day of about 540 MB leaves at most one segment behind.
**Rejected**:
- Deleting and recreating the topic (the previous reset): the silent stall above.
- Keeping it and working around it in every consumer: each service would carry the same
  fragile code (client swaps on idle, probes, rewinds), and a missed case is a run that
  never finishes.

## 2026-12-01: A replay run is `scoring` while its rows are read; a service writes only before that

**Problem**: the detector writes its rows while the run's `finished_at` is null
(`service-anomaly-detector/src/store.rs`), and the replayer sets `finished_at` only after
the score. A detector restarted between the replayer's read of the `detection` rows and
that update reads the run again from its start, deletes the rows and writes them again: the
run is then `done` with rows that are not the ones it was scored on. Found by the review of
the fixed-rate baseline; proposed by Claude, accepted by the owner.
**Decided**:
- `replay_run.status` gains the value `scoring`, between `published` and `done` (one
  migration on the CHECK constraint). `finished_at` stays null at `scoring`.
- The replayer sets `scoring` once every service shows the run done and before it reads a
  row to score. Only a run with a score step passes through it.
- A service writes (the delete at a run's start, each insert) only while the status is
  `started` or `published`, checked in the writing statement under the share lock it
  already takes. A run found at `scoring`, `done` or `failed` at its start is followed
  without writing; one found so at an insert is in error, as a finished run is today.
- The replayer's update to `scoring` takes the row lock, so it waits for a write in
  progress, and a write that waited for it writes nothing.
**Rejected**:
- Reading the rows and marking the run `done` in one transaction that locks the
  `replay_run` row: no migration, but the transaction stays open across the reads of the
  object store and the calls to MLflow, and a run whose scoring fails would need its `done`
  rolled back to `failed`.
- Setting `finished_at` before the score: the column says when the run ended, and a run
  that dies while scoring would look finished.
- Leaving it: a few seconds wide, but the failure is silent and breaks the one property the
  platform is built on, that a number can be traced to the rows it came from.

## 2026-12-01: How the detector writes its detections; the fixed-rate baseline lives in the service

**Problem**: delivery B gave the detector its first real output. The choices below were
made on 2026-11-30 while it was built and reviewed (proposed by the implementing agent, the
reviewer and Claude; the owner approved the delivery, not each line). Recorded here because
the code shows what was kept and not what was dropped.
**Decided**:
- **The algorithm is chosen by the experiment**: the `[detector]` section of the experiment
  file, carried by the start-of-replay message, names it and holds its parameters
  (`service-anomaly-detector/src/detector.rs`). An unknown algorithm, parameter or key is
  an error of the run.
- **The fixed-rate baseline is an algorithm of the service**, `fixed_rate`, not a table
  written by the scorer: it goes through the broker, the `detection` table and the score
  like any method, so it also proves that path. Its schedule is anchored on the epoch or on
  the run's first message (`anchor`). A detection is made when a message arrives and is
  stamped with the replay clock at that message: ticks passed between two messages are one
  detection, and the start and end markers make none.
- **A run read again deletes its rows at its start message, then writes**: a restarted
  service ends with the rows of its last reading. The writes are guarded by the run's
  status (the entry above).
- **A run the service's database does not know is an error of the run**: the replayer
  writes the row before it publishes, so the service is on another database.
- **`/status` reports `detections` and `error`**. The replayer fails the wait on an error
  and refuses to score when the rows it reads are not the number reported. A database
  error is shown in fixed words with the SQLSTATE; the driver's text goes to the log only.
- **sqlx is offline on a committed `.sqlx/`**, and the build, the tests and the service
  refuse a `DATABASE_URL` that is not a loopback port of Shelkyr's range
  (`src/isolation.rs`, shared with `build.rs`).
**Rejected**:
- An upsert on (run, sequence) for a second reading: it leaves stale rows whenever that
  reading emits fewer detections than the first.
- Deleting the rows of any run at its start message, whatever its state (the first
  design): a detector restarted after a score deleted the rows of a scored run.
- A run unknown to the database followed as a valid run with no detection: a service on
  the wrong database then looked like a method that detects nothing.
- A detection at the end marker: it would exist only because the replay stopped.
- The driver's error text on `/status`: it can quote the role and the database name.
- `#[sqlx::test]` as is: it connects to whatever `DATABASE_URL` the shell exports before
  any check can run.
**Open**:
- The replayer compares the rows of a run with the sum of the counts the services report.
  It must become one comparison per service when the explainer writes rows too.
- A detector restarted after it reported a run done and before the replayer sets `scoring`
  deletes and rewrites the run's rows. Not silent: the row count or the next insert fails
  the run. Accepted.
- The service checks the host and the port of its database URL, not that it is the
  database the replayer uses (the replayer reads the `PG*` variables).
- The topic keeps the last run. When that run's `replay_run` row has been deleted (the
  integration tests delete theirs), a detector started by hand shows an error on `/status`
  until the next replay. Harmless, and misleading.
- `experiments/fixed-rate-30min-from-start.toml` exploits the lead of an incident scenario
  on purpose. Nothing yet keeps its runs out of a report table: a tag, when the
  aggregation is written.
- `just psql` connects with the stack's admin role, so it can write. A read-only role is
  not created.

## 2026-12-02: The static threshold: one episode for the whole system, a missing minute is not a value

**Problem**: the first detector that reads telemetry (`static_threshold`,
`service-anomaly-detector/src/static_threshold.rs`) had to settle what later methods will
inherit: how detections are grouped, and what a minute without a row means. Proposed by the
implementing agent from the business KPIs of 2021-03-04, the only day it looked at;
recorded by Claude, not yet reviewed by the owner line by line.
**Decided**:
- **Grouping is a layer of its own** (`src/grouping.rs`), apart from the test that decides:
  a decision opens a new detection when the last decision, of any service, is at least the
  quiet period behind on the replay clock; otherwise it extends the open episode. One
  episode covers the whole system: on 03-04 the failures that reach the business KPIs hit
  many services in the same minutes.
- **The quiet period counts from the last decision**, not from a "cleared" event: a service
  that goes silent while breaching never sends one.
- **A missing minute is no traffic**: not a breach, not a zero, not a return to normal. It
  breaks a run of consecutive breaching minutes. The test acts on rows only, never on the
  clock passing a minute without a row.
- **A detection of this method names no component** (the column stays null: a
  `ServiceTestN` is not a `cmdb_id`) and has no score (a percentage and a duration share no
  unit). The services, values and limits are in the evidence.
- `detected_at` is the replay clock at the row that completes the condition: the end of the
  breaching minute, since a business KPI row is available one minute after its event time.
**Rejected**:
- One episode per service: about eleven rows for one system-wide failure, ten of them
  duplicates or false positives under the score.
- Reading a missing minute as zero traffic or zero success: 03-04 has gaps of up to 21
  minutes at night.
**Open**:
- One response-time limit for every service or one per service (their normal medians go
  from 63 to 629 ms on 03-04): the owner's call before any tuning.
- What 03-04 showed (one train day, a small sample): the success rate moves in none of the
  16 detection windows, the response time clearly in one. Whether to spend more on the
  business KPIs or move to the KPIs of the components is the owner's call.
- A method that must act on absence (silence) meets the open point of 2026-11-27 on a
  missing versus a late minute; this one does not.

## 2026-12-10: The static threshold has one response-time limit for every service; its limits are chosen on a grid of nine experiments

**Problem**: the 2026-12-02 entry on the static threshold left open whether `mrt_max_ms` is
one value or one per service, "the owner's call before any tuning", and step 0 of
`docs/anomaly-detector.md` needs limits chosen on data. A label-free profile of the
business KPIs of the four train days (2026-12-10, not committed: a scratch script) showed:
the medians of `mrt` go from 82 to 904 ms between services, and `ServiceTest4` is over
1,000 ms in 47% of its minutes; from 10,000 ms up every service has about the same number
of minutes over the limit (the 60-second timeouts hit all of them together); `sr` is close
to binary (of 663 service-minutes under 100, 3 are at 99 or more), so limits of 99, 95 and
90 select almost the same minutes. Proposed by Claude, decided by the owner on 2026-12-10.
**Decided**:
- One `mrt_max_ms` for every service. The detector's parameters stay as they are.
- The limits are chosen among experiments fixed before any is scored, one file each
  (`experiments/static-threshold-*.toml`), `quiet_minutes` 15 and `consecutive_minutes` 2:
  `sr_min` alone at 95, 75 and 50; `mrt_max_ms` alone at 5,000, 10,000 and 30,000.
- Then three more, written after those six are scored: the best `sr_min` with the best
  `mrt_max_ms` at 2 consecutive minutes, and that pair at 1 and at 3.
- Every experiment is replayed on the day scenarios of the train and tuning days. "Best" is
  the score pooled on the tuning days (`just aggregate <experiment> tuning`); the train
  days' result is reported beside it and decides nothing. No eval day is replayed.
**Rejected**:
- One limit per service: under 10,000 ms it is a hand-set form of what step 1 does (each
  service against its own recent past), and it needs a change of the detector's parameters.
- The full cross of the limits and of the persistence (22 experiments, about five hours of
  replay): the extra cells are not expected to change the conclusion.
- `sr_min` at 99 or 90, `mrt_max_ms` under 5,000: the same minutes as 95 for the first,
  the normal state of `ServiceTest4` for the second.
**Open**: what the tuning days' result says about spending more on the business KPIs or
moving to the components (the open point of the 2026-12-02 entry): the owner's call once
the nine are scored.

## 2026-12-11: Step 2 comes before step 1: a robust z-score on a curated list of resource KPIs, agreement and one episode per component

**Problem**: step 0 of `docs/anomaly-detector.md` (measured 2026-12-10) finds the network
faults of Tomcat on the business KPIs and nothing else: 0 of 23 high CPU incidents, and 60
of its 76 misses have no breaching minute at all. The open point of the 2026-12-10 entry
(more work on the business KPIs, or the components) had to be settled. A label-aware
profile of the four train days (2026-12-10, a scratch script, not committed; it tunes
nothing) measured, per KPI family, how many incident windows have k series of the
component deviating at a robust z of 10 within 3 minutes, against quiet windows: CPU 11 of
11 at k = 2 and 3, disk I/O 4 of 4, memory 6 of 7, network 1 of 12 at k = 2, JVM heap 0 of
5. The noise is carried by a few series (per-core CPU, I/O wait, the `sda` disk, IG's
packet counters); with every series of a family, some family agrees in 71% of the quiet
windows of one day. Proposed by Claude, approved by the owner on 2026-12-11.
**Decided**:
- Step 1 (robust z and CUSUM on the business KPIs) is skipped for now; step 2 is next.
- A new algorithm of `service-anomaly-detector`, `robust_z`, reading `metric_container`
  rows only. Its scope is CPU, memory, disk I/O and disk space.
- The list of series is in the experiment file, the same for every component: per family,
  the KPI names (a name ending with a listed entry belongs to the family). CPU:
  `CPU_CPU_CPUUserTime`, `CPU_CPU_CPUCpuUtil`, `CPU_CPU_CPULoad`, `_JVM_CPULoad`; memory:
  `MEMORY_MEMORY_UserMem`, `MEMORY_MEMORY_NoCacheMemPerc`, `MEMORY_MEMORY_CacheMem`,
  `MEMORY_MEMORY_MEMUsedMemPerc`; disk I/O: `LOCALDISK-sdb_DSKReadWrite`,
  `LOCALDISK-sdb_DSKPercentBusy`, `LOCALDISK-sdb_DSKWTps`, `LOCALDISK-sdb_DSKRead`; disk
  space: `_FSUsedSpace`, `_FSCapacity` of every filesystem. One series of each mirror pair
  is listed (utilisation and not idle, used and not free), so two agreeing series are two
  measurements. Disk space is the exception, taken by Claude: its two entries read the
  same quantity, because a family of one measurement could never meet the agreement rule.
- The test: a point is compared with the points of its own series in the trailing window
  before it (event time), centre the median, scale as in `pipelines/src/scoring/visibility.py`
  (1.4826 x MAD; when the MAD is 0, 1.2533 x the mean absolute deviation; when that is 0
  too the series is not scored). A series scores once it was first seen 30 minutes ago and
  has 10 points in its window. A run starts with empty state: nothing is fitted offline.
- The decision: a component is decided faulty when `agreeing_series` series of one family
  have deviated within `agreement_minutes` of the replay clock. One episode per component
  (`grouping.rs`, quiet period 15 minutes), and the detection row names the component.
- The grid, fixed before any is scored, protocol of the 2026-12-10 entry (train and tuning
  day scenarios, "best" is the tuning days' pooled score, no eval day): z limit 10 or 20
  crossed with 2 or 3 agreeing series within 3 minutes, on a 60-minute window; then the
  best of the four with a 30-minute and a 180-minute window.
**Rejected**:
- Step 1 first: it would refine a signal that step 0 showed absent for the CPU, memory and
  disk incidents (no breaching minute), which are 26 of the 43 train incidents.
- Network and JVM heap families in this step: their own series do not move together
  (network 1 of 12 at k = 2, heap 0 of 5). Network is left to step 5; step 0 already finds
  12 of the 15 Tomcat network incidents.
- Every series of a family instead of a list: unusable noise (71% of quiet windows).
- A normal state fitted offline on the train days: more machinery (a version, a table) for
  a first measurement; the empty start costs the first 30 minutes of each day scenario.
- One episode for the whole system, as in step 0: 8 of step 0's misses were absorbed by an
  open system-wide episode, and resource faults are local to a component.
**Open**: the per-kind choice of series rests on 3 or 4 train incidents per kind, so the
list is a guess that the tuning days judge; whether disk space stays (one train incident)
is the owner's call once the grid is scored.

## 2026-12-15: The robust z method can open one episode per component and family

**Problem**: the reading of step 2 (`docs/anomaly-detector.md`, 2026-12-11) found a high CPU
incident on `IG01` (2021-03-10 00:19) hidden by an episode opened 17 minutes earlier on the
same component for a filesystem change: one episode per component is shared by every
family, so the CPU decisions extended it and no row was written. For an on-duty engineer
the open detection said "disk space" while the CPU had since gone wrong. One case.
Proposed by Claude, approved by the owner on 2026-12-15.
**Decided**:
- `robust_z` takes a parameter `episode_key`: `component` (one episode per component, as
  the six experiments of 2026-12-11 were replayed) or `component_family` (one per component
  and family). The grouping rule is part of the experiment (`rca-evaluation`, rule 7), so
  the two are compared as experiments.
- The key may be left out and then means `component`: the six files of 2026-12-11 have
  replay runs and are not edited, and they must keep configuring the method they were
  replayed with. This is the one default of the section, for that reason only; new files
  write the key.
- A fault moving two families of one component then writes two rows; the second is a
  duplicate in the score (counted, not penalised).
**Rejected**:
- Changing the grouping in place with no parameter: the same experiment id would name two
  behaviours, told apart only by the build version.
- A required key: the six replayed files would stop parsing, and editing them changes
  their experiment id.
- Leaving it: the family is what the detection says about the fault; a second fault of
  another kind on the same machine is news to the engineer.

## 2026-12-15: Disk space is detected by a rise of the percentage used, not by the robust z

**Problem**: the robust z method finds no "high disk space usage" incident at 3 agreeing
series in any window (0 of 4 on the seven days, 2026-12-11): a filesystem has two readings
of one quantity, flat most of the time, so the agreement rule cannot be met, and at 2
series a third to a half of the family's detections were one filesystem read twice (159 of
428 train false positives). A label-aware description of the filesystem series of the four
train days (2026-12-15, a scratch script; it tunes nothing) showed: `_FSCapacity` is the
percentage used; the one labelled incident (`IG02`, 2021-03-06) is a single step of
`/tomcat` from 15% to 89%, held 4 to 6 minutes, visible at t0; three unlabelled fills have
the same shape, all to just under 90%. Counted in 81.6 quiet hours: a rise of at least 5
points within 5 minutes fires twice (two of those fills) and at t0 on the incident; a level
of 90 misses all four and a level of 80 fires for good on full disks (`Mysql02`
`/mysqlbak` at 100% all week, `MG01`/`MG02` `/tomcat` filling to 100% on 03-07, unlabelled);
a robust z of 20 on one reading alone fires 357 times. Proposed by Claude, approved by the
owner on 2026-12-15.
**Decided**:
- Inside the `robust_z` method, an optional rule of its own, in the experiment's section
  (`[detector.rise]`): a series whose KPI name ends with `suffix` (`_FSCapacity`) decides
  its component faulty when its value is at least `rise_min` (5 points) above the lowest
  value of that series in the `within_minutes` (5) before it. One reading is enough: no
  agreement, no z, no minimum history beyond one earlier point in those minutes. Its
  detections carry the family `disk_space` and go through the same episodes.
- The `disk_space` family leaves the robust z families of the new experiments. The z keeps
  CPU, memory and disk I/O.
- The three unlabelled fills of the train days are not excluded: an exclusion is a failure
  the users felt on the business KPIs (2026-12-02), so they are scored false positives.
**Rejected**:
- Dropping disk space from the method: the owner wants it found.
- One agreeing series, or a z on one reading: 357 firings in quiet time.
- A fixed level: 90 misses the fault, 80 fires on disks that are simply full.
- A separate algorithm and stage: one experiment configures one algorithm today, and a
  cascade of stages is not built.
**Open**: the rule's values rest on one labelled incident and three look-alikes of the
train days; a slow fill to 100% has no step and stays unseen, which is a real failure
nobody labelled.

## 2026-12-15: Step 4 is a minimum deviation on the memory family, from a spread fitted on the train days; load normalisation is not built

**Problem**: `robust-z-z20-k3-w30-rise5` writes 53 false positives on the train days and 9
on the tuning days. Step 4 of `docs/anomaly-detector.md` planned load normalisation for
them. A reading of the 62 (2026-12-15, offline, a Python copy of the detector that
reproduces every stored row) estimates that load normalisation removes 3 on the train days
and none on the tuning days: the load explains 2 to 3 points of a Tomcat's CPU, the false
positives move 10 to 70. The one lever with a size is a minimum absolute deviation, and
almost all of its cut is in the memory family, where a move of a few hundred of `CacheMem`
against a 30-minute scale of 0.4 to 7 gives a z of 20 to 1000.
**Decided** (proposed by Claude, approved by the owner on 2026-12-15):
- **The rule.** In the `robust_z` algorithm, a series of a listed family deviates only when
  its z reaches `z_min` AND `|value - median|` is at least `spreads` times the series'
  spread in the normal state. Section `[detector.min_deviation]` of the experiment:
  `families` (here `["memory"]`), `spreads`, `normal_state` (a version id). Absent, nothing
  changes: the files already replayed are not edited.
- **The spread** of a series (component, KPI name) is 1.4826 x MAD of its values over the
  days fitted, else 1.2533 x the mean absolute deviation, the constants the detector's
  scale already uses. A series constant on those days has a spread of 0, so no floor.
- **The first normal state.** Migration: `normal_state_version` (version id, kind, days
  fitted on, code version) and `normal_state` (version id, component, series,
  `payload_kind`, JSON payload), as the entry of 2026-11-26 laid out. Payload kind
  `series_spread.v1`: the spread and the number of points. A Python step fits it from
  bronze `MetricContainer`, refuses any day that is not a train day (`DAY_ROLES`) and
  refuses to write an existing version id: a version is immutable once written.
- **The detector** loads the version when it processes the start message. An unknown
  version, or a row that does not deserialize, is an error of the run. A series of a
  listed family with no row in the version never deviates. The evidence of a detection
  carries the spread and the floor of each series.
- **Values**: `spreads` of 0.5, 1 and 2 are replayed, one experiment file each, and the
  choice is made on the tuning days.
**Rejected**:
- Load normalisation as step 4 planned: estimated at 3 false positives of 62.
- The floor on every family: on cpu and disk_io it removes about 3.
- A fixed floor in points on the percentage series (the largest estimated cut): it
  switches off series whose whole daily range is under 1 point.
- Suppressing known clock slots (the 01:00 Tomcat cache drop, 23:55 on `Mysql01`):
  fitted in-sample on the train days, it did nothing on the tuning days.
- A spread recomputed during the replay over a long trailing window: empty at the start
  of a day scenario, and not what was estimated.
**Open**: the estimate loses 3 or 4 found incidents (Tomcat disk I/O faults found only
through a small memory move); making them findable on the disk_io family is not decided.
The train-day results of these experiments are in-sample for the spread; the tuning days
are not. The gain expected on the tuning days (about 3 false positives of 9) is inside the
score's interval.

## 2026-12-16: The minimum deviation at 1 spread on the memory family is the base of the next experiments

**Problem**: three values of `spreads` were replayed (`docs/anomaly-detector.md`, "Step 4").
Every difference with no rule is inside the score's interval, so the replays do not choose.
**Decided** (owner, 2026-12-16, on Claude's recommendation): the next experiments start
from `robust-z-z20-k3-w30-rise5-floor1`. It has the highest score on the tuning days (38.4
against 37.4 with no rule) and on the train days, and 6 false positives against 9 on the
tuning days, for one found incident less.
**Rejected**:
- No rule: 3 more false positives on the tuning days; the incidents it keeps ("high disk
  I/O read usage" on Tomcats) are found through a small memory move, by accident.
- 0.5 spread: no false positive removed on the tuning days. 2 spreads: one more incident
  lost for one false positive.
**Open**: the gain is not shown outside the interval; the disk I/O incidents remain to be
made findable on their own family.

## 2026-12-16: Step 5 detects network faults from the traces: the gap of a call and the share of a tier; the Apaches are deferred

**Problem**: the detector finds none of the 23 network incidents of the tuning days; it
reads no latency signal. A profile of the four train days (2026-12-15, offline, in
`~/.local/state/shelkyr/scratch/step5-latency-profile/`) showed that the traces are
complete (Tomcat server spans equal Tomcat access-log lines within 0.3% a day), that a
call's client span and server span can be told apart by their ids, and that two series
show 11 of the 12 train-day network incidents on their own component, 9 at one minute.
The duration of a callee's spans points at its callers; these two do not.
**Decided** (proposed by Claude, approved by the owner on 2026-12-16): two rules added to
the `robust_z` algorithm as optional sections, on the base
`robust-z-z20-k3-w30-rise5-floor1`. Both write detections of one family (`network`), one
episode per component and family, and judge a minute when the replay clock passes its end.
- **`[detector.edge_gap]`**: for each call, client span duration minus server span
  duration, known when the later of the two is available, on the edge caller > callee.
  Per edge and minute with at least `min_calls` calls, the edge crosses when its mean gap
  reaches `limit_ms`. A component is named when at least `min_edges` crossing edges of the
  minute share it and no other component has as many. A static limit, not a z: the gap is
  1 to 5 ms in normal times and seconds in a fault, so the reference adds nothing.
- **`[detector.tier_share]`**: per minute, a component's share of the server spans of its
  tier (the tiers are lists in the experiment file, operator knowledge like the curated
  KPI list), valid when the tier holds at least `min_tier_spans`; a component without a
  span in a valid minute has a share of 0. It deviates when the robust z of its share
  against its trailing window is at or under minus `z_min`: only drops count.
- **Experiments**: gap alone (500 ms), share alone (z 10), both, both looser (250 ms, z 5),
  both stricter (1000 ms, z 20). The tuning days decide.
**Rejected**:
- Duration by callee (server span mean or p95) and self time: 1 or 2 of the 12 incidents
  for 115 to 307 quiet-time episodes, and the caller is what moves.
- A robust z on the gap: 1,056 quiet-time episodes without a floor; with a floor the z no
  longer matters.
- Container network KPIs: only `TCP-FIN-WAIT` moves, in 5 of the 12, against a constant
  reference.
- The Tomcat access logs: same content as the Tomcat server spans.
**Open**: the Apaches have no spans; their rule (a drop of the access-log line count)
needs bronze's available time of an Apache log line corrected first (the line's timestamp
is the request's start, so it is visible up to its duration too early): a separate
decision. Every threshold here was chosen while looking at the 12 train-day incidents.

## 2026-12-16: The Apaches are detected by a drop of their access-log line count

**Problem**: with `robust-z-floor1-gap1000-share20`, 8 of the 15 incidents still missed on
the tuning days are on `apache01` and `apache02`, which have no spans. On the train days
the two Apache network incidents show as the log line count falling (564 to 127, 9, 5, 0
a minute; 442 to 99, 0).
**Decided** (proposed by Claude, approved by the owner on 2026-12-16, after the bronze
correction of the same day in `storage-layout.md`): an optional section
`[detector.log_count_drop]` of the `robust_z` algorithm. Per listed component and minute
of available time, the number of access-log lines; when the replay clock passes the
minute's end, the component deviates when the median of its counts over the trailing
window is at least `min_reference` and the minute's count is at most `ratio` times that
median. A minute without a line counts 0. Family `network`, same episodes as the other
rules. Experiments on the base `robust-z-floor1-gap1000-share20`: ratio 0.3 and 0.5, both
with a reference of at least 100 lines a minute.
**Rejected**:
- The Apache's share of the two Apaches' lines (the tier share on logs): `apache01` has
  no log on 03-06, so the share is undefined on some days; the count drop covers both
  train incidents.
- Apache request duration from the log (p95): 0 of the incidents for 58 quiet episodes.
**Open**: a log collection that stops (03-04 at 19:06) fires once, as a drop to zero. The
values rest on 2 incidents.

## 2026-12-16: Disk I/O is detected by a rise of the read-plus-write volume, not by the robust z

**Problem**: of the 12 "high disk I/O read usage" incidents of the train and tuning days,
the `disk_io` z family finds 2; 4 more are found through memory, 6 are missed. A profile
(2026-12-16, offline, `~/.local/state/shelkyr/scratch/disk-io-profile/`) shows that
`LOCALDISK-sdb_DSKReadWrite` jumps by a factor of 380 to 23,000 within 6 minutes on all
12, and that the agreement of 3 series is what fails every time: the other `sdb` series
report every 4 minutes on Tomcats and MGs (7 to 9 points in a 30-minute window that needs
10), `DSKRead` has a constant zero reference, and 5 of the 12 are write-dominated. On the
train days the family finds no incident and writes 9 false positives.
**Decided** (proposed by Claude, approved by the owner on 2026-12-16): new experiments drop
`disk_io` from `[detector.families]` and detect it with a second rise rule, the mechanism
of disk space (entry of 2026-12-15): family `disk_io`, suffix
`LOCALDISK-sdb_DSKReadWrite`, a rise of at least `rise_min` within 5 minutes, one reading
enough. The detector accepts several rise rules, each with its own family and suffix; a
file with the single `[detector.rise]` table keeps its meaning. Replayed on the base
`robust-z-floor1-gap1000-share20-apache03` at `rise_min` 20,000 (about 7 times the largest
normal 99th percentile, under the smallest fault peak, 57,000) and 50,000 (above the
nightly Tomcat write at 01:00, 22,000 to 32,000).
**Rejected**:
- Widening the z family (ReadWrite, Busy, WTps, Tps, Bps, CPUWio; 3 agreeing): no code
  change, but it finds 3 of the 4 train incidents through disk series and its false
  positives include moves that are not fault-shaped.
- A longer window or fewer points for the same four series: 3 of 4 on the train days and
  more false positives; nothing fixes the constant zero reference of `DSKRead`.
- A z or a level on `CPU_CPU_CPUWio`: 89 episodes a day on the Tomcats for the z; the
  level fires 43 times on the Apaches and 46 on Mysql and Redis in four days.
- No disk I/O rule at all, which scores best on the train days (estimate 35.7 against
  28.8): the false positives of the rise rule have the shape of the labelled faults (5 of
  them on 03-05) and are very probably unlabelled faults; a detector that ignores them to
  please the score is not what an on-duty engineer needs. The owner's call, made with
  that number in view.
**Open**: a fault on another device (`sdc` on Mysql), or one that grows slowly, is unseen.
The values rest on 4 train incidents.

## 2026-12-16: The log count drop is gated on the Tomcat logs having stopped while the traces go on

**Problem**: a reading of the errors of `robust-z-floor1-gap1000-share20-apache03`
(2026-12-16, `~/.local/state/shelkyr/scratch/step5-errors/`) shows that all 10 false
positives of `log_count_drop` on the seven days, and 2 duplicates, are the log collection
stopping: every log file of a day ends at 23:55 and all logs stop at 19:06 on 03-04
(`docs/bank-dataset.md`), while the spans show the traffic going on.
**Decided** (proposed by Claude, approved by the owner on 2026-12-16): an optional gate in
`[detector.log_count_drop]`. A minute is not judged (it decides nothing) when the
collection looks stopped: the ratio of the gate's log lines (the Tomcat access log on the
Tomcats) to their trailing median is under `gate.ratio` times the same ratio for the
server spans of those components. On the train days that quotient is at most 0.13 at a
log end and at least 0.96 at a real Apache fault or a system-wide failure; `gate.ratio`
is 0.5. Estimate (offline copy that reproduces the 76 stored network rows): the 10 false
positives and 2 duplicates go, no match and no excluded detection is lost.
**Rejected**:
- Gating on the Tomcat log alone (its ratio under 0.5): it also drops 12 excluded
  detections, hiding 3 of the 5 unlabelled failures of the tuning days.
- Silencing fixed clock times (23:55): a rule learnt from the dataset's file layout.
- Changes aimed at the 7 network misses (share z 16 or 18, min_calls 8, min_reference
  80, ratio 0.5): each recovers 1 or 2 for as many or more false positives, and they
  are motivated by tuning-day misses.
**Open**: the tuning days were read before the gate was designed, so their column is not
an independent check of it.

## 2026-12-16: The next detector is chosen from two offline studies on the train and tuning days, before any Rust is written

**Problem**: the frozen detector scores 75.2 on the tuning days and 29.8 on the eval days
(`.claude/decisions/evaluation.md`, 2026-12-16): its hand-set thresholds were fitted to the
days they were chosen on. The owner drops the explainer for now ("the detector is way too
bad") and wants every incident found and the false positives reduced. Two directions are
open and each costs days of Rust: a detector that fits its own thresholds (twin
comparison, SPOT thresholds), and a sensitive first stage confirmed by a second signal.
**Decided** (proposed by Claude, approved by the owner on 2026-12-16): both are studied
offline in Python, in parallel, read-only, on the train and tuning days, with every value
computed from data at or before its minute and thresholds fitted on train days only.
- Study A: twin differences (`Tomcat01` against `Tomcat02`, `MG01` against `MG02`...) and
  a limit per series fitted on the train days from its own tail (SPOT).
- Study B: the current detector replayed with lowered thresholds
  (`experiments/robust-z-sensitive-stage1.toml`) as the first stage; the study measures
  which second signal (business KPIs, a twin, a trace rule) confirms its detections.
- Then A+B as a third offline run. Each reports found incidents, false positives and the
  score through `pipelines/src/scoring/detection.py`.
The offline numbers are estimates that rank the options: the one kept is built in Rust and
only its replay gives a reported number. The eval days stay closed.
**Rejected**:
- Building both in Rust in parallel: one writer per tree, and one build would be thrown
  away.
- Opening 03-23 (8 of the 15 eval misses, 15 of the 30 false positives) to read its
  errors first: the owner's call ("not the right answer now"); kept as a later option, as
  long as 03-23 is not opened.
- More tuning of the frozen detector's thresholds: the eval score says it does not
  generalise.
**Open**: which study wins, and whether the three tuning days, already used for some forty
choices, can still separate the options; train and tuning are reported side by side.

## 2026-12-16: The detector is chosen per component: for each component and source, the metric, algorithm and threshold that find its labelled incidents with the fewest false positives

**Problem**: the two offline studies of the entry above are back (reports of 2026-12-16,
scratch `study-a-twins-spot/` and `study-b-confirmation/`): on the tuning days neither a
confirmation stage (74.6), nor SPOT limits and twins (74.1 at best) differ from the frozen
detector (75.2) by more than the interval, and the A+B combination is not run. Both show
that what works depends on the source and the component type (a fitted limit for CPU,
fixed rises for disk, twins for Tomcat and MG but not IG, Mysql or Redis; memory found by
nothing). The owner states the frame: the approach of the Google SRE workbook, with "is
labelled in `record.csv`" in place of "impacts the customer": for each component, each
metric of each source, each algorithm (static or moving) and each threshold, which one
finds the most labelled incidents for the fewest false positives.
**Decided** (the owner, 2026-12-16):
- An offline search per component over (metric, algorithm, threshold), chosen on the train
  days, checked on the tuning days, then validated on the eval days: the day roles of
  `DAY_ROLES` are kept as they are.
- The verdicts stay those of `pipelines/src/scoring/detection.py` (match, duplicate,
  excluded, false positive): no "cascade" category is added.
- The configuration kept is then built in Rust and replayed; only the replay gives a
  reported number.
**Rejected**:
- A "cascade" verdict for an alert on a component during another component's incident
  (Claude's proposal): the owner keeps the existing verdicts.
- Leave-one-day-out over the seven train and tuning days (Claude's proposal): the owner
  keeps train, tuning, eval.
- Moving 03-23 from eval to tuning to read its misses (Claude's proposal, raised twice):
  the eval days stay eval days.
- The A+B combination: neither part shows a gain on the tuning days.
**Open**: a component often has 0 to 2 labelled incidents of a reason on the train days,
so a choice per component can rest on one incident; the search reports how many incidents
each choice rests on, and falls back to the component type where a component has none.
The eval days were scored once (`.claude/decisions/evaluation.md`, 2026-12-16): scoring
them again is the owner's grant at that time.

## 2026-12-16: The detector's target is every incident found and, if possible, no false positive, as an SRE-workbook alert set would give

**Problem**: results were read against the previous score (a gain of a few points), which
let a detector that misses incidents and fires on normal periods pass as progress, and hid
what the owner expects from it.
**Decided** (the owner, 2026-12-16): the detector reflects the alerting practice of the
Google SRE workbook, the result a Prometheus and Grafana set-up would be expected to give:
explicit rules per component, then per metric of each source, each with the algorithm and
threshold that suit that component. The target is all labelled incidents found and, if
possible, no false positive. Where a component has too few labelled incidents of a reason
to choose (0 to 2 on the train days), the rule is set by good sense, what an on-duty
engineer would write, and is the owner's decision. Stated in `CLAUDE.md` ("What the
detector is aiming at") and in `docs/anomaly-detector.md`, section 8.
**Rejected**:
- Judging a change by its gain over the previous score alone.
**Open**: a false positive is a detection that neither the labels nor the exclusions
explain, and the readings of 2026-12-16 show many are real unlabelled faults; whether
"no false positive" is reached by rules or by a longer exclusion list is not decided.

## 2026-12-16: The detector becomes a rule table per component type, its levels fitted on the normal period of the train days

**Problem**: the per-component search (2026-12-16, scratch `per-component-search/`) tried
121,412 rules (metric, algorithm, threshold) on cells of 0 to 3 train incidents: chosen on
train they score 94.9 there and 38.0 on tuning; a random 17-minute normal window already
triggers about 200 rules. Rules cannot be chosen from the incidents. No measured property
(level, size, duration, rise speed, series together, time of day, business KPIs) separates
labelled incidents from fault-shaped false positives in a way that holds on tuning.
**Decided** (proposed by Claude, approved by the owner on 2026-12-16): the rules are the
ones an on-duty engineer would write, per source and component type, with levels placed at
a high quantile of the series' own normal period on the train days, never on incidents:
- CPU, all types: CPU use above its level for 3 readings; JVM CPU load likewise on MG, IG.
- Network, Tomcat and MG: inbound client-minus-server gap above its level for 3 readings;
  share of the tier's server spans under its level for 3 readings. Apache: the frozen log
  count drop with its gate.
- Disk I/O and disk space: the frozen rises (50,000 and 5 points in 5 minutes).
- Memory, all types: non-cache memory percentage rising faster than its normal 5-minute
  rise. JVM OOM on MG and IG: non-heap memory rising faster than its normal rise.
- Mysql memory: no rule (the two train incidents move no memory series).
In Rust: a rule table in the experiment's `[detector]` section and the levels as a normal
state written by a pipeline step on train days, as `series_spread.v1` is. Offline estimate
of the composition without the new memory rules: 47.3 on train (31/43, 20 FP), 71.5 on
tuning (41/50, 9 FP), against 36.4 and 75.2 for the frozen detector whose thresholds were
tuned on the tuning days. The replay on train and tuning days gives the reported numbers;
the eval days need the owner's grant.
**Rejected**:
- Rules chosen per component or per type by the search: 38.0 and 36.3 on tuning.
- A static level on filesystem capacity: about 900 false positives, the disks fill across
  days. A rise at the normal 99.9th percentile for disk I/O: 59 and 68 false positives.
- Heap near its limit for OOM: 0 of 7. GC log lines on Tomcat: 1 of 5 for 20 FP.
- Excluding the unlabelled technical faults (the owner, 2026-12-16): they stay false
  positives.
**Open**: the memory rules also fire without a label about once per component every 2.5
days on train; the tuning days hold 4 memory and OOM incidents and cannot confirm them.
Alerts come later (median 180 s against 60 s). The target "every incident found, no false
positive" is not reached by any method measured: about 41 to 43 of 50 and 10 false
positives on tuning.

## 2026-12-17: The memory rise gets a floor, IG gets a user-CPU rule with one level per type, and the fit leaves out listed abnormal windows

**Problem**: two offline studies on the replays of `rule-levels-v2-memory` (scratch
`tomcat-memory-alerts/` and `ig-rules/`, train days to choose, tuning days to check).
- A 99.9th percentile on a very quiet series is a level too small to matter: `Tomcat04`'s
  `memory_rise` level is 0.34 points of RAM (27 MB), against rises of 30 points for the
  high-memory incidents and 3 to 5 for the OOMs. The memory rules add 25 false positives on
  train and 5 on tuning.
- A normal period that holds an unlabelled fault gives a level on the fault itself: three
  CPU episodes on `IG02` (0.4% of its normal readings, all on the 03-05 local day) put
  its `cpu_high` level at 99.98 against 29.87 on `IG01`, and `jvm_cpu_high` at 74.4 against
  0.75. `IG02` high CPU is found 0 times out of 5 on its own component.
**Decided** (proposed by Claude, approved by the owner on 2026-12-17):
- `memory_rise` fires at the larger of its fitted level and a floor of 2 points, the floor
  being a key of the experiment file (an alert-design choice, visible there), not a fitted
  value.
- On IG, `cpu_high` is replaced by `user_cpu_high`: `CPU_CPU_CPUUserTime` at or above its
  level for 3 readings. Total CPU also counts disk waits. `user_cpu_high` and
  `jvm_cpu_high` get on IG one level for the type, fitted on the pooled normal readings of
  its members, which are twins behind the Apaches.
- The fit step leaves out of a component's normal period the windows of a hand-written
  list of abnormal windows (the three `IG02` episodes). The list is read by the fit step
  only: the scoring does not read it, so a detection there stays a false positive, and the
  exclusions are not widened (decision of 2026-12-16).
- Offline estimates: floor, train 54.1 (38/43, 28 FP), tuning 75.9 (43/50, 9 FP); IG rule,
  train 41.5 (41/43, 45 FP), tuning 75.1 (45/50, 14 FP); against 38.0 and 71.0. The two
  together are not measured before the replay.
- The owner grants one scoring of the eval days for this experiment (2026-12-17), their
  second scoring after the frozen detector's.
**Rejected**:
- A floor of 1 point: same tuning result, 4 more train false positives.
- A hold on the memory rise (8 or 9 false positives fewer, against 16), a longer rise
  window, a higher quantile, a persistence check, a static memory ceiling: each loses
  memory incidents or removes less; the injected memory faults fall back within 5 minutes.
- A hand-set IG level ("user CPU at or above 30%"): same detections, but the JVM level
  then needs a hand value too, and the cause, a normal period that is not normal, can
  reach any component.
- A quantile of 0.995 per type, and a level per type without the cleaning: the level stays
  inside the episodes (CPU 74.4, user 62.1).
- A moving threshold (rolling median and MADs, EWMA) on IG: no gain over a static level.
**Open**: the floor has never met an OOM outside `Tomcat02`, whose level is above it. The
IG rule was chosen among 160 candidates on 8 incidents, with the tuning numbers in view.
The `IG02` packet loss of 03-09 moves nothing on IG. No other component's normal period
has been checked for unlabelled faults.

## 2026-12-17: The detector gets one last pass (`rule-levels-v4`), is then frozen, and the explainer starts; symptoms cannot be its basis on this dataset

**Problem**: after `rule-levels-v3` (train 57.6, 40/43, 29 FP; tuning 79.9, 45/50, 9 FP;
eval 52.3, 38/43, 31 FP) the owner asked whether the remaining false positives are a
tuning problem, an algorithm problem or a missing module, then whether the detector should
alert on symptoms (latency, availability) as the SRE workbook says, leaving CPU, memory
and disk to the explainer. Three offline studies on the train and tuning days (scratch
`false-alerts-v3/`, `sli-ceiling/`, `rule-levels-v4/`; the eval days were not read):
- Of the 38 false positives, 18 look like a labelled incident on every KPI read (disk I/O
  bursts, memory steps, the `IG02` CPU episodes), 14 go with a parameter, 3 with a JVM
  restart, 3 are the same event alerted twice on one component. No margin, duration or
  count of co-moving KPIs separates true from false alerts.
- About 36 of the 93 incidents show on a latency or availability signal beyond chance (48
  seen, about 12 expected by chance): 26 of 35 network faults, 22 of the 58 others. Normal
  latency has a heavy tail (median 33 ms, mean 250 ms, 60-second timeouts), so a mean above
  500 ms holds on 23% of normal minutes. Symptom-only detectors score -44.3 and -10.8
  (hand values, user side) and 16.9 and 3.9 (each series against its own 99.9th
  percentile), and a symptom does not name the faulty component.
- The reference material of the position (the owner's primer, the job description, the
  vendor articles) takes the trigger as given and scores the diagnosis; `record.csv` is the
  list of injected causes, an answer key for the explainer, not a list of alerts.
**Decided** (proposed by Claude, approved by the owner on 2026-12-17):
- The detector stays a table of cause rules: on this dataset the labelled incidents are
  resource faults on one instance of a redundant tier, and most reach no SLI. The target of
  2026-12-16 (every incident found, no false positive) is not reachable here by either
  approach; the result says how far it is.
- One last experiment, `rule-levels-v4`, is `rule-levels-v3` with: one episode per
  component (15 quiet minutes); an inbound gap floor of 500 ms; `tier_share_low` at a
  static level of 0.05 held 3 readings, in place of its fitted level (`MG02`'s was 0); a
  non-heap rise floor of 2 MB; `memory_rise` and `nonheap_rise` silent for 60 minutes after
  a JVM restart (a `JVM_Uptime` point lower than the previous one; IG and MG only); a new
  rule on the Apaches: an Apache's share of the pair's access-log lines at or under 0.20
  for 3 readings while its median share over the 30 previous minutes was at least 0.25.
  Offline estimate: train 70.2 (41/43, 20 FP), tuning 83.8 (46/50, 7 FP), no incident lost.
- It is replayed on the train and tuning days, then the detector is frozen and the
  explainer starts. The explainer may dismiss an alert; how a dismissed alert is scored is
  a metric definition left to the owner.
**Rejected**:
- A symptom-only detector, and symptom alerts with the resource rules as evidence only:
  the second would drop about 41 of the 85 incidents the rules find and gain at most 4.
- A corroboration module (two rules on a component, or two components of the call path,
  within 2 to 15 minutes): keeps at most 13 of 43 train incidents.
- A static CPU level on one reading (80, 90, 95%), alone or beside the fitted level: no
  incident gained, 5 train false positives added; alone it loses the Redis and Apache
  incidents, whose faults stay under 80%.
- A hand-set static filesystem level (80, 85, 90%): 2 to 8 more train false positives
  (`Mysql02` stays above 90%, the MG disks fill). The disk space rise held 3 readings:
  loses 3 of 4 incidents.
- Leaving the abnormal episodes that set a level out of the fit (`Tomcat02` CPU 99.96,
  `Tomcat01` gap 4,225 ms, `apache01` memory rise, 13 episodes in all): each adds false
  positives and gains nothing, the high levels guard against other unlabelled faults. One
  pooled level per type for every twin: loses 3 CPU incidents.
- The callers' latency towards a component (against its own level, against its twin, or
  in place of the gap): more false positives, no incident gained. The Apache 5xx share: it
  appears only inside incidents already found.
- Fitted to one or two alerts or chosen on a tuning day, left out: the CPU level times
  1.05, the memory floor at 2.5, a 30-minute quiet period, the MG JVM CPU level times 1.1
  (3 tuning false positives for the one incident matched by luck, `apache02` latency
  03-10 15:19), the disk space rise held 2 readings (1 false positive for 240 s on one
  incident), the Apache share at 0.30 (the edge of its range).
**Open**: the gap floor and the Apache rule were chosen with the tuning days in view;
without them tuning is estimated at 79.9 (44/50). The restart silence rests on one event
and cannot cover the Tomcats, which report no uptime. Two Apache outages less than 15
minutes apart now make one episode. Whether the eval days are scored again on the frozen
detector is the owner's grant.

## 2026-12-18: The explainer starts as rules over the evidence and the call graph, scored first on a trigger supplied at t0

**Problem**: the detector is frozen on `rule-levels-v4` (entry of 2026-12-17) and
`service-explainer` has no code and no design. Three choices had to be made before a
design: what the explainer is scored on first, whether it may dismiss an alert, and the
method family.
**Decided** (proposed by Claude, approved by the owner on 2026-12-18):
- The explainer is scored first on a trigger supplied at the t0 of each labelled incident:
  the number then measures the diagnosis alone, as the reference material of the position
  does. It is scored end to end, on the detections of the frozen detector, afterwards.
- It may dismiss an alert, as the entry of 2026-12-17 allowed. On this dataset it is the
  one remaining route to fewer false positives.
- The first method is a set of rules over the evidence and the call graph. It is the
  baseline: an LLM (`.claude/decisions/llm-policy.md`) is measured against it afterwards.
**Rejected**:
- End to end first: the detector's misses and false positives would be mixed with the
  errors of the diagnosis, and an incident the detector misses could never be explained.
- An LLM as the first method: its number would have nothing to be read against, and a
  wrong candidate could not be told from a failure of the evidence given to it.
**Open** (the owner's calls, none taken):
- How a dismissed alert is scored, on a true alert and on a false one (a metric
  definition).
- Within the explainer's metric, which is rule 9 of the `rca-evaluation` skill (component
  and reason exact, time within one minute of t0, top-1 and top-k): the k the explainer
  outputs.
- What a supplied trigger carries beyond its time, and where the replay clock stands when
  the explainer reads its evidence.
- The role of the days for the explainer: the eval days have been scored three times for
  the detector.
- The language of `service-explainer` and its API.

## 2026-12-18: The first explainer ranks components by the detector's rule decisions, then by calibrated cause families, and names the reason from a fixed rule table

**Problem**: the explainer's approach (rules over the evidence and the call graph) was
approved on 2026-12-18 without its rules. A study on the four train days (scratch
`explainer-evidence/`, 43 incidents, a trigger at t0 read after 180, 300 and 600 s, 491
control windows of the normal period; no tuning or eval day read) measured what evidence
names the component and separates the reasons.
- A component where a rule of `rule-levels-v4` fired, then the component whose rarest
  cause family is the most unusual against the control windows: the labelled component is
  first on 37, 41 and 42 of 43 at the three waits. By the rarest family alone: 30, 32, 32.
- Callers and the Apaches show symptoms (latency, errors), not causes.
- A hand-written rule table gives the component and the reason first on 32, 36 and 37 of
  43, in-sample; without the detector's rules, 26 and 25 at 180 and 300 s. The constant
  explainer gives 1 of 43.
**Decided** (proposed by Claude, approved by the owner on 2026-12-18):
- The first explainer is Python under `pipelines/src/explainer/`, scored by
  `just score-explainer` on the train and tuning days at the three waits.
- Evidence: the decisions of the frozen detector's rules, computed offline from the same
  settings and normal state as `rule-levels-v4`; and, per component and family of series,
  how unusual the window after the trigger is against the hour before it, calibrated on
  control windows of the normal period of the train days (a new kind of normal state).
- Only cause families (resources, the inbound gap, the tier and log shares, logs of the
  component itself) nominate a component; a latency, error or span-count family never
  nominates its own component.
- The reason comes from a fixed table over the component's evidence, with two splitters:
  heap signs between JVM CPU load and OOM Heap, non-2xx lines on the Apaches between
  packet loss and latency.
- Two variants are logged side by side: with the detector's rule decisions and with the
  calibrated families alone.
- The two rise rules that exist only in Rust (disk space, disk I/O) get a Python form held
  equal to the Rust one by a test.
**Rejected**:
- Ranking by the calibrated families alone as the only variant: 25 of 43 against 36 at
  300 s on train; kept as the second variant because it owes nothing to the detector's
  history.
- A walk of the call graph to move a candidate from a symptom to its cause: not needed on
  the train days, where keeping symptoms from nominating is enough; the graph is constant
  (shares move by about one point a day).
- The disk I/O family as the worst of its series: it never flags, some disk series being
  noisy in normal time; the one series the detector watches does.
**Open** (the owner's calls, after the tuning days): the wait kept (300 s looked sufficient
on train), and the order of the three candidates (the first component with its two
likeliest reasons then the second component, or the first three components). The numbers
above are in-sample, and the tuning days will flatter the variant with the detector's
rules, which were designed with those days in view; the eval days are the clean measure
and need the owner's grant. Without a signal on the train days: MySQL memory before about
600 s, packet loss against latency on MG and the Apaches, an OOM without heap signs.

## 2026-12-18: The explainer's rules variant holds the three rules that existed only in Rust, and its families follow the decision

**Problem**: the review of `59e610e` found the code apart from the entry above in three
places, and the entry itself wrong in one. Three rules of the frozen detector existed only
in Rust, not two: the Apache log count drop with its Tomcat gate had no Python form and was
silently ignored, so the `rules` variant was not the frozen detector. A Tomcat's request
KPIs (error count, times, request count) nominated their component, against "a latency,
error or span-count family never nominates". The disk I/O family was the worst of all disk
series, the form listed as rejected.
**Decided** (by Claude, as fidelity to the approved entry; no tuning number was used):
- The log count drop gets a Python form and a parity fixture read by the Rust test, like
  the two rises; `DetectorRules.of_section` refuses a detector section it does not know.
- The four `Tomcat-Requests_*` series are a symptom family; the disk I/O family is the one
  series the detector's rise rule watches.
- The calibration is refitted as `family-calibration-train-v2`. On train neither change
  lowers the component or the component-and-reason counts at any wait; on tuning the
  `rules` counts are unchanged and the `families` ones move by 2 incidents, inside their
  intervals (`docs/scoring.md`).
**Open** (the owner's calls): `Tomcat-` sessions and threads stay a cause family (busy
threads can be a saturation); `CPUWio` is now in no family; the intermediate normal state
`family-calibration-train-v2-without-a3a4` stays in Postgres until the owner deletes it.

## 2026-12-18: The explainer waits 300 s and gives the first component twice; `rules-v2` fixes two rules before the eval days

**Problem**: `rules-v1` left two choices open (the wait, the order of the three candidates)
and two families of misses on the tuning days at 300 s: 7 of 11 name network latency for a
packet loss, with the right reason as second candidate, and 2 rank first a detector rule
raised for hours before the trigger (`Tomcat02`, 03-09), which says nothing about the new
incident (`docs/scoring.md`).
**Decided** (by the owner, 2026-12-18):
- The wait kept is 300 s. The three waits are inside each other's intervals; 300 s is the
  best count on tuning and sufficient on train.
- The candidates are the first component with its two likeliest reasons, then the second
  component (48 of 50 in the top 3 on tuning, against 41 for three components).
- One pass, named `rules-v2`, changes the rule that separates packet loss from latency and
  the rank of a rule already raised well before the trigger. Each change is designed and
  checked on the train days first, then measured on the tuning days. `rules-v1` stays
  runnable: the comparison on the same days is the evidence.
- The tuning number of `rules-v2` is a number chosen on the tuning days and is reported as
  such; the eval days, not read, are the clean measure and need the owner's grant.
- The normal state `family-calibration-train-v2-without-a3a4` stays in Postgres.
**Rejected**:
- Going to the eval days with `rules-v1` as it is: its two families of misses are known
  and cheap to try, and the eval days are scored once.
- More than one pass on the tuning days: each pass makes the tuning number less clean.
**Open**: the two smaller misses (two rules at once, a near tie) are not part of this pass.

## 2026-12-19: `rules-v3` estimates the onset of the incident, states it as the candidate's time and reads from it

**Problem**: behind the real detector a detection comes a median 180 s after t0, and
`rules-v2` takes the detection time for the onset. Its candidate time is then right on 8 of
43 train and 6 of 50 tuning incidents, and 7 of the 9 incidents right at the
supplied-trigger stage and wrong end to end are lost to the position of its intervals: the
first minutes of the incident fall out of the judged window and into the reference, and
the later window holds the recovery (`docs/scoring.md`, the end-to-end stage).
**Decided** (by the owner, 2026-12-19, on Claude's proposal):
- `rules-v3` is `rules-v2` plus an estimate of the onset, made from the telemetry known at
  the read limit. The onset is the candidate's time, and the judged window, the reference
  and the standing-rule test are placed from it instead of from the trigger. The read
  limit stays the trigger time plus the wait: nothing later is read.
- The estimate is chosen on the train days only, among simple forms (the study of
  2026-12-19 had the first reading of the deciding rule's run and a fixed shift at 23 of 41
  within a minute, against 8 for the detection time), and fixed before the tuning days are
  read. It is then measured once on the tuning days, at both stages. `rules-v1` and
  `rules-v2` stay runnable and unchanged.
- The explainer dismisses no detection: on train its evidence does not separate false
  positives from matches (a lone disk I/O rise, the best rule found, loses 5 matches for 2
  false positives on tuning).
**Rejected**:
- A dismissal rule now: above.
- Shortening the wait after a detection without moving the reference: the incident's
  first minutes stay in the reference.
- Choosing the estimate with the tuning days in view: one read of them per version.
**Open**: the tuning number of `rules-v3` is again a number of a version designed after
reading tuning misses (the end-to-end ones); the eval days stay the clean measure.

## 2026-12-22: The LLM explainer is one call over evidence that code selects, tried alone and as a reviewer of `rules-v3`

**Problem**: the explainer's baseline is measured (`docs/scoring.md`) and an LLM was to be
compared with it (2026-12-18, "The explainer starts as rules"). End to end on tuning
`rules-v3` is right on component and reason for 42 of the 46 detected incidents: a perfect
LLM would gain 4, too few to show a difference.
**Decided** (by the owner, 2026-12-22, on Claude's proposal; models and spending:
`.claude/decisions/llm-policy.md`, same date):
- One call per trigger, behind the same `Explainer` contract, read limit and wait (300 s).
  Code builds the evidence: how unusual each metric family is per component, the most
  unusual ones minute by minute, the slowed calls, the log templates that changed.
- Two modes. **Alone**, first: no rule of the detector, no candidate of `rules-v3`, no
  reason table; read against the `families` source of `rules-v3`, to be scored for it.
  **Reviewer**, second: the same evidence plus the fired rules and the candidates of
  `rules-v3`; read against `rules-v3`, as incidents gained and lost.
- The answer is constrained to a schema: three ranked candidates from the closed lists, a
  start minute, a confidence, the ids of the evidence lines. Code checks the citations and
  counts the ones that fail.
- The model also says whether it doubts the alert. It is logged and not applied: every
  answer has candidates, so nothing is dismissed (2026-12-19). This departs from rule 10 of
  the `llm-inference` skill, where "no root cause found" is a valid output.
- The dataset is public and may be in a model's training data: times are relative to the
  trigger, no date is given, and a run on train with the component numbers swapped checks
  that the answers follow the data.
- At most three prompt versions, chosen on train; then each mode once on tuning, with three
  repeats. No eval day. The prompt is not written from the misses of the eval days.
- The reviewer replaces `rules-v3` only if it gains more incidents than it loses on train and
  on tuning. Otherwise `rules-v3` stays.
**Rejected**:
- An agent with tools: dearer, harder to check; tried only if one call is not enough.
- Raw telemetry in the prompt: too long, and the selection is what code does well.
- The reviewer mode only: it could copy the answer it is given and show nothing of the LLM.

## 2026-12-22: `llm-v2` goes to the tuning days alone; no third prompt, and the reviewer stops on train

**Problem**: on train (in-sample, `docs/scoring.md`), `llm-v2` alone is right on component and
reason for 33, 35 and 35 of 43 incidents (families only: 28; `rules-v3`: 37). The reviewer
gains 0 incidents over `rules-v3` in each repeat and loses 2, 0 and 2.
**Decided** (by Claude, before any tuning number of an LLM explainer exists; the owner can
reopen it):
- `llm-v2` is the prompt of the tuning measurement, unchanged: alone, three repeats, once at the
  supplied stage and once end to end, against `rules-v3 --source families` on the same days.
- `rules-v3` is not replaced by the reviewer: the rule of the first entry of this date asks it to
  gain more than it loses on train and on tuning, and it fails on train. Its tuning run is left
  out: no result of it could change the choice.
**Rejected**: a third prompt version: five of the misses are shared with `rules-v3`, and more text
written from the same 43 incidents would mostly fit them more closely.

## 2026-12-22: `rules-v3` stays the explainer; the LLM comparison ends with the local model

**Problem**: measured once on tuning, end to end (`docs/scoring.md`), `llm-v2` alone is right on
component and reason for 40, 38 and 39 of 50 incidents, `rules-v3` for 42; per repeat the LLM
gains 2 incidents over it and loses 4 to 6.
**Decided** (by the owner, 2026-12-22): `rules-v3` stays the explainer. The hosted comparison with
Claude Opus 5.6 is dropped for its cost: it replaces that part of the entry "The explainer runs on
Qwen3.8 27B INT4 locally" of `.claude/decisions/llm-policy.md`. The LLM code stays runnable.
**Rejected**: the LLM as the explainer: not better, needs the GPU for about two minutes an alert,
and changes its first answer between repeats on 26 of the 80 alerts.

## 2026-12-22: `rules-v4` reads FIN-WAIT connections on the Apaches and looks for an earlier onset

**Problem**: end to end, `rules-v3` has the cause right and the time wrong on 11 of 43 train and 11
of 50 tuning incidents, most of them 2 to 4 minutes late, and names 5 packet losses latency (1
train, 4 tuning), 4 of them on the Apaches, whose calls have no caller's span to read.
**Decided** (by the owner, 2026-12-22, on Claude's proposal; the forms below are Claude's, written
before any code):
- **Packet loss on an Apache**: its TCP FIN-WAIT connections above their usual range in at least 3
  readings of the judged window is a sign of loss, beside the Apache errors. Not applied where the
  spread of the slow calls decides: on Tomcat a latency also raises FIN-WAIT.
- **Onset**: from the run of the rule that decided, walk back to where its series left its usual
  range. The form is chosen on train; one without a fitted constant is preferred, and any constant
  is checked by leaving one day out. The bounds of `rules-v3` stay (not after the trigger, at most
  15 minutes before).
- `rules-v1` to `rules-v3` keep their results. The detector stays `rule-levels-v4`.
- Each change is judged alone, then both. A change is kept only if it gains more incidents than it
  loses on train and on tuning: component and reason for the first, all three elements for the
  second, with no loss on component and reason. Tuning is scored once, after the forms are fixed;
  every result is also given per day.
**What it cannot show**: the FIN-WAIT sign was found on train and tuning incidents together (10 on
the Apaches: 5 of 6 losses, 0 of 4 latencies), and the eval days are spent. A gain is one on known
days. No eval day is scored.
**Rejected**: reopening the detector for the 6 undetected incidents now: a Rust change, new
replays and a risk of false alerts; it can follow.
