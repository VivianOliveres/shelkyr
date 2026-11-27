---
paths:
  - "pipelines/**"
---

# Data engineering

For every step that reads or writes a dataset, and for **any producer → consumer →
delivery chain** whatever its format: the Bank CSV files turned into Parquet, the features
a detector trains on, the detections and candidates a backtest scores, a report.

Stack: Polars, Parquet on an S3-compatible store, layers `bronze/ silver/ gold/ ml/`.

## The source: a frozen dataset, replayed

- The dataset (`docs/bank-dataset.md`) is copied once, byte for byte, from
  `SHELKYR_BANK_DATASET_DIR` to `raw/Bank/` in the bucket; the local files are never
  modified, and every later step reads the bucket. `bronze/Bank/` is its normalised form in
  Parquet, one partition per day of available time, ready for the replayer: explicit types,
  timestamps in UTC in one unit (the unit of the trace timestamps changes between days),
  rows sorted by available time. Nothing is dropped or aggregated there; the one derived
  column is `available_time`.
- A source day is a UTC+8 day and so is a partition (the partition timezone of the path
  builder); timestamps inside the data are UTC. Never derive a day from a UTC timestamp by
  hand: `storage.paths.partition_date`.
- One day of traces is millions of rows: `scan_csv` / `scan_parquet`, one partition at a
  time, with the projection and the time filter pushed down. Never `read_csv` a trace file.
- **A dataset that a detector or an explainer reads during a replay carries its event
  time, and the reader filters on the replay clock.** A feature computed over a whole day
  (a daily mean, a per-series normalisation, a template count) leaks the future into every
  row of that day: compute it over a trailing window, or on train days only. The rules are
  in the `rca-evaluation` skill.
- `record.csv` and `query.csv` are labels: they are ingested to their own datasets, outside
  the prefix the replayer reads, and no feature dataset joins them.

## Use the shipped mechanisms: they hold most rules

| need | code (`pipelines/src/`) | what it enforces |
|---|---|---|
| a path | `storage/paths.py` | layers, day partitions, the one partition timezone |
| a dataset | `storage/datasets.py`: `DATASETS`, `build_frame` | full schema, natural key, required columns, event or ingestion time, late-data window |
| any Parquet IO | `storage/s3_client.py`: `S3Client` | validation and sort by natural key on write; named files, never a bare directory; `read_days` refuses a missing partition |
| replacing a partition | `S3Client.backup_and_rollback` | prior files restored when the write fails |
| a join, a cast, a total | `storage/frames.py`: `checked_join`, `cast_counting_nulls`, `check_control_total` | declared cardinality and row counts; nulls a cast created; source total equals output total |
| concurrency | `storage/locks.py`: `step_lock` | one run per (step, partition) |
| a step's CLI | `steps/cli.py` | `--start-date`, `--end-date`, `--dry-run` |

A new step copies the shape of `steps/backfill_example.py`, a gate that of
`steps/gate_example.py`. The `dataset-io` lint (pre-commit) rejects Parquet IO outside
`S3Client`, a frame join without `validate=`, and per-row Python functions
(`map_elements`, `map_rows`). A local work file carries
`# dataset-io: local-artifact - <what it is>`; the other two are silenced with
`# dataset-io: allow - <reason>`.

## What the code cannot hold

**Idempotency**
- A re-run on the same inputs gives an identical result: fetch and build first, touch the
  partition last, delete the files of the prior run before writing, deterministic filenames.
- **An empty source is a choice the step states** (`EmptySourcePolicy`): keep the prior
  output, or clear the partition. A failed fetch always keeps it.
- A step that sends, notifies or mutates a database claims a per-destination sentinel row
  first, so a re-run repeats nothing.
- Incremental state (a cursor, a watermark) is written after the output, never before.
- A step others wait on writes its `_SUCCESS` marker last; "is it done?" reads the marker.

**Layers and datasets**
- Bronze is never modified in place. Silver reads every bronze file of the partition and
  deduplicates by the natural key. Gold reads silver only. An `ml/` path referenced by
  production is never overwritten.
- One dataset per partition prefix: a different projection of the same rows gets its own
  root, never a second basename family in the same prefix.
- Schema evolution adds nullable columns only; a type change is a new dataset. The registry
  changes in the same commit as the projection.
- Late data: a step reprocesses the window its dataset declares, not only "yesterday".

**Polars**
- Read lazily (`scan_parquet`) and filter early so predicates and projections are pushed
  down.
- Dedup at every layer, even if upstream looks clean: sources overlap at pagination
  boundaries and on retries.

**Consumers and delivery**
- A right producer with a consumer that never read it is the recurring failure. Grep every
  reader of the field or dataset you change, and assert on the FINAL artifact of the chain
  (the delivered row, the rendered file), not on an intermediate hop.
- An exclusion flag (`is_active`, a suppression list) is filtered by every query that
  selects recipients, and a test asserts it.

**Failure**
- Retry transient errors (429, 5xx, timeouts) with backoff; fail loudly on the others; never
  leave partial output.
- A fail-open gate fails open for its WHOLE envelope (loading and scoring), treats NaN,
  infinite and null scores as failures in the documented direction, and logs an `ANOMALY:`
  line with the ungated row count that also reaches the step's stats. A fail-closed gate
  mirrors this. The direction is written in the docstring and the failure path is tested.
- A downloaded artifact goes to `.part`, is verified, then renamed: a cache gated on
  `exists()` is poisoned for good by one truncated download.
- Logs carry paths, date ranges and counts, never rows.

## Before writing: answer in one line each

1. Which datasets do I write (registry entry, natural key, time semantics), and which files
   read each field I change?
2. What does a re-run on the same dates do, including an empty source and a failed fetch?
   Any side effect, and its sentinel?
3. Which upstream partitions do I read, and what happens when one is missing?
4. If a detector or an explainer reads it: what is the event time of each row, and can a
   row hold information from after that time?

## Delivery evidence

5. Two consecutive runs on one partition: the file list and row counts after each.
6. The control total and the per-stage row counts, from the log.
7. The named tests for: re-run, duplicates, each empty-source branch, failed fetch, an
   optional field absent in every row; the final artifact for a chain; the failure path
   for a gate.
8. `just lint` and `just test`, with their output.
