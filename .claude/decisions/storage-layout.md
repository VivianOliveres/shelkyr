# Storage layout

## 2026-11-27: Bronze of the Bank dataset: event-time partitions, source column names, labels apart

**Problem**: the normalisation step from `raw/Bank/` to `bronze/Bank/` fixes a layer
contract that the replayer and every later dataset read.
**Decided** (proposed by Claude, accepted by the owner):
- Four telemetry datasets under `bronze/Bank/` (`metric_app`, `metric_container`,
  `log_service`, `trace_span`), one file per dataset and per day.
- **A partition holds the rows whose event time falls in its day** (the partition
  timezone), whatever source directory they came from: the replayer reads a time window
  and must find it in the partitions of that window.
- The source column names are kept; one column is added, `event_time` (UTC, millisecond
  precision), converted from the source timestamp whose unit is detected per file.
- Rows are sorted by event time, then by the natural key. Nothing is dropped or derived:
  log lines stay raw.
- Exact duplicates are removed and counted; two different rows with the same natural key
  fail the step.
- The incidents of `record.csv` go to `bronze/labels/Bank/incident/`, outside the prefix
  the replayer reads. `query.csv` is not ingested: Shelkyr does not use the OpenRCA task
  formulation, and the file stays in `raw/`.
**Rejected**:
- One partition per source directory: a directory can hold rows of the day before or
  after, so a window read would miss them or need the neighbouring partitions.
- Renaming `cmdb_id` to `component` in bronze: bronze stays comparable with the OpenRCA
  paper and code; the renaming can happen in the message schema.
- Log templates or call edges in bronze: derived data, a later dataset.

## 2026-11-27: Bronze carries an availability time; partitions and order follow it

*Supersedes, in the entry above, "a partition holds the rows whose event time falls in its
day" and "rows are sorted by event time". The rest of that entry stands.*

**Problem**: two kinds of rows describe something that ends after their timestamp. A span
carries its start time and a `duration` only known when it ends; a business KPI row
describes a minute. Published at their timestamp, they show a consumer a little of the
future. The first plan computed the publication time in the replayer and needed a rule for
rows that became available after the end of the replayed window.
**Decided** (computing it in the normalisation step is the owner's idea; the partitioning
by that time was added by Claude and accepted):
- Every telemetry dataset of `bronze/Bank/` gets a column `available_time` (UTC,
  millisecond precision): the instant a consumer could first have known the row.

  | dataset | `available_time` |
  |---|---|
  | `trace_span` | `event_time` + `duration`, read as milliseconds |
  | `metric_app` | `event_time` + 1 minute |
  | `metric_container`, `log_service` | `event_time` |

- A partition holds the rows whose `available_time` falls in its day, and rows are sorted
  by `available_time`, then by the natural key. Reading consecutive partitions gives the
  order of the stream; a time window selects on `available_time`, so no row is dropped at
  its edge.
- `event_time` is kept unchanged. The replay clock, the detection time and the detection
  delay are in `available_time`.
- `duration` is in milliseconds: profile of 2026-11-27 in `docs/bank-dataset.md`.
- The minute added to a business KPI row is a choice. The data does not tell whether its
  timestamp marks the start or the end of the minute (the traces are too small a sample of
  the requests to line up with the counts). With one minute added, the worst case is a row
  seen one minute late: delays are pessimistic, nothing leaks.
**Rejected**:
- Publishing at `event_time` and recording the leak as a limit: delays optimistic by an
  unknown amount.
- Computing the time in the replayer: offline code reading bronze (fitting a normal state)
  would not see the same rule, and a window needed a "drop and count" rule at its end.
- The name `ingested_time` (the owner's first proposal): in a lake it reads as the time
  the pipeline loaded the row. The owner chose `available_time`.
- Sorting by `available_time` inside event-time partitions: a span that ends after
  midnight would sit in the day before the one a reader looks in.
