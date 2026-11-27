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
