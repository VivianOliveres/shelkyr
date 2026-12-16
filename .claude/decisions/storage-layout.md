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

## 2026-12-16: An Apache access-log line is available at its timestamp plus its duration

*Amends, in the entry of 2026-11-27 on the availability time, the row "`log_service`:
`event_time`" for the Apache access log only. The rest of that entry stands.*

**Problem**: the timestamp of an Apache access-log line is the start of its request, and
the line carries the request's duration: it cannot have been written before the request
ended. Measured on the train days (2026-12-15) by matching requests of 5 s or more to IG
root spans: 1,132 lines sit on the request's start second and 44 on its end second. For
the Tomcat access log it is the reverse (3,057 of 3,067 on the end). With `available_time`
equal to `event_time`, a consumer of the replay sees an Apache line up to its duration
too early (99th percentile 60 s): pollution for any detector reading those lines. None
read them until now, so no earlier result is affected.
**Decided** (proposed by Claude, approved by the owner on 2026-12-16): for the rows of
`bronze_bank_log_service` that are Apache access-log lines, `available_time` is
`event_time` plus the duration read from the line; every other log keeps `event_time`.
The rule stays in the one definition, `bank_availability_delay`. A line whose duration
cannot be read keeps `event_time` and is counted by the step. Bronze `log_service` is
normalised again for every dataset day, the eval days included: it is a mechanical rewrite
by one rule, nothing of those days is scored or looked at beyond the step's counts.
Partitions and order follow the new time, as the 2026-11-27 entry says.
**Rejected**:
- Correcting it in the detector: the replay would still publish the line too early, and
  every other consumer would have to know.
- Leaving the eval days on the old rule: two rules in one dataset.
**Open**: MySQL slow-log lines carry `SET timestamp=` (the query's start); not checked.

## 2026-12-16: A span of a component whose clock ran behind is available later by the measured offset

*Amends, in the entry of 2026-11-27 on the availability time, the row "`trace_span`:
`event_time` + `duration`" for the components and days listed in code. The rest stands.*

**Problem**: on 03-04 the span timestamps of the docker hosts run about 5 minutes 20
seconds behind those of their MG callers (measured on 2026-12-16 from the calls
themselves: MG01 321.0 s, MG02 318.4 s; IG, Tomcat and MG agree with each other within
0.1 to 2.5 s, and the six other train and tuning days are within milliseconds). With
`available_time` = `event_time` + `duration`, a replay of that day shows a docker span
about 5 minutes before the call it belongs to: pollution for any reader of those spans.
**Decided** (the owner asked for the fix on 2026-12-16; the method is Claude's):
- `available_time` of a span = `event_time` + `duration` + the clock offset of its
  component on its day, zero unless listed. The offsets are a small table beside the one
  rule (`bank_availability_delay`), each entry a component, a day and an offset in
  milliseconds.
- An offset is measured from the data alone, no label: over the calls from a component
  whose clock agrees with the others to the skewed one, the median of client start minus
  server start, rounded up to the next second (at worst late, never early). It is listed
  only when it is stable over the day; a clock that drifts is reported, not corrected.
- Every dataset day is measured, the eval days included (a measure of timestamps only),
  and every day with an entry is normalised again for `trace_span`.
- `event_time` stays what the source says: the correction is on when the row can be
  known, not on what it claims.
**Rejected**:
- Correcting `event_time`: it would rewrite what the source says, and nothing reads a
  span's event time to decide.
- Leaving it: no current rule depends on it (a call's gap is a difference of durations,
  and both docker twins shift together in the share), but the next reader of docker spans
  would see the future.
- Dropping 03-04's docker spans: loses real telemetry.

## 2026-12-16: The span clock offset is keyed by component and stamped interval, at the largest measured offset

*Supersedes, in the entry of the same day "A span of a component whose clock ran behind
is available later by the measured offset", the key (component, day), the median and
"a clock that drifts is reported, not corrected". The rest of that entry stands.*

**Problem**: the measure on all ten days (2026-12-16, timestamps only,
`~/.local/state/shelkyr/scratch/span-clock-offset/`) contradicts the model of that entry.
The four docker hosts are out of step with every other component from the first span of
03-04 until a clock change at 10:52:20 local on 03-05 (their last skewed stamp is between
10:52:14.4 and 10:52:18.7, their first healthy one between 10:52:20.5 and 10:52:21.2),
not for one day; a day median lists nothing for 03-05, where 150,955 docker spans are
still skewed. The offset drifts steadily, +0.19 s an hour, the same for the four hosts:
318.3 s to 324.9 s against MG01 over the interval. At the change it is the stamps of IG,
Tomcat and MG that step back and the business KPIs follow those: the bulk of the stream
is on one clock and the docker spans are the ones out of step, whichever clock was right.
No other day shows a skew, the eval days included.
**Decided** (by Claude, under the owner's request to fix the skew; reported to the owner):
- The table beside `bank_availability_delay` is keyed by component and an interval of the
  span's own `event_time`. Entries: dockerA1, dockerA2, dockerB1, dockerB2, every span
  stamped before 2021-03-05 10:52:20 UTC+8, offset 325,000 ms.
- 325 s is the largest hourly median against the caller furthest ahead (MG01, 324.86 s),
  rounded up: never early. A docker span is then late by at most 6.7 s (at 03-04 00:00),
  shrinking to about 0.1 s at the change, and 2.6 s more against MG02.
- 03-04 and 03-05 are normalised again for `trace_span`, and 03-03 if its partition
  holds docker spans.
**Rejected**:
- Per-hour entries or a linear offset per host: late by 1 s or less, for about 140 table
  rows or a second rule shape, to gain a few seconds on spans no rule reads the time of.
- One entry per day (323 s for 03-04, 325 s for 03-05): 03-05 still needs an end bound.
- Leaving it: about 5 minutes of pollution on the docker spans of a day and a half.
**Open**: before the change, IG, Tomcat and MG also disagree with each other by up to
2.5 s on 03-04 (in 4 pairs, 93% of server spans are available before their client's
start); not corrected. Whether the labels of 03-04 follow the bulk clock was not checked
here (no label was read); the detection delays of 03-04 are of the same size as the other
days', which says they do.
