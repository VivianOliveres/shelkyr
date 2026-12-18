# The OpenRCA Bank dataset

A profile made on 2026-11-25 by reading the files. The dataset is frozen, so these facts
should hold; when a file disagrees with this page, the file wins and this page is corrected.
Counts marked "one day" were measured on `2021_03_05` only, which is a half-volume day
(see "The day without incident").

What the OpenRCA paper says is marked *(paper)*; the rest was measured.

Source: [OpenRCA](https://github.com/microsoft/OpenRCA) (ICLR 2025). Location: the
directory `SHELKYR_BANK_DATASET_DIR` names (`infra-local/.env.example`). About 25 GB of CSV. It is a
read-only input: nothing is written, renamed or deleted under it.

## Layout

```
Bank/
  record.csv                      the incidents (labels)
  query.csv                       the OpenRCA tasks built from the incidents
  telemetry/<YYYY_MM_DD>/
    metric/metric_app.csv         business KPIs per service
    metric/metric_container.csv   infrastructure KPIs per component
    log/log_service.csv           log lines
    trace/trace_span.csv          spans
```

Ten telemetry days: 2021-03-04, 05, 06, 07, 09, 10, 12, 23, 24, 25. Each directory also
holds a macOS `.DS_Store` file: ignore it.

## Time

- **One directory is one UTC+8 day** (Asia/Shanghai): `2021_03_04` starts at epoch
  1614787200, which is 2021-03-04 00:00 at UTC+8 and 2021-03-03 16:00 UTC.
- `record.csv` gives both forms: `timestamp` is epoch seconds (UTC), `datetime` is the same
  instant written as UTC+8 wall time without an offset. `query.csv` speaks in UTC+8 wall time.
- **Units differ by file and, for traces, by day**: metrics and logs are in epoch seconds.
  Traces are in epoch **milliseconds** from 2021-03-04 to 2021-03-12 and in epoch
  **seconds** on 2021-03-23, 24 and 25. Detect the unit from the magnitude of the value,
  per file, and fail on anything else.
- A file can start a little before its day and end after it: the directory name is not a
  filter. Measured on 2026-11-27: always within one day of the directory. `metric_app` has
  11 rows at 23:59 of the day before in most directories; `trace_span` has from 2 to 1,028
  rows before (`2021_03_09` starts at 19:44 the evening before) and `2021_03_04` runs
  14,222 spans past midnight. Metrics of containers and logs never leave their day.
- Trace timestamps in seconds (03-23, 24, 25) give many spans the same instant: their order
  inside a second is not known.

## Labels

`record.csv`: `level, component, timestamp, datetime, reason`. 136 incidents.

- `level` is always `pod`.
- 14 components carry incidents: `apache01-02`, `IG01-02`, `MG01-02`, `Mysql01-02`,
  `Redis01-02`, `Tomcat01-04`. The distribution is uneven (from 1 incident for `Redis01` to
  19 for `Tomcat01`).
- 8 reasons: high CPU usage (33), network packet loss (32), network latency (27), high
  disk I/O read usage (19), high memory usage (10), JVM Out of Memory (OOM) Heap (7), high
  disk space usage (5), high JVM CPU load (3).
- Incidents per day: between 10 and 21 on nine of the ten days. **2021-03-05 has telemetry
  and no labelled incident**, but it is a half-idle day (below).
- `timestamp` is on the minute. Only the start is labelled: there is no end time, no
  duration and no list of affected services.

`query.csv`: `task_index, instruction, scoring_points`. 136 tasks. Each gives a half-hour
window and asks for some of: the root cause time (correct within one minute), the component,
the reason. This is the OpenRCA formulation of the problem; Shelkyr's own metrics are
defined in the `rca-evaluation` skill.

## Where the incidents come from *(paper)*

- The telemetry comes from the AIOps Challenge series. OpenRCA kept a subset of the
  original failure records: it downsampled the larger datasets, then three engineers removed
  every record whose root cause they could not confirm on the telemetry of the root cause
  component, whose labelled time was not the first anomalous point, or whose telemetry was
  missing (412 records down to 335 over the three datasets).
- **So the telemetry holds failures that `record.csv` does not list.** A detection outside
  every labelled window is not proven false: it may be a removed failure. Nothing in the
  dataset says where those are.
- Each failure is independent and has one root cause. When two fall in the same half-hour
  they are two failures that happened one after the other, not one failure seen twice: 26
  of the 136 tasks of `query.csv` announce two failures and expect both, in order.
- The engineers checked the root cause component only, mostly on the KPIs of the resource
  the reason names; for some memory failures of this dataset they needed the business KPI
  `mrt` and the logs. The OpenRCA README adds that network failures usually cannot be
  identified from KPIs alone.

## The day without incident

2021-03-05 is not a normal day of traffic: it has about half the business KPI rows and a
fifth of the spans of the other days. From 00:05 to 09:22 (UTC+8) there is no request at
all (no business KPI, no span, a dozen log lines an hour), and the traffic stays low until
the evening. Container metrics are present all day. The neighbouring incidents are not the
reason: the last one of 03-04 is at 22:25 and the first one of 03-06 at 00:53.

## Telemetry

| file | columns | one day |
|---|---|---|
| `metric_app.csv` | `timestamp, rr, sr, cnt, mrt, tc` | about 6,000 rows; 11 services `ServiceTest1..11` in `tc`; one row per service per minute **when there is traffic**: that day has a hole of about nine and a half hours in every service |
| `metric_container.csv` | `timestamp, cmdb_id, kpi_name, value` | about 1.26 million rows; 18 components; 374 KPI names |
| `log_service.csv` | `log_id, timestamp, cmdb_id, log_name, value` | about 450,000 rows |
| `trace_span.csv` | `timestamp, cmdb_id, parent_id, span_id, trace_id, duration` | about 5.4 million spans in 280,000 traces; 0.5 to 2.6 GB of CSV per day |

- `metric_app`: `rr` and `sr` are rates in percent (response and success), `cnt` a request
  count, `mrt` a mean response time. These are the symptom-side series.
- `metric_container`: long format, one row per (component, KPI, time). **Sampling is
  irregular**: most series step every 60 or 120 seconds, others every 3 to 60 minutes, and a
  few KPIs have a single point in a day. The 18 components are the 14 above plus the hosts
  `dockerA1-2` and `dockerB1-2`.
- `log_service`: `log_name` is one of `gc`, `localhost_access_log`, `catalina` and
  `localhost` (Tomcat; the last two on some days only, measured on 2026-12-16),
  `apache_access_log`, `slow` and `error` (MySQL). `value` is the raw line. Not every
  component logs: Redis, IG, MG and the docker hosts have no log.
- `trace_span`: `cmdb_id` is the component that emitted the span; the root span's
  `parent_id` is its own `span_id` (`TraceSpan::is_root` in the detector; measured on
  2026-12-18: 639,134 such spans on 03-04, one per trace in all but 1,211 of the 640,345
  traces). A span whose `parent_id` matches no `span_id` is not a root but a span that
  lost its parent: 5,462 on 03-04 and 2,295 on 03-06, client, internal and callee spans. 12 components emit spans
  (Tomcat, MG, IG and the docker hosts); Apache, MySQL and Redis emit none, so the call
  graph built from traces does not contain them.

## Keys and duplicates

Measured on 2026-11-27 over the ten days, and enforced by the normalisation step:

| file | natural key | duplicates |
|---|---|---|
| `metric_app.csv` | `timestamp`, `tc` | none |
| `metric_container.csv` | `timestamp`, `cmdb_id`, `kpi_name` | none |
| `log_service.csv` | `log_id` | none |
| `trace_span.csv` | `span_id` | 5,585 exact duplicate rows, on 03-10, 03-12, 03-23, 03-24 and 03-25 |
| `record.csv` | `timestamp`, `component` | none |

No key repeats across directories, and no column of any file holds a null. Row totals:
130,743 business KPI rows, 12.2 million container metric rows, 21.4 million log lines and
214.3 million spans once the duplicates are removed.

`bronze/Bank/` is the normalised form (`.claude/decisions/storage-layout.md`): partitioned
by `available_time`, so small span partitions exist on days without a directory (03-08,
03-11, 03-22: up to 303 spans; 03-03 held 16 docker spans and is empty since 2026-12-16,
below). The business KPI rows at 23:59 become available at midnight and sit in the next
day. Measured on 2026-11-27: 943 spans and 99 business KPI rows sit in a later day than
their event time; no row lands after 03-25. Since 2026-12-16 an Apache access-log line is
available at the end of its request (below); no log line changed day for it, every log file
ending by 23:55. Since 2026-12-16 too, the docker spans stamped before the clock change of
03-05 are available 325 s later (below): 4,316,282 spans moved, 6,807 of them from 03-04
to 03-05 and the 16 of 03-03 to 03-04.

## Traps

- A span's `duration` is known when the span ends, yet the row carries the start time; a
  business KPI row describes a minute that is only complete at its end. Emitting such a
  row at its `timestamp` shows a consumer a little of the future: bronze carries an
  `available_time` for that (`.claude/decisions/storage-layout.md`).
- `duration` is read as milliseconds (profile of 2026-11-27, 30 minutes of 03-04 and of
  03-24): no child span lasts longer than its parent (0 of 74,105 pairs), a child typically
  starts 3 ms into a parent of 87 ms, the median is 0 to 1 and the 99th percentile 301 to
  642. Seconds would make one request in a hundred last minutes; microseconds would start
  most children after their parent's end. The parent links are not clean: on 03-04, 8% of
  the children start before their parent. The longest span, in the directory of 03-09,
  has a duration of 46,705,593 (13 hours).
- An Apache access-log line (`apache_access_log`) is stamped with the start of its request
  and a Tomcat access-log line (`localhost_access_log`) with its end (2026-12-15, train
  days, requests of 5 s or more matched to IG root spans: 1,132 Apache lines on the
  request's start second and 44 on its end; 3,057 of 3,067 Tomcat lines on the end). An
  Apache line ends with the request's duration in microseconds, then in whole seconds
  (measured on 2026-12-16, train days: the second number is the first divided by 10^6 on
  every line; the first divided by 1,000 has the quantiles of the IG root span durations in
  milliseconds, 42.3 against 41.0 at the median and 5,330 against 5,252 at the 99th
  percentile on 03-06 10:00 to 11:00). Durations stop at 60.3 s, a 60 s timeout; one line
  of 03-05 states -351 s. Bronze makes the line available at its timestamp plus that
  duration, rounded up to the millisecond; a line whose duration cannot be read, is
  negative or exceeds 10 minutes keeps its timestamp and is counted by the step (that one
  line over the ten days). Like every timestamp of the logs, the start is cut to the
  second: the line can be known up to a second before it was written.
- The span clocks disagree until 2021-03-05 10:52:20 UTC+8 (measured on 2026-12-16 from the
  calls themselves, client start minus server start, all ten days). From the first span of
  03-04 to that instant the four docker hosts stamp 318 to 325 s behind IG, Tomcat and MG,
  drifting +0.19 s an hour, the same for the four (against MG01: 318.3 s at 03-04 00:00,
  322.7 s at 23:00, 324.9 s at the change; MG02 is 2.6 s behind MG01). The docker stamps
  run on through the change while those of IG, Tomcat and MG step back about 325 s, and the
  business KPIs follow the latter (per-minute counts against IG root spans on 03-04: 0.995
  at lag 0): the bulk of the stream is on one clock and the docker spans are out of step.
  Before the change IG, Tomcat and MG also disagree with each other by up to 2.5 s (on
  03-04, in 4 caller > callee pairs, 93% of server spans end before their client starts).
  After it every pair agrees within milliseconds, and no other day shows a skew (eval days
  included, at their one-second resolution). Bronze makes a docker span stamped before the
  change available 325 s after its end (`SPAN_CLOCK_OFFSETS`): late by 2.3 to 6.7 s against
  MG01, never early; `event_time` keeps the stamp.
- A business KPI timestamp marks the start of its minute, and every request is traced
  (measured on 2026-12-18 on 03-04, checked on 03-06). The business KPIs count 639,509
  requests on 03-04 (the sum of `cnt` over the 11 services) and the traces hold 639,134
  root spans in 640,345 traces; on 03-06, 1,316,934 requests and 1,316,838 root spans. Per
  minute, the KPI count equals the number of root spans that start in the minute of its
  timestamp on 1,324 of 1,388 minutes of 03-04 (mean absolute error 0.5 request) and on
  1,393 of 1,418 minutes of 03-06 (0.1); one minute earlier or later the error is 41 and
  74 requests. Counted by the minute a root span ends, the error at the same minute is 3.4
  and 3.7. An earlier version of this page read the traces as "a small sample of the
  requests (about 5,500 root spans for 640,000 counted requests on 03-04)": it counted as
  roots the spans whose parent matches no span (see `trace_span` above).

- The components that carry labels, the ones that log and the ones that trace are three
  different sets, and the same sets on every day: this is how the system was instrumented,
  not missing data. A method that needs one signal cannot see every incident. Real holes
  exist too: no MySQL log on 03-04 (and no log at all after 19:06 that day), no `apache01`
  log on 03-06, no container metric for `dockerB2` on 03-23 nor for `dockerA1`,
  `dockerB1`, `dockerB2` on 03-24 and 03-25.
- Faults were injected into 14 components with a skewed distribution: a ranker that ignores
  the telemetry and answers the most frequent component is the baseline to beat.
- Incidents are close together: 65 of the 135 gaps between consecutive incidents are under
  an hour, 7 are under 16 minutes and the shortest is 11 minutes. The effects of one
  incident overlap the next, and some 16-minute detection windows overlap each other.
- A series can be silent for hours (the business KPIs on 2021-03-05). Silence is not zero:
  a missing minute is a missing row, and a detector must decide what an absent value means.
- Identifying values are already masked at the source (`IPAddress`, `OperName`,
  `DatabaseName`, `TableName`): the dataset holds no personal data.
