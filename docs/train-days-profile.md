# What the train days show: are the incidents visible, and what else fails

Measured on 2026-12-02 on the four train days only (2021-03-04 to 03-07, 43 labelled
incidents), by `just train-profile`, which refuses any other day. It is an offline
description that uses the labels: it tunes nothing, and no component under test reads it.
The command prints the current values and writes the full tables under
`~/.local/state/shelkyr/train-profile/`; this page keeps the numbers the decisions rest on.

Why it was run: on 03-04 the business KPIs moved in one or two of 16 detection windows,
and the largest failure of the day (10:10 to 10:27, every service down) is in no label. The
owner asked whether the dataset can support detection at all.

## The test

For each incident, each series is compared in the detection window with its own three
hours before (robust z: distance to the median in units of the median absolute deviation),
at thresholds fixed in advance: 5, 10 and 20. A component has about a hundred series, so
some deviate by luck: the same test runs on 20 control windows per incident, on the same
component and day, at least 30 minutes from every labelled window (860 in all). A result is
the rate in incident windows next to the rate in control windows.

Three views: any series of the labelled component; the series the labelled reason names
(CPU series for a CPU fault, and so on); the business KPIs.

## Measurement 1: the incidents are visible on the right series only

At z of 10 or more:

| view | incidents | controls | difference (95% interval) |
|---|---|---|---|
| any series of the component | 42 of 43 (98%) | 98% | 0 points (−6 to 3) |
| the series the reason names | 32 of 43 (74%) | 43% | +32 points (19 to 43) |
| the business KPIs | 24 of 43 (56%) | 49% | +7 points (−8 to 22) |

- **"Something deviates on the component" says nothing**: it is true of almost every
  control window.
- **The series of the reason carry a signal**, but the reason view uses the label to pick
  the series, which a detector cannot do: it is a ceiling. And 43% of control windows fire
  too: a plain z-score on these series would raise a false positive in nearly half of the
  quiet quarter-hours.
- **The business KPIs do not tell an incident from chance.**
- Visible incidents deviate at once: median delay 0 minute after t0, 90th percentile 5.

By reason, on the reason's series at z of 10 or more (the counts are small: anecdotes):

| reason | incidents | controls |
|---|---|---|
| high CPU usage | 11 of 11 | 82% |
| high JVM CPU load | 3 of 3 | 85% |
| high memory usage | 6 of 7 | 16% |
| high disk I/O read usage | 4 of 4 | 41% |
| high disk space usage | 1 of 1 | 10% |
| JVM Out of Memory (OOM) Heap | 2 of 5 | 7% |
| network latency | 3 of 8 | 34% |
| network packet loss | 2 of 4 | 22% |

Memory, disk and heap separate from chance; CPU series are almost as busy in quiet time as
during a CPU fault; the network faults are the hard ones (7 of the 11 misses), and apache
and MySQL have no interface counter at all.

One lead, to check on the tuning days before it is believed: a series that is flat and
starts moving (a TCP state counter leaving a constant value) happens in 16 of 43 incident
windows and in 1.4% of control windows.

## Measurement 2: the worst failures for users are not labelled

An episode is "strict" when at least 6 of the 11 services have a success rate under 50 or a
response time of 30 seconds or more for 5 minutes; "loose" at 3 services, under 90 or 10
seconds, for 3 minutes. A minute without a row is silence, not failure.

| | strict | loose |
|---|---|---|
| episodes inside a labelled window | 0 | 4 (all Tomcat network faults) |
| episodes outside every labelled window | 4 | 7 |
| minutes outside, share of the normal period | 29 min, 0.6% | 47 min, 0.9% |

The four strict ones (UTC+8), each with all 11 services at a success rate of 0, the
60-second timeout and a fifth of the usual requests:

| start | minutes | nearest labelled incident |
|---|---|---|
| 03-04 10:11 | 14 | 190 min after, 201 min before |
| 03-05 21:02 | 5 | none that day |
| 03-07 01:01 | 5 | 29 min after one (14 min after its window closed) |
| 03-07 11:29 | 5 | 20 min after one (5 min after its window closed) |

No single component stands out in them: the whole Tomcat tier moves together. A lead found
after the fact, not controlled: the row lock time of `Mysql01` jumps in three of the four.
They may be a different kind of failure from the injected ones (a lock blocking every
service), which would explain why they are in no label.

## What it means

- **The dataset's incidents are faults of one component's resources that mostly do not
  reach the users.** Detecting them means watching the components' own metrics; watching
  the user side finds the unlabelled failures instead.
- **The unlabelled failures are few**: about one strict episode a day. Under the score each
  costs one point, against 43 incidents: a known, bounded loss, not a reason by itself to
  drop the dataset. Whether they are reported apart from false positives is the owner's
  call (a metric definition).
- **The hard part is the noise, not the signal**: the right series move during an incident
  and also in 43% of quiet windows. With a false positive weighted like a detection, a
  method has to be selective to score above zero.

## Limits

Four days and 43 incidents; per-reason figures rest on 1 to 11 incidents. The control rules
out luck on the same component and day; it does not rule out the aftermath of a nearby
incident (incidents cluster, controls are kept 30 minutes clear) nor an effect of the hour
at which faults were injected. One control seed. Nothing here was measured on a tuning or
an eval day.
