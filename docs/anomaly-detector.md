# Anomaly detection: what can be done on the Bank dataset

Written on 2026-11-30, before the first real detector. It lists the families of anomaly
detection algorithms used for RCA, says for each one why it is interesting, what it costs,
how it would behave on this dataset, and whether it is worth an experiment here. It ends
with the methods that will not work and with a proposed order of experiments.

How to read it:

- It is a map of options, not a decision. Nothing here fixes a threshold, a model or the
  assignment of days: those stay the owner's calls (section 9).
- **Measured** means read from the telemetry for this document (mostly on `2021_03_04`, the
  traffic shape on five days). **Expected** means general knowledge of the method or of
  the fault type, to be confirmed by an experiment. Every numeric example in section 5 is
  **illustrative**: invented values that show the mechanism, not observations.
- No telemetry was lined up with `record.csv` to write it. What an incident looks like in
  the signals is still unknown, on purpose: looking is an analysis to do on train days once
  the days are assigned.
- Vocabulary: the glossary of `CLAUDE.md` (anomaly, detection, detection window, normal
  period, available time) and `docs/ml-glossary.md`.

## 1. The short answers

**Is the lack of seasonality data a blocker?** No, but it removes a whole shelf of methods.

- There *is* a strong **daily** shape: the traffic comes from a load generator (`k6` in the
  access logs) that plays nearly the same profile every day, from almost nothing between
  03:00 and 05:00 (UTC+8) to a peak more than a hundred times higher around 10:00 and 15:00.
- There is **no weekly or monthly** seasonality to learn: ten days, not contiguous, over
  three weeks; and the Saturday and the Sunday measured look like the Tuesday.
- So the methods that *learn* a seasonal model from weeks of history (STL, Holt-Winters,
  Prophet, the deep models of the literature) are out or crippled. What remains is either
  to ignore the season with short memories, or to replace "time of day" by what actually
  drives the shape: **the load**, which the business KPIs give every minute.

**What decides the choice of method here** is less the algorithm than five facts of the
dataset: a 16-minute detection window with metrics sampled every one to six minutes;
about 1,700 series of which a third never move; incidents 11 minutes apart with no end
time; training days that are full of incidents; and three signals that each cover a
different subset of the components.

**Where to start**: robust statistics and change-point tests on a short trailing window,
first on the business KPIs, then on the resource KPIs of each component, combined by a
simple agreement rule per component. This is also what the recent benchmarks of the field
find hard to beat (section 4).

## 2. What the detector has to produce

The definitions are in the `rca-evaluation` skill; this is what they imply for a method.

| constraint | source | consequence for a method |
|---|---|---|
| A detection counts inside `[t0 - 1 min, t0 + 15 min]` | rule 6 | The whole pipeline (sampling, window, persistence, grouping) has 15 minutes. A method that needs 30 minutes of post-change data cannot score. |
| One `detection` row per incident; the detector groups | rule 7 | A method outputs anomalies continuously; a separate rule turns them into one row. Staying raised is free, raising twice is a duplicate. |
| False positives are counted per hour of normal period | rule 6 | With thousands of series, the false positive rate is decided by how anomalies are combined, more than by the per-series test. |
| Nothing reads past the replay clock | rule 1 | No centred window, no smoothing that uses later points, no statistics over the whole day, no dictionary or graph built from the full dataset. |
| Deterministic replay | rule 4 | A randomised method (a forest, a sampled model) needs a fixed seed and still gets its spread reported. |
| The detector is a Rust service; Python fits | `.claude/decisions/architecture.md` | Each method is judged on what its live scorer needs: a few lines of arithmetic, an exported model (ONNX), or a Python runtime that does not exist on the live path. |

Three layers follow, and almost every method below is a choice for one of them:

1. **Series scoring**: each series (a KPI of a component, a business KPI of a service, a
   latency derived from spans or logs) gets an anomaly score at each new point.
2. **Decision**: anomalies are combined, per component and over the system, into the
   decision that an incident is under way.
3. **Grouping**: the decision becomes one `detection` row, and a quiet period decides when
   the next row may be written.

### The chance level

Detection windows cover a good part of a day: with 10 to 21 incidents, 16 minutes each,
between 2.7 and 5.6 hours of 24 (less where windows overlap). A detection thrown at random
has roughly a 10 to 20% chance of falling in a window, and **a detector that fires every
16 minutes finds every incident** while producing about 90 detections a day. This is why
a detection rate is never read alone: the score of `docs/scoring.md` charges every false
positive, and such a clock scores far below zero.

## 3. What the signals allow

### 3.1 Time and history

| fact | status | consequence |
|---|---|---|
| Ten days: 03-04, 05, 06, 07, 09, 10, 12, 23, 24, 25 (Thu, Fri, Sat, Sun, Tue, Wed, Fri, Tue, Wed, Thu). Longest contiguous run: four days, two of them atypical. | `docs/bank-dataset.md` | No weekly model. A seasonal model needs at least two clean periods in a row; for a daily period that exists only on 03-06/07, 03-09/10 and 03-23/24/25. |
| Hourly request totals of 03-06, 03-07 and 03-23 are within a few percent of each other, hour by hour, except one hour (09:00 on 03-23: 72 thousand against about 125). 03-04 has the same shape at half the level. | measured | The daily shape is a scripted load profile. "Same hour yesterday" is a usable reference for traffic, but a day can run at another level, so a profile must be relative to the load, not absolute. |
| Requests per hour go from under 1,000 (03:00 to 05:00) to 85,000-133,000 (09:00 to 17:00); the jump from 08:00 to 09:00 is about a factor 3. | measured | Any series that follows the load (CPU, network bytes, threads, request counts) ramps hard twice a day. A detector with a short memory and no notion of load will fire on the ramps, every day. |
| 2021-03-05 has no traffic for nine hours and no incident. | `docs/bank-dataset.md` | The only label-free day is not a normal day; it cannot serve as "the normal state". |
| Each replay run is one time window and starts with empty run state. | architecture decisions | A trailing window is empty at the start of a run. Either the first incidents of a day are sacrificed, or the run is seeded from a normal state fitted on train days, or the replay window starts before the scored one. |
| Train days contain 10 to 21 incidents each, with a start and no end. | `docs/bank-dataset.md` | There is no clean normal data to fit on. Anything fitted offline must be robust to contamination (medians, quantiles), and incident periods cannot be cut out exactly since their duration is unknown. |
| The labels are a subset of the real failures. | `docs/bank-dataset.md` | A method cannot be tuned to "zero false positives": some are real unlabelled failures. Those visible on the business KPIs are left out of the score (`docs/scoring.md`); the others still count. |

### 3.2 The series

Measured on `2021_03_04`, container metrics: 1,673 series (component x KPI name).

| fact | consequence |
|---|---|
| Cadence: 245 series at about one point a minute, 731 at one every two minutes, 575 between one every 2 and every 6 minutes, 122 slower (27 with fewer than 20 points in the day). | "Three consecutive points" means 3 to 18 minutes depending on the series. Persistence rules must be written in time, not in points, and slow series cannot take part in a 15-minute detection. |
| 568 series (34%) are constant over the day (capacities, limits, flags, counters that never move). | Their spread is zero: any z-score divides by zero and the first change is an infinite anomaly. They need a rule of their own (a change of a constant is an event) or exclusion. |
| 118 of the 1,100 moving series only ever increase (uptimes, cumulative counters, used space). | A counter must be turned into a rate before any level test; its raw value always looks like a trend. |
| The sampling is irregular and series are not aligned with each other. | Multivariate methods need a resampling step first (last value carried forward on a common grid), which is itself a design choice: carrying a value forward hides a silence. |
| About 1.2 million container metric points a day. | A per-point false alarm probability of 1 in 10,000 still gives about 120 false anomalies a day. Aggregation is not optional (section 6). |

Business KPIs, measured on `2021_03_04`: 11 services, one row per minute when there is
traffic (about 1,230 of 1,440 minutes).

| fact | consequence |
|---|---|
| 41 to 50 requests per minute per service on average, on a half-volume day. | `sr` moves in steps of about 2%: one failed request is a visible drop. `mrt` is a mean over a few dozen requests, so heavy-tailed and noisy. |
| `sr` is below 100 on about 10 minutes of the day per service, `rr` on 9 to 14. | The success rate is almost always exactly 100: its spread is zero, a z-score is meaningless, and a **static threshold** is the natural test. This is the first method to try, and probably a strong one. |
| Mean `mrt` differs by a factor 3 between services (about 750 to 2,200 ms); the means are pulled up by the 60-second timeouts, and the medians differ by a factor 11 (82 to 904 ms over the four train days, measured on 2026-12-10). | One absolute limit on response time fits every service only where they all time out together (from about 10 s); under that it follows the slowest service. |
| No row when there is no traffic. | Silence is not zero (see the trap in `docs/bank-dataset.md`): the detector decides what a missing minute means, and the stream has no clock message to tell late from missing (open point of the 2026-11-27 architecture entry). Container metrics arrive continuously, so the replay clock itself moves finely. |

### 3.3 What each component offers

Measured on `2021_03_04` (KPI families) and from `docs/bank-dataset.md` (logs, spans).

| component | labelled | OS KPIs | middleware KPIs | logs | spans |
|---|---|---|---|---|---|
| `Tomcat01-04` | yes | CPU, memory, disk, network, processes | JVM memory, requests, threads, sessions | `gc`, `localhost_access_log` | yes |
| `IG01-02`, `MG01-02` | yes | same | JVM memory, threads | none | yes |
| `apache01-02` | yes | same | none | `apache_access_log` | **no** |
| `Mysql01-02` | yes | same | about 120 MySQL KPIs | `slow`, `error` | **no** |
| `Redis01-02` | yes | same | Redis KPIs | none | **no** |
| `dockerA1-2`, `dockerB1-2` | no | per-container CPU, memory, network | none | none | yes |

- **Container metrics are the only signal that covers every labelled component.** A
  detector built on traces alone is blind to Apache, MySQL and Redis except through the
  callers; one built on logs alone is blind to IG, MG and Redis.
- The access logs are a hidden metric source. A Tomcat line carries the caller, the
  service, the HTTP status and the response time; an Apache line the service, the status
  and a duration. That gives **Apache a latency and an error series although it emits no
  span**, and Tomcat a per-request view finer than its KPIs. Volume on 03-06: 1.31 million
  Tomcat lines, 0.65 million Apache lines, 4,887 MySQL slow-query lines, 3,842 GC lines,
  10 MySQL error lines.
- Spans carry a duration and nothing else: no status, no operation name. Trace-based
  detection here means latency and volume, never error codes. The traces were described as a sample
  of the requests (corrected on 2026-12-16: every request reaching a Tomcat is traced, see
  "Step 5" in section 8), the parent links are not clean (8% of children start before their parent
  on 03-04) and the last three days have second resolution.

### 3.4 What each fault type should look like

Expected, not measured. The OpenRCA authors kept an incident only when it was visible on
the root cause component, mostly on the KPIs of the resource its reason names, so by
construction most labelled incidents leave a trace in the container metrics.

| reason (incidents) | where it should show first | kind of change | caveat |
|---|---|---|---|
| high CPU usage (33) | CPU utilisation, load, user time of the component | level shift, within one or two samples | CPU also follows the traffic ramps |
| network packet loss (32), network latency (27) | durations of spans and access-log requests that cross the component; `mrt`; TCP connection counts; interface error counters | shift of a latency distribution, more than of a mean | the OpenRCA README says network faults usually cannot be identified from KPIs alone; 43% of the incidents are of this kind |
| high disk I/O read (19) | disk read rate, percent busy, I/O wait | level shift | |
| high memory usage (10) | used memory percent, process memory | step or fast ramp | the authors needed `mrt` and logs to confirm some of them |
| JVM OOM heap (7) | heap used, GC log frequency and pause times | ramp, then GC storm | GC logs exist for Tomcat only |
| high disk space usage (5) | used space of a filesystem | step on a normally flat or slowly growing series | slow cadence series are useless here |
| high JVM CPU load (3) | JVM process CPU, then OS CPU | level shift | three incidents: no per-reason statistics are possible |

Two consequences. First, the dominant shape is the **level shift that lasts**, not the
isolated spike: methods that detect a change of regime match the faults better than
methods that detect one odd point. Second, **every tier is redundant** (two Apache, four
Tomcat, two of each other): a fault on one instance may never reach the business KPIs.
How many incidents are visible from the user side at all is the first thing to measure,
because it is the ceiling of every symptom-first design.

## 4. What the field does

A short orientation, so the catalogue below has a context.

- **In RCA research, detection is the neglected half.** Most root cause papers assume a
  detector exists and are handed the failure time, or a window known to contain it (this
  is what the OpenRCA protocol does). When a paper does detect, it is usually with a
  3-sigma rule or a change-point test on the response time of the front service. BARO
  (FSE 2024) is a notable exception: it shows that root cause rankers degrade quickly when
  the detection time is off by a few minutes, and pairs a multivariate Bayesian online
  change-point detector with a robust scorer (median and interquartile range).
- **Simple statistics hold up.** The microservice benchmarks (RCAEval, 2024-2025: three
  systems, 735 failure cases, fifteen baselines) and the BARO evaluation keep a plain
  "N-sigma" scorer among their strongest metric-based baselines.
- **The deep time-series detectors were oversold.** Kim et al. (AAAI 2022) showed that the
  usual protocol (point adjustment) lets a random score reach the state of the art; Wu and
  Keogh (2021) that the popular benchmarks are flawed (trivial anomalies, mislabelled
  segments); TSB-AD (NeurIPS 2024, 40 algorithms on about a thousand curated series)
  re-ranked the field and found no systematic advantage for the newest neural
  architectures, with a caution on foundation models (possible contamination of their
  training data by the benchmarks). Evaluations of time-series foundation models as
  zero-shot detectors are mixed in 2025-2026: sometimes ahead, sometimes behind trivial
  "difference with the last points" baselines.
- **In production, alerting is symptom-first.** The Google SRE practice alerts on the user
  side (latency, traffic, errors, saturation) and uses the anomalies of the components as
  evidence for the diagnosis. The glossary of this project already says it: an anomaly is
  evidence, not an alert.
- **Logs**: the standard pipeline is template extraction (Drain, 2017), then counting.
  Sequence models (DeepLog, LogBERT) dominate the papers; an ICSE 2024 study found simple
  methods as accurate and much faster on the public datasets.
- **Traces**: detection is done on latency per operation or per call path, and on the
  structure of the trace (TraceAnomaly, 2020); the methods that rank services from traces
  (MicroRank, TraceRCA) are root cause methods and belong to the explainer.

## 5. The catalogue

Each entry: the idea, an illustrative example, what speaks for it, what speaks against it,
and a verdict for Shelkyr. Verdicts:

| verdict | meaning |
|---|---|
| **reference** | reads no telemetry; checks the scoring path and gives a point of comparison |
| **first wave** | cheap, fits the signals, a scorer of a few lines in Rust |
| **second wave** | worth an experiment once the first wave has numbers to beat |
| **benchmark only** | can be run offline in Python for comparison, not meant to be served |
| **no** | does not fit this dataset or this evaluation; the reason is in section 7 |

### 5.1 The simplest method and the clock

**Static threshold on the business KPIs** (first wave). Fire when a service's `sr` is under
a fixed value, or its `mrt` above a fixed value, for some time.
*Example*: `sr` of ServiceTest3 reads 100, 100, 95.6, 91.1: under 99 for two minutes, a
detection at the second minute.
*For*: no history, no state, readable; `sr` is flat at 100, which is the ideal case for a
fixed limit. *Against*: sees only what reaches the users; one limit on `mrt` cannot fit
services whose normal response time differs by a factor 3, nor a day at half load.
A refinement from SRE practice is the **burn rate**: fire when the errors of the last five
minutes consume the error budget N times faster than allowed. The usual pairing with a
one-hour window does not fit a 15-minute detection window; only the short window is usable.

**Fixed-rate detector** (reference). Fires every N minutes whatever the data. Built and
scored (`docs/scoring.md`): every 15 minutes it finds every incident and scores far below
zero. It checks the scoring path; it is not a row of the results tables.

### 5.2 Point tests on a trailing window

All of these compare the new point with a summary of the recent past of the same series.

**Percent deviation from a moving mean** (no, as such). "More than 10% above the mean of
the last hour".
*Example*: mean CPU 20%, new point 23%: +15%, fires. *Against*: a percentage has no notion
of the series' own noise: 10% is nothing for `mrt` and enormous for memory. Every series
needs its own percentage, which is what a z-score computes.

**Moving z-score / N-sigma** (first wave, as the reference). Distance from the trailing
mean in standard deviations.
*Example*: a Tomcat's CPU over the last hour has mean 22 and standard deviation 3; the new
point is 61: z = 13.
*For*: the reference of the RCA literature, trivial to serve, unit-free so one threshold
serves many series. *Against*: the incident enters the window and inflates the mean and
the deviation, so the detector goes blind while the fault lasts and during the next
incident 11 minutes later; one spike poisons the next hour; assumes a roughly symmetric,
stable noise, which `mrt` does not have.

**Robust z-score (median and MAD)** (first wave). The same with the median and the median
absolute deviation.
*Example*: same series, median 22, MAD 2 (scale about 3): z = 13; and after ten minutes of
fault the median is still 22, where the mean would have drifted to 28.
*For*: up to half the window can be abnormal before the reference moves, which is exactly
the situation of back-to-back incidents and contaminated history. *Against*: a third of
the series are constant and many are quantised, so MAD is often zero: a floor on the scale
is needed and becomes a parameter; the median costs more than a running mean (a sorted
window per series, fine at this volume).

**EWMA control chart** (first wave, variant). An exponentially weighted mean and variance
instead of a window: two numbers of state per series.
*For*: the smallest state (it matters for `run_state` checkpoints), a natural forgetting.
*Against*: not robust: same blindness as the plain z-score unless updates are frozen while
the series is anomalous, and freezing is a rule to tune (when does a new level become the
normal one?).

**Quantile and interquartile rules** (first wave, variant). Fire above a high quantile of
the window plus a multiple of the interquartile range. Suited to skewed series (latencies).

### 5.3 Change-point tests

They ask "did the regime change?" rather than "is this point odd?", which is the shape
section 3.4 expects.

**CUSUM and Page-Hinkley** (first wave). Accumulate the deviations from the reference
beyond a small slack; fire when the sum passes a limit.
*Example*: `mrt` of a service: reference 2,200 ms, noise 300. A network latency fault
moves the mean to 2,650 (+1.5 sigma): no single point reaches the 3-sigma line at 3,100.
With a slack of half a sigma, each point adds about one sigma to the sum, which passes a
limit of 5 after five minutes.
*For*: detects small sustained shifts that point tests never see; one addition per point;
the delay for a shift of a given size is predictable. *Against*: two parameters per series
family (slack and limit); a slow legitimate ramp (traffic at 09:00) accumulates like a
fault unless the reference follows the load; must be reset after firing.

**Two-window tests** (first wave). Compare the last few minutes with the window before
them using a two-sample test: difference of medians in robust units (the BARO scorer), a
rank test (Mann-Whitney), or a distribution distance (Kolmogorov-Smirnov; an energy
distance in epsilon-Diagnosis, 2019).
*Example*: span durations of calls through IG01: median 87 ms before, 140 ms in the last
five minutes. The mean is dominated by a few slow outliers either way; the rank test sees
that nearly all recent values sit above the old median.
*For*: works on distributions, so suited to latencies and to raw spans or log lines rather
than their per-minute mean; no assumption on the noise. *Against*: needs enough points in
the short window: on a KPI sampled every two minutes, five points are ten minutes of the
fifteen available; it is best where points are many (spans, access logs, one-minute KPIs).

**Bayesian online change-point detection** (second wave). Maintains the probability
distribution of "how long since the last change" and updates it at each point (Adams and
MacKay, 2007); BARO uses a multivariate version as its detector.
*For*: a probability instead of a tuned limit; handles several series jointly; the method
with the best published results on microservice benchmarks. *Against*: needs a model of
the data within a regime (Gaussian by default: wrong for constants and latencies); state
grows with the run length unless pruned; more work to serve and to make deterministic to
the bit. Worth it only if CUSUM and two-window tests leave a gap.

**ADWIN and other drift detectors** (no). Built to adapt a model to a drift over thousands
of points; too slow to react at one point per two minutes.

**Offline segmentation: PELT, binary segmentation** (no for detection; useful offline).
They find the optimal breakpoints of a complete series, so they read the future. Their
place is an offline, label-free description of train days ("how many regime changes does a
normal day hold?"), which gives the floor of false positives a change-point detector faces.

### 5.4 Taking the daily shape into account

**Load normalisation** (first wave). Replace "time of day" by its cause: model each
load-driven series as a function of the request count of the same minute, fitted on train
days with a robust regression, and test the residual.
*Example*: on train days a Tomcat's CPU is about 5 + 0.017 x requests per minute. At
09:10 the system serves 2,000 requests a minute: expected 39%. Observed 41%: nothing.
Observed 75%: a residual of +36 points. At 04:00 with 10 requests a minute, expected 5%:
an observed 40% is flagged although 40% is an ordinary daytime value.
(The numbers of this example are illustrative. Measured on the train days on 2026-12-15: a
Tomcat's CPU sits near 25% and gains about 1 point per 1,000 requests a minute, so the load
explains 2 to 3 points at the daily peak: see "Step 4" in section 8.)
*For*: needs no season, only pairs of (load, value), so the few train days are enough; it
removes the ramps and the half-load day in one stroke; it turns a contextual anomaly into
a point anomaly; ratios such as CPU per request are readable evidence for the explainer.
*Against*: a fault that changes the traffic itself (errors, retries, timeouts) moves the
reference; the relation is not linear near saturation; it applies to the load-driven
series only (not disk space, not heap); the business KPI of a minute is available one
minute late, so the residual lags; the load must be attributed to a component (total
traffic is a start, per-caller counts from the access logs are finer).

**Time-of-day profile from train days** (second wave). For each series, the median and
spread per minute of day over the train days, stored as normal state; test the deviation
from the profile.
*Example*: the profile says a Tomcat's busy threads at 09:10 are 38 with a spread of 5.
*For*: simple; handles the ramps. *Against*: three to six train days per minute of day is
a thin estimate (it needs smoothing over neighbouring minutes); the profile is absolute,
so a day at another level (03-04, or the odd hour of 03-23) is one long anomaly; the train
days are contaminated by incidents at fixed positions. Mostly superseded here by load
normalisation; it stays a candidate for series that follow the clock and not the load
(scheduled jobs, if any exist: not checked).

**Differencing and short memory** (first wave, implicit). Test the change since the last
points rather than the level, or keep the trailing window short enough (tens of minutes)
that the season looks flat inside it. This is what the methods of 5.2 and 5.3 do by
default; its cost is the ramps, to be measured as false positives by hour of day.

**Seasonal models: Holt-Winters, STL, S-H-ESD, Prophet, seasonal ARIMA** (no). See
section 7.

### 5.5 Thresholds

Every score above ends in a threshold, and the threshold is where the false positives are
decided. Three ways to set it:

- **A fixed value on a normalised score** ("z above 4"), tuned on tuning days. Simple, and
  wrong for heavy-tailed series where z = 4 happens daily.
- **An empirical quantile per series**, fitted on train days ("above the 99.9th percentile
  of this series' score"). Adapts to each series; the quantile is itself polluted by the
  incidents of the train days, which pushes thresholds up (a conservative error).
- **Extreme value theory: SPOT and DSPOT** (Siffer et al., 2017) (second wave). Fit the
  tail of the score's distribution and ask for the level exceeded with a chosen
  probability, updated online.
  *Example*: instead of choosing "4 sigma", ask for "a level this series passes once in
  100,000 points"; the method answers 4.2 for a well-behaved series and 9 for `mrt`.
  *For*: one parameter with a meaning (a false alarm rate), the same for all series.
  *Against*: needs on the order of a thousand points to calibrate: a full day for most
  series here, so the calibration is offline on train days; the fit is fragile on
  quantised series.

**Persistence** belongs here too: "k of the last n points" or "for at least m minutes". It
is the cheapest false positive filter and the most direct cost in detection delay; on a
two-minute series, "2 of 3" costs two to four minutes.

### 5.6 Forecast-based detection

Predict the next point, test the error.

**Simple forecasters: exponential smoothing, autoregression, a Kalman filter** (second
wave). *For*: the residual is cleaner than the raw value on smooth series, and a Kalman
filter handles irregular sampling and missing points natively, which the other methods
need a resampling step for. *Against*: on a level shift a one-step forecaster adapts in a
few points and the residual returns to zero: the anomaly is seen at the change and then
"forgotten", so grouping must hold the detection; an autoregression fitted on little data
is unstable.

**Learned forecasters (LSTM, transformers) and foundation models** (benchmark only for the
latter, no for the former): see 5.8.

### 5.7 Multivariate and unsupervised machine learning

Score a vector (all KPIs of a component at one time, or a window of one series) instead of
one value.

**Isolation Forest** (second wave). Random trees isolate rare points quickly; fitted
offline on train days, exported, scored live.
*Example*: a MySQL instance where the read rate is high while the query count is low: each
value is ordinary alone, the pair is rare.
*For*: catches combinations no univariate test sees; no assumption on distributions;
exports to ONNX. *Against*: it ignores time unless lag or difference features are added;
it needs aligned vectors (the resampling problem); fitted on contaminated days it learns
some incidents as normal; its score says "rare", not "which KPI", so the evidence for the
explainer is poorer; load-driven KPIs make every busy hour look alike and every quiet hour
rare unless the load is a feature.

**Streaming forests: Random Cut Forest, Half-Space Trees** (second wave, one of them).
The online cousins: the model updates with the stream, no offline fit. *For*: no train
days needed, adapts to a new level. *Against*: randomised (seed and spread to report),
cold start at the beginning of each replay, and a Rust implementation to write or to trust.

**PCA and Mahalanobis distance** (second wave). Learn the normal correlations between the
KPIs of a component; score the part of a new vector that the main axes do not explain.
*For*: a classical monitoring tool that formalises "these series move together under
load": it gets the load normalisation of 5.4 for free; linear algebra is easy to serve.
*Against*: linear; sensitive to scaling and to the constant third of the series; same
alignment problem.

**Nearest neighbours, LOF, one-class SVM** (benchmark only). Distance-based outlier
scores. They keep or compare against stored points: costly to serve, and in practice no
better than a forest on this kind of data.

**Matrix profile (discords)** (benchmark only). Finds the subsequence least similar to all
the others; strong on repetitive shapes (heartbeats, machines). Here the subsequences
would need to span minutes at one point per two minutes: too few points for a shape.

### 5.8 Deep learning

**Reconstruction models: autoencoders, VAEs (Donut, OmniAnomaly, USAD)**, **transformer
detectors (Anomaly Transformer, TranAD)**, **learned forecasters (LSTM)** (no). See
section 7: not enough clean data, and no evidence that they beat the methods above.

**Time-series foundation models (Chronos, TimesFM, Moirai, MOMENT)** (benchmark only).
Pretrained forecasters used zero-shot: give the recent history, read a predictive
interval, flag what falls outside.
*For*: they need no training data of ours, which is our scarce resource; they are what a
2026 interview will ask about. *Against*: mixed evidence as detectors (section 4); a
context of a few hundred points per series times a thousand series per minute is a GPU
workload, not a Rust scorer; they are univariate forecasters, so everything said about
ramps and load still applies. A fair experiment is offline, on the business KPIs only, as
a comparison column.

**Supervised classifiers on labelled incidents** (no for detection). With 136 incidents
split by day, a classifier would see perhaps 60 positives; it also learns the injected
fault types rather than "abnormal". Classifying the *reason* of a detected incident from
its anomalies is a legitimate use, and is the explainer's job.

### 5.9 Logs

**Derived series from structured lines** (first wave). The logs here are five known
formats, not free text: parse them and feed the series to the methods above.

| source | series per minute |
|---|---|
| Tomcat and Apache access logs | request count, share of non-2xx statuses, latency quantiles; per component, per service, per caller |
| GC log | collections, pause time, full collections, heap occupancy after collection |
| MySQL slow log | slow queries, their query time; per calling Tomcat |
| MySQL error log | lines per level (about ten lines a day: an event, not a series) |

*Example*: the 95th percentile of the response time of `apache01` computed from its access
log goes from 0.7 s to 2.4 s while `apache02` stays at 0.7 s: an anomaly that names a
component which has no span at all.
*For*: latency and error series for components the traces do not cover; per-request
values allow the two-window tests of 5.3; a comparison between twin instances
(`apache01` against `apache02`) is a reference that needs no history and no season.
*Against*: the highest volume to process live (two million lines a day); real holes (no
`apache01` log on 03-06, no MySQL log on 03-04); a log line is available when written,
that is at the end of the request, and its timestamp semantics must be checked the way
spans were.

**Template counting with Drain** (second wave). Mask the variables, count each template
per minute, flag a spike or a template never seen.
*Example*: a line `OutOfMemoryError: Java heap space` appears for the first time.
*For*: the standard approach; "new template" is a cheap, precise signal. *Against*: 99.5%
of the lines are access logs with one template per service and status, which the parsing
above handles better; the dictionary must be built on train days or online, never on the
whole dataset (rule 1); the informative free text is small (GC and MySQL error logs).

**Log volume per component** (first wave, trivial). Lines per minute, including silence: a
component that stops logging.

**Sequence models: DeepLog, LogAnomaly, LogBERT** (no). See section 7.

### 5.10 Traces

**Latency per component from spans** (first wave). Per minute and per emitting component:
quantiles of the span durations, then any method of 5.2 to 5.4; or the raw durations into
a two-window test.
*For*: the signal expected to carry the network faults; many points per minute during the
day, so distribution tests are possible. *Against*: only 12 components emit spans; a
span's duration is available when the span ends, so a slow request is known late by
construction (a 30-second timeout is seen 30 seconds later); the last three days have
second resolution; almost no spans at night.

**Self time** (second wave). A span's duration minus the durations of its children: the
time spent in the component itself or in callees that emit no span.
*Example*: a Tomcat span lasts 400 ms instead of 90, and its children did not get slower:
the time went into Tomcat or into its calls to MySQL or Redis, which do not trace.
*For*: separates a slow component from a victim of its callee, and gives an indirect view
of MySQL and Redis. *Against*: needs the trace assembled (state per trace, a waiting
time), parent links are not clean (8% of children start before their parent), sampled
traces.

**Span volume and call structure** (second wave). Spans per minute per component, and the
share of traces with an unusual set of components (TraceAnomaly learns this with a deep
model; counting shapes is the simple form). *For*: packet loss should show as missing or
truncated traces. *Against*: volume follows the load (normalise as in 5.4).

**Trace-based rankers: MicroRank, TraceRCA** (not detection). They rank suspects once an
incident is known: explainer material.

### 5.11 What is not a detector

**An LLM reading telemetry** (no). Too slow and too costly per minute of stream, not
deterministic, and unable to read a thousand series; its place is the explainer, fed with
the anomalies. **Causal discovery and graph methods** (PC, random walks, CIRCA, RCD):
they need the anomalies as input and answer "which component", not "is there an incident".

## 6. From anomalies to one detection

The per-series test is half of the detector. The other half decides the false positives.

**Why it cannot be skipped.** About 1.2 million metric points a day: at a per-point false
alarm rate of 1 in 10,000, 120 false anomalies a day, six an hour of normal period, before
logs and traces are counted.

Options, from simple to elaborate:

| rule | example | for | against |
|---|---|---|---|
| **Symptom gate** | Detect only on business KPIs; use component anomalies as evidence | Few series, few false positives, the production practice | Blind to faults absorbed by redundancy; delay of the symptom |
| **Curated series** | Per component kind, test only a dozen KPIs chosen for the eight reasons | Cuts the tests by 100; readable | The list is knowledge about the labels' fault types: legitimate (an operator would know them), but it must come from train days and it will not generalise |
| **Agreement per component** | At 14:02 on `Mysql01`: read rate z = 9, disk busy z = 7, I/O wait z = 6: three series of one component within two minutes | A fault moves several KPIs of its resource; noise does not agree with itself; names the component | Series of one resource are correlated, so "three" is less evidence than it looks; a threshold on a count to tune |
| **Twin comparison** | `Tomcat02` against the median of the four Tomcat instances | No history, no season, no load model: the twins share them | Fails when a fault hits the tier evenly or when the load balancer shifts traffic away from the sick twin |
| **Score fusion** | Sum of capped z-scores per component, threshold on the sum | Uses weak signals | Harder to explain; needs calibrated scores |
| **Cascade** | A cheap test on everything raises a suspicion; a costlier test (two-window on raw spans) confirms | Keeps the cost and the false positives low | Adds delay; two stages to tune (the `stage` column of `detection` exists for this) |

**Grouping** (decided on 2026-11-30: the detector's job). The rule to tune has at least a
key and a quiet period: one open detection per component, closed after some minutes
without anomaly. Facts that frame it: close incidents never share a component and a reason
(`.claude/decisions/evaluation.md`), and a fault's symptoms on other components (the
callers get slow too) must not open a second detection, which is where a dependency graph
would help and where duplicates will come from.

## 7. What will not work here, and why

| method | why not |
|---|---|
| **STL, MSTL, S-H-ESD (Twitter)** | Decompose a series into trend, season and residual. They need at least two full periods in the window and, in their standard form, are batch algorithms over a centred window (they read the future). A replay run is one day with empty starting state: there is never a second period. Offline they could produce a profile from train days, which is the "time-of-day profile" of 5.4 with more machinery. |
| **Holt-Winters, seasonal ARIMA** | Online seasonal forecasters, but the seasonal terms need several periods to settle; with a daily period that is several consecutive clean days, which the dataset has at most three times. |
| **Prophet** | Built for daily data with weekly and yearly seasons and holidays, over months. Wrong time scale, no history, and a Python and Stan runtime on a Rust live path. |
| **Weekly or calendar baselines ("same weekday last week")** | Ten days in three weeks with gaps; no weekday is seen more than twice once the days are split. The traffic shows no weekday effect anyway (it is a load generator). |
| **Deep reconstruction and forecasting models (LSTM, VAE, Donut, OmniAnomaly, USAD, Anomaly Transformer, TranAD)** | Their papers train on weeks of mostly normal data per entity. Here: a handful of train days, each with 10 to 21 incidents whose end is unknown, and 1,673 irregular series. They would learn the incidents as normal or overfit the load profile. Their published advantage rests largely on point adjustment, which this project rejects; and each would need an ONNX export and a parity fixture to be served. |
| **Log sequence models (DeepLog, LogAnomaly, LogBERT)** | They learn the normal order of log events inside a session (a block id, a job id). These logs have no session key, and 99.5% of the lines are independent access-log lines: there is no sequence to learn. |
| **Supervised detection on the labels** | Too few incidents once split by day, eight reasons with as few as three examples, labels that are a subset of the real failures (unlabelled failures become negatives), and no end times. |
| **Offline change-point segmentation (PELT, binary segmentation) as the detector** | Reads the whole series: pollution by definition. Usable only for offline analysis of train days. |
| **Drift detectors (ADWIN, DDM)** | Designed for thousands of points per change; at one point per one or two minutes they react in hours. |
| **Matrix profile, shape-based methods** | Need dense, repetitive shapes; a fifteen-minute window holds 8 to 15 points per series. |
| **SLO burn-rate alerts in their standard form** | The long windows (one and six hours) are longer than the detection window. Only the five-minute window survives, which is the static threshold baseline. |
| **Error-code analysis on traces** | Spans carry a duration only: no status, no operation name. |
| **Any method on slow series** | Series with fewer than one point every six minutes (about 120 of them) cannot contribute to a decision due in 15 minutes. |
| **A single global model over all 1,673 series** | The alignment problem, a third of constant inputs, and a missing host on some days (`docker*` metrics absent on 03-23 to 03-25) that changes the input shape. Per-component models degrade gracefully instead. |
| **Trace-only or log-only detection** | Not a method failure but a coverage one: each signal misses a third of the labelled components (section 3.3). |
| **An LLM as the detector** | Cost, latency, non-determinism (section 5.11). |

## 8. What can be tested, and how

Every line is an experiment in the project's sense: a configuration file, replay runs on
tuning days through the Rust detector, scored by the one scoring module, and judged on a score
above zero (rule 11). Rejected on 2026-11-25 and therefore not
proposed: screening methods in a Python batch loop over Parquet.

That decision has a cost worth planning for: each method tried is Rust code. It argues for
building the **shared layers once** (series preparation: rate conversion, resampling,
trailing windows, silence; the decision and grouping layer) and keeping each scorer a
small function behind them, so that the methods of the first wave differ by a few lines.

### Proposed order

| step | experiment | the question it answers |
|---|---|---|
| 0 | A static threshold on the business KPIs | How far does a fixed limit on `sr` and `mrt` go? (The fixed-rate clock is done: `docs/scoring.md`.) Measured on 2026-12-10, below. |
| 1 | Robust z-score and CUSUM on the business KPIs only | **How many incidents are visible from the user side at all?** The ceiling of symptom-first detection, per reason and per component kind. |
| 2 | Robust z-score on a curated list of resource KPIs per component, agreement rule per component | How many incidents are visible on their own component, and at what false positive cost?  Measured on 2026-12-11, below, before step 1. |
| 3 | Same with plain z-score, EWMA, CUSUM, two-window test | Does the choice of test matter, or only the aggregation? |
| 4 | Step 2 with load normalisation; false positives by hour of day before and after | How much of the false positive count is the traffic ramps? Answered on 2026-12-15 by a reading, below: very little. Load normalisation is not built; a minimum deviation on the memory family was measured in its place. |
| 5 | Latency series from spans and from access logs, alone and added to step 2 | Do the network faults (43% of the incidents) become detectable, and how late? Measured on 2026-12-16, below, from the spans: 13 of the 23 on the tuning days, most at one minute. |
| 6 | Twin comparison; all KPIs instead of the curated list; SPOT thresholds | Can the curated list and the tuned thresholds be replaced by something that generalises? |
| 7 | One multivariate method per component (PCA or a forest) | Do combinations add detections that univariate tests miss? |
| 8 | Offline, Python only: a foundation model on the business KPIs; BOCPD | A comparison column against published methods; no serving. |

Steps 1 and 2 are the two halves of the main design question (symptom-first or
component-first, or the cascade of both), so they come before any refinement.

### Step 0, measured on 2026-12-10

Nine experiments (`experiments/static-threshold-*.toml`; the grid and its rule:
`.claude/decisions/architecture.md`, 2026-12-10), each replayed on the day scenarios of the
train and tuning days. No eval day was replayed. The values below are dated facts:
`just aggregate <experiment> tuning` prints the current ones.

| `sr_min` | `mrt_max_ms` | consecutive minutes | tuning score (95% interval over the incidents) | tuning found | tuning false positives | train score | train found | train false positives |
|---|---|---|---|---|---|---|---|---|
| 95 | off | 2 | 9.9 (2.0 to 19.8) | 5 of 50 | 0 | 4.6 | 3 of 43 | 2 |
| 75 | off | 2 | 5.9 (0.0 to 13.9) | 3 of 50 | 0 | 6.9 | 3 of 43 | 0 |
| 50 | off | 2 | 0.0 | 0 of 50 | 0 | 0.0 | 0 of 43 | 0 |
| off | 5,000 | 2 | 13.2 (4.1 to 23.8) | 11 of 50 | 6 | -1.3 | 5 of 43 | 11 |
| off | 10,000 | 2 | 5.4 (-0.6 to 12.3) | 4 of 50 | 2 | 2.3 | 2 of 43 | 2 |
| off | 30,000 | 2 | 0.0 | 0 of 50 | 0 | 0.0 | 0 of 43 | 0 |
| 95 | 5,000 | 1 | 4.1 (-6.1 to 15.3) | 11 of 50 | 16 | 0.3 | 8 of 43 | 16 |
| 95 | 5,000 | 2 | 13.5 (4.1 to 24.4) | 11 of 50 | 6 | -1.3 | 6 of 43 | 13 |
| 95 | 5,000 | 3 | 15.3 (5.2 to 26.3) | 11 of 50 | 4 | 4.4 | 6 of 43 | 8 |

The answer to the step's question: a fixed limit goes as far as the Tomcat network faults
and no further. Read on the best row (`static-threshold-sr95-mrt5000-c3`), all its
detections on the seven days:

- **What it finds**: 12 of its 17 matches are a network latency or packet loss fault on a
  Tomcat, with every service breaching from the minute of t0 (12 of the 15 such incidents
  of the seven days). The 5 others come from a run of `ServiceTest4` and the services slow
  with it, start up to 11 minutes after t0 and are probably coincidences; they bring about
  half of the tuning score.
- **What it misses**: 60 of the 76 misses have no breaching minute in their window. No high
  CPU incident is found (0 of 23), nor one on an IG or a Redis. Eight more are hidden by an
  episode already open: one episode for the whole system (the 2026-12-02 grouping) absorbs
  the next incident.
- **Its false positives** (12) are all on `mrt` with `sr` at 100: seven on `ServiceTest4`
  alone, two on minutes of two to seven requests, two system-wide slowdowns that neither
  the labels nor the exclusions list (03-04 07:55, 03-10 17:33).
- **Its floor on the delay** is three minutes: the persistence, since a row is available at
  the end of its minute.
- **Limits of the number**: the intervals of all nine overlap; the best row was chosen
  among nine on the same tuning days, so its score is optimistic; on the train days it does
  not clear zero. A second replay of 03-10 gave the same detections.

### Step 2, measured on 2026-12-11

Six experiments (`experiments/robust-z-*.toml`, the method `robust_z` of the detector; the
design, the list of series and the grid: `.claude/decisions/architecture.md`, 2026-12-11),
each replayed on the day scenarios of the train and tuning days. Step 1 was skipped: step 0
showed no signal on the business KPIs for the CPU, memory and disk incidents. No eval day
was replayed. The values below are dated facts: `just aggregate <experiment> tuning` prints
the current ones.

| z limit | agreeing series | window (min) | tuning score | tuning found | tuning false positives | train score | train found | train false positives |
|---|---|---|---|---|---|---|---|---|
| 10 | 2 | 60 | -113.8 | 42 of 50 | 212 | -398.8 | 37 of 43 | 428 |
| 10 | 3 | 60 | 8.3 | 29 of 50 | 49 | -79.3 | 34 of 43 | 140 |
| 20 | 2 | 60 | -4.0 | 35 of 50 | 79 | -158.0 | 36 of 43 | 211 |
| 20 | 3 | 60 | 28.1 | 21 of 50 | 14 | -4.5 | 29 of 43 | 62 |
| 20 | 3 | 30 | 29.6 (15.9 to 42.5) | 19 of 50 | 8 | 17.7 (4.1 to 31.1) | 29 of 43 | 42 |
| 20 | 3 | 180 | 26.1 | 22 of 50 | 18 | -6.8 | 29 of 43 | 65 |

The answer to the step's question: the CPU, memory and disk I/O incidents are visible on
their own component within about two minutes, and the false positive cost decides the
score. Read on the best row (`robust-z-z20-k3-w30`), all its detections on the seven days:

- **What it finds**: 45 of its 48 matches are on the labelled component. On the train days
  every high CPU (11), JVM CPU (3) and disk I/O (4) incident is found, and 5 of 7 high
  memory. The 7 JVM out-of-memory matches come from the CPU family on the right component,
  and 7 of the 9 disk I/O matches from the memory family: the detection is real, its family
  would name the wrong reason. Three matches are on another component (two coincidences,
  one detection given to an earlier incident's window by a scorer that does not read the
  component).
- **What it misses**, among the reasons in scope (11 incidents): the agreement rule against
  the shape of the data. With a 30-minute window and 10 points required, the slower series
  are often not scored (`_FSUsedSpace` on 66% of its points, the `sdb` series on 15 to
  23%), which costs the three tuning disk I/O misses; a constant reference hides a step
  (`MEMUsedMemPerc` is constant on 68% of its points); one filesystem gives two readings
  and three are asked. No disk space incident is found at 3 agreeing series, in any window
  (0 of 4). One miss is an episode already open on the component for another family. The
  network incidents (35 of the 93) are out of scope.
- **Its false positives** (50): 20 on 2021-03-05, the day without incident (7 when its
  traffic resumes). 14 at nightly minutes: a CPU rise on `Mysql01` and `apache02` at 23:52
  to 23:56 on nearly every day, a drop of the Tomcats' cache memory at 01:00, changes at
  midnight. 28 with nothing found in common, spread over 12 components and all six CPU and
  memory series. One follows a missed incident. The recovery of a fault deviating against a
  reference that absorbed it, feared in the design, is not seen: 0 or 1 case.
- **What stricter settings cost**: going from 2 to 3 series or from z 10 to 20 mostly loses
  network matches on another component, which were coincidences of a detector firing every
  few minutes. The reason that really pays is disk space. At 2 series, a third to a half of
  the disk space detections are one filesystem read twice.
- **Limits of the number**: the three windows are not separated (26 to 30 on tuning, far
  inside the interval), and part of the 30-minute window's lower false positive count comes
  from series it does not score. The best row was chosen among six on the same tuning days,
  so its score is optimistic. Every per-reason statement rests on 2 to 12 incidents. A
  second replay of 03-10 (60-minute window) gave the same detections.

### Step 2, after the reading: measured on 2026-12-15

Three changes followed the reading above (`.claude/decisions/`, the entries of 2026-12-15):
the matching reads the component a detection names (`docs/scoring.md`), an experiment can
open one episode per component and family, and disk space is detected by a rise of the
percentage used (at least 5 points within 5 minutes, one reading enough) instead of the
robust z. `robust-z-z20-k3-w30-rise5` is the best row above with the last two; both rows
below are scored with the new matching.

| experiment | tuning score (95% interval) | tuning found | on own component | tuning false positives | train score | train found | on own component | train false positives |
|---|---|---|---|---|---|---|---|---|
| `robust-z-z20-k3-w30` | 30.4 (16.6 to 44.2) | 19 of 50 | 19 | 8 | 17.6 (4.1 to 30.8) | 29 of 43 | 28 | 42 |
| `robust-z-z20-k3-w30-rise5` | 37.4 (23.5 to 51.3) | 23 of 50 | 23 | 9 | 7.6 (-5.9 to 20.7) | 30 of 43 | 29 | 53 |

- **Disk space is found**: 4 of 4 on the seven days (3 tuning, 1 train), where no robust z
  setting at 3 series found one. The rise rule wrote 7 detections in all: those 4 and 3 on
  the train days outside any labelled window (the train days hold unlabelled fills of the
  same shape).
- **One episode per component and family finds one more high CPU incident** on the tuning
  days (12 of 12) and writes more rows: 8 more memory detections and 3 more disk I/O on
  the train days, where a second family of a component used to extend the open episode.
  Most of them fall outside every window, which is what takes the train score from 17.6 to
  7.6.
- **The two sets of days disagree**, and both differences are inside the intervals: the
  change is not shown to be better or worse. The train days carry the day without incident
  and most of the nightly false positives.
- A second replay of 03-10 gave the same detections.

### Step 4, read and measured on 2026-12-15 and 2026-12-16

**The reading.** The 62 false positives of `robust-z-z20-k3-w30-rise5` (53 train, 9 tuning)
were read one by one, offline, with a Python copy of the detector that reproduces every
stored detection. The classes rest on thresholds chosen for the reading, and "large move"
on the size of the move alone (no log or trace was read).

| class | train | tuning | examples |
|---|---|---|---|
| large move on several series, no traffic or clock cause | 22 | 4 | `Tomcat02` CPU up 12 to 74 points on 5 days; disk bursts on the apaches up to 99% busy; the 2 unlabelled disk fills |
| the traffic changing by a factor of 1.5 or more in 30 minutes | 15 | 1 | 11 on 03-05, when the load comes back from zero |
| the same component and family at the same clock time on 2 days or more | 8 | 4 | Tomcat cache drop at 01:00; `Mysql01` and `apache02` at 23:53 to 23:55 on 4 of the 7 days |
| small move on a quiet series, no cause | 8 | 0 | a CPU series moving 0.85 points against a 30-minute scale of 0.035 |

- 03-05 carries 27 of the 53 train false positives; memory is the largest family (27 of 62).
- **Load normalisation would remove about 3 of the 53 train false positives and none on the
  tuning days** (estimate). The CPU series do follow the request count (Spearman 0.77 to
  0.97 for most kinds), but the load explains 2 to 3 points of a Tomcat's CPU and the false
  positives move 10 to 70. The memory series and the disk spikes do not follow the load.
  It is not built (`.claude/decisions/architecture.md`, 2026-12-15).

**The minimum deviation, measured.** A series of the memory family deviates only when its
z reaches `z_min` and its move is at least `spreads` times its spread over the four train
days (the normal state `series-spread-train-v2`, fitted by the step `fit_series_spread`).
Replays of 2026-12-16, new matching; the train days are in-sample for the spread.

| experiment | spreads | tuning score (95% interval) | tuning found | tuning false positives | train score (95% interval) | train found | train false positives |
|---|---|---|---|---|---|---|---|
| `robust-z-z20-k3-w30-rise5` | none | 37.4 (23.5 to 51.3) | 23 of 50 | 9 | 7.6 (-5.9 to 20.7) | 30 of 43 | 53 |
| `...-rise5-floor05` | 0.5 | 35.4 (21.6 to 49.4) | 22 of 50 | 9 | 8.9 (-5.6 to 22.8) | 27 of 43 | 46 |
| `...-rise5-floor1` | 1 | 38.4 (24.6 to 52.4) | 22 of 50 | 6 | 13.4 (-1.1 to 27.2) | 27 of 43 | 42 |
| `...-rise5-floor2` | 2 | 37.4 (23.5 to 51.4) | 21 of 50 | 5 | 12.3 (-1.1 to 26.1) | 25 of 43 | 39 |

- **Every difference is inside the intervals**: no value is shown to be better than none.
  At 1 spread the false positives go from 9 to 6 on the tuning days and from 53 to 42 on
  the train days, for 1 and 3 found incidents lost.
- **What is lost at 1 spread** is "high disk I/O read usage" (5 to 4 of 8 on the tuning
  days, 4 to 2 of 4 on the train days): Tomcat incidents that were found only through a
  small memory move, of the same size as the nightly cache drop. The third train loss is
  a network latency incident on `Tomcat04` that had been credited to `Tomcat01`'s 01:00
  cache drop.
- A second replay of 03-10 with `...-floor1` gave the same detections.
- Open: which value to keep, and whether to make the disk I/O incidents findable on the
  disk_io family (its `sdb` series are scored on 15 to 23% of their points).

### Step 5, measured on 2026-12-16

Two rules read the spans (`.claude/decisions/architecture.md`, 2026-12-16), on the base
`robust-z-z20-k3-w30-rise5-floor1`. They rest on two facts measured on the train days,
which correct section 3.3: every request that reaches a Tomcat is traced (Tomcat server
spans equal Tomcat access-log lines within 0.3% a day), and a span's role is readable from
its ids (a non-numeric `span_id` is a caller's client span; a span whose parent is one is
the callee's server span).

- **The gap of a call**: client span duration minus server span duration, the time between
  the two components: 1 to 5 ms in normal times, seconds during a network fault. Per
  caller > callee edge and minute (at least 10 calls), an edge crosses when its mean gap
  reaches a limit; a component is named when at least 2 crossing edges share it and no
  other component has as many.
- **The share of a tier**: a component's share of the server spans of its tier (the four
  Tomcats, the two of each other kind). A robust z on the trailing 30 minutes; only drops
  count. It covers the faults where calls stop arriving and there is no gap to measure.

| experiment | gap limit | share z | tuning score (95% interval) | tuning found | on own component | tuning false positives | train score (95% interval) | train found | train false positives |
|---|---|---|---|---|---|---|---|---|---|
| `robust-z-z20-k3-w30-rise5-floor1` (base) | | | 38.4 (24.6 to 52.4) | 22 of 50 | 22 | 6 | 13.4 (-1.1 to 27.2) | 27 of 43 | 42 |
| `robust-z-floor1-gap500` | 500 ms | | 57.1 (43.3 to 69.2) | 34 of 50 | 33 | 11 | 21.1 (8.1 to 32.3) | 35 of 43 | 51 |
| `robust-z-floor1-share10` | | 10 | 47.4 (35.2 to 60.8) | 31 of 50 | 31 | 15 | 14.5 (1.5 to 26.2) | 32 of 43 | 51 |
| `robust-z-floor1-gap500-share10` | 500 ms | 10 | 56.3 (44.4 to 68.2) | 37 of 50 | 36 | 18 | 17.8 (7.3 to 27.3) | 37 of 43 | 58 |
| `robust-z-floor1-gap250-share5` | 250 ms | 5 | 44.9 (32.1 to 56.0) | 38 of 50 | 36 | 31 | -13.7 (-24.2 to -4.2) | 37 of 43 | 86 |
| `robust-z-floor1-gap1000-share20` | 1000 ms | 20 | 61.3 (49.3 to 73.1) | 35 of 50 | 35 | 9 | 27.2 (15.5 to 37.4) | 36 of 43 | 48 |

- **The network faults are found**: with `gap1000-share20`, 13 of the 23 of the tuning days
  (latency 4 of 8, packet loss 9 of 15) and 9 of the 12 of the train days, where the base
  found none. Its score on the tuning days, 61.3, is above the upper bound of the base's
  interval (52.4); the two intervals still overlap by 3 points.
- **The strictest setting scores best on both sets of days**: it finds 2 or 3 incidents
  fewer than the looser ones and writes far fewer false positives (9 against 18 and 31 on
  the tuning days). The gap carries most of the gain; the share adds incidents and, at
  z 10, more false positives than incidents.
- **Delay**: the median over all found incidents is 60 s on the tuning days.
- **What is still missed on the tuning days** with `gap1000-share20` (15 of 50): 10
  network faults, 4 disk I/O, 1 memory. By component, 8 of the 15 are on the two Apaches,
  which have no spans.
- The thresholds were chosen while looking at the 12 network incidents of the train days;
  the tuning days were not read before these replays. On the train days the offline profile
  expected about 20 false positives from the two rules at 500 ms and z 10; the replay
  gives 16 more than the base (58 against 42).
- A second replay of 03-10 with `gap1000-share20` gave the same detections. About 840,000
  spans a day find no pair within 10 minutes (mostly client spans of calls to components
  that do not trace) and are dropped.
- Not read yet: the false positives and the misses of these experiments one by one.

### Step 5, the Apaches: measured on 2026-12-16

The Apaches have no spans. A third network rule reads their access log
(`.claude/decisions/architecture.md`, 2026-12-16): per Apache and minute, the number of
access-log lines; it deviates when the median of the last 30 minutes is at least 100 lines
and the minute's count is at most a ratio of that median. It needed bronze corrected
first: an Apache line is stamped at its request's start and is now available at that time
plus its duration (`.claude/decisions/storage-layout.md`, 2026-12-16).

| experiment | ratio | tuning score (95% interval) | tuning found | on own component | tuning false positives | train score (95% interval) | train found | train false positives |
|---|---|---|---|---|---|---|---|---|
| `robust-z-floor1-gap1000-share20` (base) | | 61.3 (49.3 to 73.1) | 35 of 50 | 35 | 9 | 27.2 (15.5 to 37.4) | 36 of 43 | 48 |
| `...-share20-apache03` | 0.3 | 65.5 (53.7 to 75.5) | 39 of 50 | 39 | 13 | 25.2 (14.6 to 34.0) | 38 of 43 | 54 |
| `...-share20-apache05` | 0.5 | 61.5 (51.4 to 71.4) | 40 of 50 | 40 | 19 | 21.4 (11.6 to 29.6) | 39 of 43 | 59 |

- **Four more incidents on the tuning days at ratio 0.3**, all network faults on the
  Apaches (`apache01` 5 of 5, `apache02` 3 of 7; the base had 3 and 1): network latency
  5 of 8, packet loss 12 of 15. On the train days, 2 more (all 12 network incidents but
  one are now found).
- **The cost is 4 false positives on the tuning days and 6 on the train days.** The score
  rises by 4 points on the tuning days and falls by 2 on the train days: both inside the
  intervals. Ratio 0.5 finds one incident more and writes 6 more false positives.
- **Still missed on the tuning days** at ratio 0.3 (11 of 50): 6 network, 4 disk I/O,
  1 memory.
- The bronze correction moved no other result: on each of the seven days the detections
  of the other rules are the same as the base's, row for row.
- A second replay of 03-10 with `...-apache03` gave the same detections.
- Not read yet: the false positives and the misses one by one.

### After the reading of step 5: disk I/O and the log gate, measured on 2026-12-16

**The reading.** The errors of `robust-z-floor1-gap1000-share20-apache03` were read on the
seven days (67 false positives, 16 misses), with an offline copy of the three network
rules that reproduces their 76 stored detections row for row.

- All 10 false positives of `log_count_drop` are the log collection stopping (every log
  file of a day ends at 23:55; all logs stop at 19:06 on 03-04), not faults.
- 8 of the 9 false positives of `edge_gap` and `tier_share` look like real unlabelled
  events; 6 are a docker host silent for 5 to 6 minutes while its twin serves the tier
  (judged on span counts and the business KPIs only). The ninth names a bystander
  (`MG01`) during a 25-minute system-wide slowdown on 03-10.
- All 28 network incidents found are matched by a network rule on their own component;
  none by another family or by chance. Median delay 60 s for `edge_gap` and `tier_share`,
  90 s for `log_count_drop`.
- The 7 network misses have 6 different causes (a share z of -17 or -18 against -20, 8
  calls against 10, a reference under 100 lines, a second Apache incident 17 minutes
  after the first inside the 15-minute quiet period, one incident visible on no series);
  no single change recovers more than 2, each at the price of as many false positives.
- The 12 "high disk I/O read usage" incidents all show a jump of
  `LOCALDISK-sdb_DSKReadWrite` by a factor of 380 to 23,000 within 6 minutes; the z family
  failed on its agreement of 3 (the other `sdb` series report every 4 minutes on Tomcats
  and MGs, `DSKRead` has a constant zero reference, 5 of the 12 are write-dominated).
  This corrects "scored on 15 to 23% of their points" above: measured here, 78 to 88% for
  `DSKReadWrite` and 28 to 35% for the 4-minute series.

**Two changes** (`.claude/decisions/architecture.md`, 2026-12-16): disk I/O leaves the z
families for a second rise rule on `LOCALDISK-sdb_DSKReadWrite` (a rise of `rise_min`
within 5 minutes), and `log_count_drop` gets a gate: a minute is not judged when the
Tomcat access log has fallen to less than half of what the Tomcat server spans did.

| experiment | disk I/O rise | gate | tuning score (95% interval) | tuning found | tuning false positives | train score (95% interval) | train found | train false positives |
|---|---|---|---|---|---|---|---|---|
| `...-share20-apache03` (base) | z family | no | 65.5 (53.7 to 75.5) | 39 of 50 | 13 | 25.2 (14.6 to 34.0) | 38 of 43 | 54 |
| `...-apache03-rw20k` | 20,000 | no | 70.5 (60.5 to 78.6) | 43 of 50 | 16 | 28.8 (20.8 to 35.2) | 40 of 43 | 55 |
| `...-apache03-rw50k` | 50,000 | no | 71.5 (61.5 to 79.6) | 43 of 50 | 15 | 29.9 (22.0 to 36.3) | 40 of 43 | 54 |
| `...-apache03-rw20k-gate` | 20,000 | yes | 74.2 (64.2 to 82.3) | 43 of 50 | 12 | 35.4 (27.4 to 41.8) | 40 of 43 | 49 |
| `...-apache03-rw50k-gate` | 50,000 | yes | 75.2 (65.2 to 83.3) | 43 of 50 | 11 | 36.5 (28.5 to 42.9) | 40 of 43 | 48 |

- **Disk I/O is found**: 8 of 8 on the tuning days and 4 of 4 on the train days, all on
  their own component, at both values. The replays give the offline estimates to the
  decimal (70.51 and 28.78 at 20,000).
- **The gate removes the log ends and nothing else**: 4 false positives on the tuning
  days and 6 on the train days, with the same incidents found and the same excluded
  detections.
- **50,000 against 20,000**: one false positive less on each set of days (the nightly
  Tomcat write), nothing lost.
- With `...-rw50k-gate`, every incident found is found on its own component (43 of 43
  and 40 of 40). Still missed on the tuning days (7 of 50): 6 network, 1 memory; on the
  train days (3 of 43): 2 memory, 1 packet loss.
- Each step is inside the interval of the one before; the whole path from the base of
  step 5 (38.4, interval 24.6 to 52.4) to 75.2 (65.2 to 83.3) is not.
- The false positives of the disk I/O rise have the shape of the labelled faults (the
  same volume peak and I/O wait; 5 of them on 03-05): probably unlabelled faults. The
  train days would score higher with no disk I/O rule at all (estimate 35.7 against 28.8
  before the gate); the rule is kept on the owner's decision.
- A second replay of 03-10 with `...-rw50k-gate` gave the same detections.
- Found by the reading and not fixed: on 03-04 the docker hosts' span timestamps run
  about 5 minutes 20 seconds behind their callers (the other six days are within
  milliseconds), so in a replay of that day their spans are available about 5 minutes
  early. The eval days were not checked.

### The frozen detector on the eval days, scored once on 2026-12-16

`robust-z-floor1-gap1000-share20-apache03-rw50k-gate` was frozen and, on the owner's
grant (`.claude/decisions/evaluation.md`, 2026-12-16), replayed once on the three eval
days. The train and tuning days were replayed again with the same build, after the bronze
correction of the docker span clock (`.claude/decisions/storage-layout.md`, 2026-12-16),
which moved the train score from 36.46 to 36.44 and nothing else.

| days | score (95% interval) | found | on own component | false positives (per hour of normal period) | duplicates | excluded | median delay, p90 |
|---|---|---|---|---|---|---|---|
| train (in-sample for the spread and the thresholds) | 36.4 (28.5 to 42.9) | 40 of 43 | 40 | 48 (0.59) | 2 | 20 | 120 s, 366 s |
| tuning (every choice was made here) | 75.2 (65.2 to 83.3) | 43 of 50 | 43 | 11 (0.23) | 5 | 16 | 60 s, 180 s |
| **eval (scored once)** | **29.8 (15.8 to 41.5)** | 28 of 43 | 28 | 30 (0.51) | 7 | 13 | 60 s, 240 s |

- **The eval score is above zero and far under the tuning score**: the two intervals do
  not overlap. The tuning number was optimistic; the eval days look like the train days.
- **Found**: 28 of 43 (65%, interval 51% to 77%), every one on its own component.

  | reason | incidents | found |
  |---|---|---|
  | high CPU usage | 10 | 6 |
  | high disk I/O read usage | 7 | 6 |
  | high disk space usage | 1 | 1 |
  | high memory usage | 1 | 1 |
  | network latency | 11 | 5 |
  | network packet loss | 13 | 9 |

  High CPU usage is the surprise: 23 of 23 on the train and tuning days, 6 of 10 here.
  By component the misses concentrate on `MG02` (2 of 7 found) and `Mysql02` (0 of 2).
- **False positives**: 30 in 59 hours, the rate of the train days, more than twice the
  tuning days'. The three days differ: 03-23 scores -11.2 (15 false positives, 6 of 14
  found), 03-24 36.7, 03-25 58.7.
- The errors of the eval days have not been read: reading them to change the detector
  would turn the eval days into tuning days (`ml-experiments`, rule 2).
- A second replay of 03-10 with the final build gave the same detections as before the
  bronze correction.

### The frame from 2026-12-16: one set of alert rules per component

After the eval score, two offline studies on the train and tuning days (a confirmation
stage over a sensitive first stage; twin comparison and SPOT limits) showed no gain over
the frozen detector on the tuning days: 74.6 and 74.1 against 75.2, inside the interval.
Both showed that what works depends on the component type and on the source. The owner
then set the frame of the detector
(`.claude/decisions/architecture.md`, 2026-12-16, the last two entries):

- **The model is the alerting practice of the Google SRE workbook**, as a
  Prometheus and Grafana set-up would apply it: explicit alert rules, each a metric, a
  static or moving threshold and a duration. Where the workbook alerts on what impacts the
  customer, this detector alerts on what `record.csv` labels as an incident.
- **The detection is decomposed by component, then by source** (CPU, memory, disk,
  network, logs and traces). For each component and each metric of a source, the search is
  for the algorithm and the threshold that find its labelled incidents with the fewest
  false positives. The earlier detector went the other way (one rule per source, the same
  threshold for every component).
- **The target is every incident found and, if possible, no false positive.** A result is
  read against that target, not only against the previous score.
- **Where the labels are too few to choose** (a component often has 0 to 2 incidents of a
  reason on the train days), the rule is the one an on-duty engineer would write, with its
  level placed from the normal behaviour of the series; the data only checks what it costs.
- The days keep their roles: chosen on the train days, checked on the tuning days,
  validated on the eval days.

### The rule levels, measured on 2026-12-17

The search the frame asked for was run offline first (2026-12-16, train and tuning days
only): 121,412 rules (metric, algorithm, threshold) per component. Chosen on the train
days they score 94.9 there and 38.0 on the tuning days: with 0 to 3 incidents per
component and reason, a rule chosen from the incidents memorises them (a random 17-minute
normal window already triggers about 200 rules). The rules kept are therefore the ones an
on-duty engineer would write, with levels placed at the 99.9th percentile of each series'
normal period on the train days (`pipelines/src/steps/fit_rule_levels.py`, version
`rule-levels-train-v2`), never on incidents
(`.claude/decisions/architecture.md`, 2026-12-16, "The detector becomes a rule table per
component type").

Replayed on the day scenarios, one build (0.1.0+912f1a539699):

| experiment | days | score (95% CI) | found | false positives (per hour) | duplicates | excluded | delay median / p90 |
|---|---|---|---|---|---|---|---|
| frozen `robust-z-...-gate` | train | 36.4 (28.5 to 42.9) | 40/43 | 48 (0.59) | 2 | 20 | 120 s / 366 s |
| frozen `robust-z-...-gate` | tuning | 75.2 (65.2 to 83.3) | 43/50 | 11 (0.23) | 5 | 16 | 60 s / 180 s |
| `rule-levels-v2` | train | 48.5 (35.1 to 60.1) | 31/43 | 19 (0.23) | 2 | 12 | 180 s / 300 s |
| `rule-levels-v2` | tuning | 71.5 (60.2 to 81.5) | 41/50 | 9 (0.19) | 12 | 16 | 180 s / 300 s |
| `rule-levels-v2-memory` | train | 38.0 (28.8 to 45.1) | 39/43 | 44 (0.54) | 8 | 22 | 180 s / 312 s |
| `rule-levels-v2-memory` | tuning | 71.0 (61.1 to 80.5) | 43/50 | 14 (0.29) | 17 | 22 | 180 s / 300 s |

- `rule-levels-v2`: CPU use and JVM CPU load above their level for 3 readings, the inbound
  client-minus-server gap above its level and the tier share under its level for 3
  readings (Tomcat, MG), and the frozen disk rises and Apache log count drop.
  `rule-levels-v2-memory` adds the rise of the non-cache memory percentage (all types) and
  of the JVM non-heap memory (MG, IG).
- The replays give exactly the offline estimates. On the tuning days the three detectors
  are inside each other's interval; the frozen one was tuned on those days and scored 29.8
  on the eval days, the rule levels take nothing from the tuning days.
- The memory rules find 8 more train incidents (all 5 OOM, 6 of 7 memory) and 2 more on
  tuning, for 25 and 5 more false positives.
- Still missed with the memory rules: on train, 2 high CPU on `IG02`, 1 memory on
  `Mysql02`, 1 packet loss on `MG02`; on tuning, 3 on `IG02` and 3 on `apache02` (2 high
  CPU, 1 latency, 3 packet loss among them) and the memory incident of `Mysql01`.
- The alerts come later than the frozen detector's (median 180 s against 60 to 120 s): a
  level must hold for 3 readings.
- The eval days have not been scored with these experiments.

### The floor and the IG rule, measured on 2026-12-17

Experiment `rule-levels-v3` (decision of 2026-12-17 in `.claude/decisions/architecture.md`):
`rule-levels-v2-memory` with a floor of 2 points under `memory_rise`, `user_cpu_high` in
place of `cpu_high` on IG with one level for the type, and the levels fitted without three
unlabelled CPU episodes of `IG02` (`scenarios/bank-fit-abnormal.toml`, normal state
`rule-levels-train-v3`). One build, `0.1.0+4c36cdba6f66`, on the ten day scenarios. The eval
days were scored under the owner's grant of 2026-12-17, their second scoring.

| days | score (95% interval) | found | on own component | false positives (per hour) | duplicates | excluded | delay median / p90 |
|---|---|---|---|---|---|---|---|
| train | 57.6 (48.6 to 64.3) | 40/43 | 40 | 29 (0.36) | 6 | 18 | 180 / 300 s |
| tuning | 79.9 (70.4 to 87.8) | 45/50 | 44 | 9 (0.19) | 17 | 19 | 180 / 276 s |
| eval | 52.3 (43.0 to 61.2) | 38/43 | 38 | 31 (0.53) | 10 | 7 | 180 / 258 s |

The frozen detector, tuned on the tuning days: 36.4, 75.2 and 29.8, with 40/43, 43/50 and
28/43 found and 48, 11 and 30 false positives.

- Nothing in this experiment was chosen on the eval days. The floor and the IG rule were
  chosen on the train days with the tuning numbers in view.
- Missed: train, `MG02` packet loss, `Mysql02` memory, `Tomcat03` disk I/O; tuning,
  `apache02` packet loss three times, `IG02` packet loss, `Mysql01` memory; eval, two high
  CPU, one disk I/O, one latency, one packet loss (`MG02` twice, `IG02`, `Mysql02`,
  `Tomcat03`).
- The distance to the target is in the false positives: 0.19 an hour on tuning, 0.36 on
  train (14 of the 29 on 03-05, the day without incident) and 0.53 on eval.
- `rule-levels-v2` and `rule-levels-v2-memory` cannot be replayed again: their normal state
  holds `cpu_high` rows for IG, which the rule table no longer assigns.

### The last pass before the freeze, measured on 2026-12-17 and 2026-12-18

Three offline studies on the train and tuning days came first (decision of 2026-12-17,
"The detector gets one last pass", in `.claude/decisions/architecture.md`; the eval days
were not read):

- **The 38 false positives of `rule-levels-v3`**: 18 look like a labelled incident on every
  KPI read and no rule tested separates them; 14 go with a parameter; 3 follow a JVM
  restart; 3 are one event alerted twice on a component. A corroboration module (two rules
  on a component, or two components of the call path) keeps at most 13 of the 43 train
  incidents.
- **Symptoms** (latency and availability per service and per component): about 36 of the 93
  incidents show beyond chance (48 seen, about 12 expected by chance), 26 of the 35 network
  faults and 22 of the 58 others. Normal latency has a heavy tail (median 33 ms, mean
  250 ms, 60-second timeouts): a mean above 500 ms holds on 23% of normal minutes. A
  symptom-only detector scores -44.3 and -10.8 with hand values on the user side, 16.9 and
  3.9 with each series against its own 99.9th percentile. The labelled incidents are
  resource faults on one instance of a redundant tier; most reach no user-facing signal.
- **The candidates of the last pass**, each alone and combined, with the range in which
  each hand value works.

Experiment `rule-levels-v4`: `rule-levels-v3` with one episode per component, a gap floor of
500 ms, the tier share at a static level of 0.05, a non-heap floor of 2 MB, the memory
rules silent for 60 minutes after a JVM restart, and a share drop rule on the Apaches
(normal state `rule-levels-train-v4`). One build, `0.1.0+8b773bf4215d`, on the seven day
scenarios of the train and tuning days. The replays give the offline estimates exactly.

| days | score (95% interval) | found | on own component | false positives (per hour) | duplicates | excluded | delay median / p90 |
|---|---|---|---|---|---|---|---|
| train | 70.2 (63.2 to 75.0) | 41/43 | 41 | 20 (0.25) | 1 | 12 | 180 / 300 s |
| tuning | 83.8 (75.9 to 89.9) | 46/50 | 45 | 7 (0.15) | 10 | 17 | 180 / 270 s |
| eval | 67.4 (56.0 to 76.4) | 38/43 | 38 | 18 (0.31) | 6 | 7 | 180 / 258 s |

Against `rule-levels-v3`: 57.6 (40/43, 29 false positives) and 79.9 (45/50, 9). The
intervals overlap on both roles.

- Gained: `MG02` packet loss of 03-07 (the static share level; the fitted one was 0) and
  `apache02` latency of 03-10 07:19 (the Apache share drop). Nothing is lost.
- Missed: train, `Mysql02` memory and `Tomcat03` disk I/O; tuning, `apache02` packet loss
  twice, `IG02` packet loss, `Mysql01` memory. Two of the six show on no signal tested.
- The distance to the target: 2 and 4 incidents missed, 20 and 7 false positives; 16 of the
  20 on train are of the kind no rule separates from a labelled incident (10 of the 20 are
  on 03-05).
- The gap floor and the Apache rule were chosen with the tuning days in view: without them
  tuning was estimated at 79.9 (44/50). The restart silence rests on one event.
- The eval days were scored once after the freeze, on the owner's grant of 2026-12-18 (their
  third scoring; build `0.1.0+42636c24d9d4`, the same code with this page changed).
  `rule-levels-v3` scored 52.3 there (38/43, 31 false positives): the same number found, 13
  false positives fewer, intervals overlapping. Missed: 2 high CPU, 1 disk I/O read, 1
  network latency, 1 packet loss, one each on `IG02`, `MG01`, `MG02`, `Mysql02` and
  `Tomcat03`. Per day: 62.9 (6 false positives), 61.6 (8) and 75.1 (4). The distance to
  the target on days the choices never saw: 5 incidents missed and 18 false positives.
- `rule-levels-v3` and earlier cannot be replayed again: the tier share now needs its
  static level.
- The detector is frozen on `rule-levels-v4`; the explainer is next.

### What to read in each result

Beyond the three metrics of rule 6:

- **Per reason and per component kind, as counts** (rule 12). The expected table of
  section 3.4 becomes a measured one; three incidents of "high JVM CPU load" will never
  give a rate.
- **The delay split in its parts**: sampling (when was the first abnormal point
  available), the test (how many points it needed), persistence, grouping. It tells which
  part to work on.
- **False positives by hour of day and by component**: ramps, night silence and the start
  of a replay each leave a signature.
- **Duplicates**: the measure of the grouping rule, and of symptoms spreading to callers.
- **A sample of false positives read by hand** (rule 13): some will be unlabelled
  failures that the exclusions do not list (they hold those visible on the business KPIs).
- **Misses against signal coverage**: a miss on a component without spans or logs is a
  different finding from a miss on a Tomcat.

### What can be done without labels, before or beside the experiments

Label-free, so allowed on any train day and useful to set expectations:

- the number of anomalies per hour each scorer produces on raw series (the false positive
  floor before aggregation), and how it falls with each aggregation rule;
- the share of series each method can handle at all (constants, counters, slow cadence);
- an offline segmentation (PELT) of a train day: how many regime changes a normal day
  holds;
- the fit of the load model: which series follow the traffic, and how tightly.

## 9. Open points for the owner

1. **The assignment of days** to train, tuning and eval: decided on 2026-12-02
   (`.claude/decisions/evaluation.md`; the roles are in `pipelines/src/scoring/day_roles.py`),
   so this point is closed and what follows is the reasoning of the time. Several methods here need train days for a normal
   state (load model, quantiles, curated list), and the first tuned threshold needs tuning
   days. The atypical days (03-04 at half load, 03-05 half idle) deserve a deliberate
   place: a detector should survive them, so they are more useful in tuning or eval than
   in train.
2. **The start of a replay run**: empty state, a state seeded from train days, or a
   warm-up period before the scored window. It decides whether the first incidents of a
   day can be found (the earliest noted in the dataset profile is at 00:53).
3. **Symptom-first, component-first, or cascade**: best decided after steps 1 and 2.
4. **The curated KPI list**: accepted as operator knowledge, or treated as a form of
   tuning on the fault types that must be learned from train days only.
5. **What a missing business KPI minute means**, with no clock message in the stream (open
   since 2026-11-27).
6. **Looking at incidents**: an exploratory read of what each reason looks like on train
   days would replace the "expected" column of section 3.4 by facts. It has to wait for
   point 1.

## Sources

Read or checked for this document:

- OpenRCA (ICLR 2025): <https://github.com/microsoft/OpenRCA>; the dataset profile in
  `docs/bank-dataset.md`.
- BARO, Pham, Ha, Zhang (FSE 2024): <https://arxiv.org/abs/2405.09330>.
- RCAEval, Pham et al. (2024-2025): <https://arxiv.org/abs/2412.17015>.
- TSB-AD, Liu and Paparrizos (NeurIPS 2024): <https://github.com/TheDatumOrg/TSB-AD>.
- The owner's primer, chapter 6 (`rca.md`, outside the repository).

Cited from memory, to be checked before being quoted elsewhere:

- Adams and MacKay, *Bayesian Online Changepoint Detection* (2007), arXiv 0710.3742.
- Kim et al., *Towards a Rigorous Evaluation of Time-series Anomaly Detection* (AAAI
  2022), arXiv 2109.05257; Wu and Keogh, *Current Time Series Anomaly Detection Benchmarks
  are Flawed* (2021), arXiv 2009.13807.
- Siffer et al., SPOT and DSPOT (KDD 2017); Hochenbaum, Vallis and Kejariwal, S-H-ESD
  (Twitter, 2017); Page, CUSUM (1954).
- Liu, Ting and Zhou, Isolation Forest (2008); Guha et al., Random Cut Forest (ICML 2016);
  Tan, Ting and Liu, Half-Space Trees (IJCAI 2011); Yeh et al., Matrix Profile (2016).
- Xu et al., Donut (WWW 2018); Su et al., OmniAnomaly (KDD 2019); Audibert et al., USAD
  (KDD 2020); Xu et al., Anomaly Transformer (ICLR 2022); Tuli et al., TranAD (VLDB 2022).
- He et al., Drain (ICWS 2017); Du et al., DeepLog (CCS 2017); Guo et al., LogBERT (2021);
  Yu et al., *Deep Learning or Classical Machine Learning? An Empirical Study on Log-Based
  Anomaly Detection* (ICSE 2024).
- Liu et al., TraceAnomaly (ISSRE 2020); Yu et al., MicroRank (WWW 2021); Li et al.,
  TraceRCA (IWQoS 2021); Shan et al., epsilon-Diagnosis (WWW 2019).
- Beyer et al., *The Site Reliability Workbook*, chapter 5, "Alerting on SLOs" (2018).
