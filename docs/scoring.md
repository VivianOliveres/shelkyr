# The score of an experiment

Written on 2026-12-02. It says how Shelkyr turns the detections of an experiment into one
number, where the formula comes from, and what the number does not say. The code is the
definition (`pipelines/src/scoring/detection.py`); when it disagrees with this page, the
code wins and this page is corrected. Why this was chosen over the alternatives:
`.claude/decisions/evaluation.md`, 2026-12-02. The values marked "measured" are dated
facts: `just calibrate-nab` prints the current ones.

## What is wanted

The owner's requirement (2026-12-01): one normalised number per experiment, so that two
experiments are compared at a glance.

- Points for detecting an incident, more when the detection is early.
- Points lost for a false positive.
- 100 when every incident is detected at once and nothing else is raised.

The three metrics of the first decision (detection rate, detection delay, false positives
per hour of normal period) stay in every table beside the score: the score does not say
which of them moved.

## What was found

| source | what it gives |
|---|---|
| Numenta Anomaly Benchmark (NAB), Lavin and Ahmad 2015 [1], and its reference code [2] | the formula used here: a window around each labelled anomaly, a credit that falls with the delay inside the window, a cost per false positive, a normalisation between a detector that never fires and a perfect one |
| NAB's application profiles [1][3] | the weights: a detection and a miss weigh 1; a false positive weighs 0.11 in the standard profile and 0.22 in the "reward low false positives" profile. The paper sets the standard weight "such that random detections made 10% of the time would get a zero final score on average", and calls the two other profiles "somewhat arbitrary" |
| OpenRCA [4] | nothing for detection: it scores a root cause answer (time within one minute, component, reason) on a window where a failure is known to exist, so it has no false positive |
| Reviews of evaluation metrics [5][6][7] | no metric is right in general, the choice must fit the task; NAB's score is criticised for its fixed numbers, for having no lower bound, and for resisting random detectors poorly |
| Scoring with a credited segment ("point adjustment") [8] | to avoid: a random detector beats published methods under it |
| Practitioner guides [9] | false alerts cost the trust of on-call engineers; one guide aims at a precision above 80% even at the cost of missed incidents. Vendor material, not a controlled study |

## The formula

It is NAB's, as its code computes it, on Shelkyr's detection window and matching rule (the
`rca-evaluation` skill: the window, a match, a duplicate, a false positive).

`s(y) = 2 / (1 + e^(5y)) − 1`, and `s(y) = −1` when `y > 3`.

| event | points |
|---|---|
| a detection matched to an incident | `s(y) / s(−1)`, with `y` its position in the incident's window: −1 at the window's start, 0 at its end. The start earns exactly 1, the end 0 |
| a duplicate (a detection inside a window whose incidents are all matched) | 0 |
| a false positive | `w · s(y)`, a loss, with `y` the time since the end of the latest window before it, counted in window lengths: almost nothing just after a window, the full `w` from three window lengths on, and the full `w` when no window came before it in the run |
| a missed incident | −1 |

`S` is the sum of the points over the experiment's runs, `N` the number of incidents.

**score = 100 · (S + N) / 2N**

A detector that never fires scores 0 (`S = −N`); one that fires at the start of every window
and nowhere else scores 100 (`S = N`). The score has no lower bound: enough false positives
make it negative. With no incident (`N = 0`) it is undefined. Over several runs the points
and the incidents are summed first and the score computed once; it is never a mean of
scores.

The score is printed with a 95% interval **over the incidents only**: the incidents are
resampled with their points, and the cost of the false positives is held fixed. It says how
much the score depends on which incidents were found and how early; it says nothing of the
uncertainty on the false positives. A detector that finds every incident has a narrow
interval for that reason alone.

Two rules that are NAB's and that the owner accepted on 2026-12-02:

- **A duplicate costs nothing.** NAB credits one detection per window and ignores the
  others. The duplicates stay counted in the table.
- **A false positive just after a window costs less than a full one.** A detection one
  minute after the window closed is a late detection more than a false alarm.

Where this differs from NAB's code: time is continuous here and NAB counts rows; NAB keeps
the best detection of a window, Shelkyr the matched one, which is the earliest; NAB leaves
out a learning period at the start of each file and Shelkyr has none; a false positive looks
for the window before it inside its own run only.

## The weight of a false positive

`w` is calibrated as NAB's standard profile is: it is the value at which a detector firing
at random 10% of the time scores zero on average. Here the random detector draws once per
minute, over the ten day scenarios. `just calibrate-nab` computes it and fails when the
constant of the scoring module (`NAB_A_FP`) is not that value rounded to two decimals.

Measured on 2026-12-02 (10,000 draws, 136 incidents, 240 hours):

| step of the random detector | `w` | incidents it finds | its false positives |
|---|---|---|---|
| 30 seconds | 0.11 | 97% | 2,436 |
| **1 minute (the one used)** | **0.18** | 83% | 1,212 |
| 5 minutes | 0.30 | 30% | 242 |

So one false positive costs 0.18 of a perfect detection: between five and six false
positives cancel one incident detected at once.

The owner's first position was a `w` of 2 or more, because a platform that pages an
engineer wrongly loses their trust. The calibrated value was preferred because it has a
rule behind it. The concern stands, and it is what NAB's stricter profile is for: a second
profile can be added without changing this one.

## What the score does not say

- **The step sets `w`.** "10% of the time" needs a unit. One minute is the grain of the
  labels and of the business KPIs; the table above shows how much another unit moves the
  weight. NAB's unit is one data point.
- **A clock does not score zero.** Measured on 2026-12-02, on the ten day scenarios:

  | detector that reads no telemetry | score |
  |---|---|
  | fires at random 10% of the minutes | about 0 (by construction) |
  | fires every 60 minutes | 9 |
  | fires every 30 minutes, counted from the replay's start | 16 |
  | fires every 15 minutes | 40 |

  The calibration makes the *random* detector score zero. A clock whose period fits inside
  the window finds every incident with fewer detections than the random one, and scores 40.
  A method is worth something above 40, not above 0.
- **Some false positives are not false.** The telemetry holds failures that the labels do
  not list (`docs/bank-dataset.md`): detecting one costs `w`. The score understates a good
  detector by an amount nobody knows.
- **`w` was computed on all ten days**, from the positions of the incidents only. It fits
  no detector and reads no telemetry, but it is fixed before any method that reads
  telemetry is scored, and is not changed after.

## Sources

1. A. Lavin, S. Ahmad, "Evaluating Real-time Anomaly Detection Algorithms – the Numenta
   Anomaly Benchmark", 2015. https://arxiv.org/abs/1510.03336
2. NAB reference code, `nab/sweeper.py` (the scaled sigmoid, the points of each event) and
   `nab/runner.py` (the normalisation). https://github.com/numenta/NAB
3. NAB application profiles.
   https://raw.githubusercontent.com/numenta/NAB/master/config/profiles.json
4. OpenRCA, ICLR 2025.
   https://proceedings.iclr.cc/paper_files/paper/2025/file/d29b8d53678015079e1d245c023e49d2-Paper-Conference.pdf
5. "A Problem-Oriented Taxonomy of Evaluation Metrics for Time Series Anomaly Detection",
   2025. https://arxiv.org/abs/2511.18739
6. S. Sørbø, M. Ruocco, "Navigating the metric maze: a taxonomy of evaluation metrics for
   anomaly detection in time series", 2024.
   https://link.springer.com/article/10.1007/s10618-023-00988-8
7. "Anomaly Detection in Predictive Maintenance: A New Evaluation Framework for Temporal
   Unsupervised Anomaly Detection Algorithms", 2021. https://arxiv.org/abs/2105.12818
8. S. Kim et al., "Towards a Rigorous Evaluation of Time-series Anomaly Detection", 2021.
   https://arxiv.org/abs/2109.05257
9. incident.io, "AI Root Cause Analysis: Accuracy Testing Guide".
   https://incident.io/blog/ai-root-cause-analysis-accuracy-testing-guide
