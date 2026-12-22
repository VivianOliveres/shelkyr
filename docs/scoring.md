# The score of an experiment

Written on 2026-12-02; the matching updated on 2026-12-15; the explainer's score added on
2026-12-18. It says how Shelkyr turns the
detections of an experiment into one number, where the formula comes from, and what the
number does not say. The code is the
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

## Matching a detection to an incident

Updated on 2026-12-15 (`.claude/decisions/evaluation.md`, "A detection that names a
component is matched first to an incident on that component"). The detections are taken in
order of time, then of sequence, in two passes.

1. A detection that names a component goes to the earliest incident not yet matched on
   that component whose detection window contains it.
2. Every detection still unmatched is matched by time alone: to the earliest incident not
   yet matched whose window contains it, whatever its component. Inside a window whose
   incidents are all matched, it is a duplicate; outside every window, excluded or a false
   positive (below).

A detection without a component (the static threshold, the fixed rate) only takes the second
pass: those experiments score as they did before this date. A match on another component
stays a match. Each table also reports **found on own component**: the incidents whose
matched detection names the incident's component, as a count out of the incidents. For a
detector that names no component it is 0, and the table says so.

The first pass can give an incident a later detection than time alone would (its own
component's, after another component's): its credit below is that later detection's.

## The formula

It is NAB's, as its code computes it, on Shelkyr's detection window and matching rule (the
section above, and the `rca-evaluation` skill: the window, a match, a duplicate, an
excluded detection, a false positive).

`s(y) = 2 / (1 + e^(5y)) − 1`, and `s(y) = −1` when `y > 3`.

| event | points |
|---|---|
| a detection matched to an incident | `s(y) / s(−1)`, with `y` its position in the incident's window: −1 at the window's start, 0 at its end. The start earns exactly 1, the end 0 |
| a duplicate (a detection inside a window whose incidents are all matched) | 0 |
| an excluded detection (inside an unlabelled failure, below) | 0, and it is absent from `S` |
| a false positive | `w · s(y)`, a loss, with `y` the time since the end of the latest incident's window before it, counted in window lengths: almost nothing just after a window, the full `w` from three window lengths on, and the full `w` when no window came before it in the run |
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

## The unlabelled failures are left out

Decided by the owner on 2026-12-02. The telemetry holds failures every user felt that
`record.csv` does not list. A detector should fire on them, so a detection there is not
scored at all.

- The list is `scenarios/bank-exclusions.toml`: 17 episodes over the ten days, each
  examined by hand (`just episode-evidence`), in two categories. **Strict** (10): at least 6
  of the 11 services failing for 5 minutes. **Loose** (7): a milder failure of at least 3
  services.
- An episode's window runs from one minute before the first minute visibly wrong to 15
  minutes after the first minute back at level: the margins of an incident's window.
- A detection inside it and outside every incident's window is **excluded**: neither a
  match nor a false positive. Where the two windows overlap, the incident's wins.
- The excluded time leaves the normal period (15.5 of 204.1 hours on the ten day
  scenarios).
- Every table says, per category, how many episodes hold an excluded detection, out of
  those the scored windows reach. It is information, not part of the score.
- Four incident scenarios (`2021-03-09-01` to `-04`) lie wholly inside one episode: they
  have no normal period, so no false positive is possible there and their rate per hour is
  undefined. They only say whether the incidents are found.
- A result records the version of the list it was scored with (`scoring.exclusions_sha256`);
  results scored with two lists are not pooled.

Where this differs from NAB's code: time is continuous here and NAB counts rows; NAB keeps
the best detection of a window, Shelkyr the matched one (the earliest on the incident's
component, else the earliest); NAB leaves
out a learning period at the start of each file and Shelkyr has none; a false positive looks
for the window before it inside its own run only.

## The weight of a false positive

**`w` = 1**: one false positive cancels one incident detected at once (`NAB_A_FP` in the
scoring module). Decided by the owner on 2026-12-02, for this reason: a platform that pages
an on-call engineer wrongly loses their trust, so a false alert must cost as much as a
detection earns. A detector has to be right more often than wrong to score above zero.

It is the strictest weight NAB's formula allows: the paper bounds the false positive weight
at 1 [1]. The owner's first position was 2 or more; 1 was kept because it stays inside the
published method, and because some false positives of this dataset are not false (below).

How the value was reached. The numbers of this part were measured before the unlabelled
failures were left out, and are kept as they were when the decision was taken. NAB's own
rule was tried first: the weight at which a detector
firing at random 10% of the time scores zero on average. `just calibrate-nab` computes it.
Measured on 2026-12-02 over the ten day scenarios (10,000 draws, 136 incidents, 240 hours):

| step of the random detector | weight at which it scores zero | incidents it finds | its false positives |
|---|---|---|---|
| 30 seconds | 0.11 | 97% | 2,436 |
| 1 minute | 0.18 | 83% | 1,212 |
| 5 minutes | 0.30 | 30% | 242 |

That rule was dropped: at 0.18 a clock that fires every 15 minutes, reading no telemetry,
scored 40, because it finds every incident with fewer detections than the random detector.
Zero did not mean "knows nothing". The scores of the fixed-rate experiments on the ten day
scenarios, computed from their measured parts:

| `w` | every 15 min | every 30 min, from the replay's start | every 60 min |
|---|---|---|---|
| 0.18 | 40 | 16 | 9 |
| 0.33 | −3 | −6 | −1 |
| **1** | **−192** | **−101** | **−47** |
| 2 | −474 | −243 | −116 |

Every clock scores below zero from 0.33 on. At 1 they are far below: a result above zero
is not explained by firing on a schedule.

With the unlabelled failures left out (measured on 2026-12-02), the three clocks score
−170, −92 and −42 at `w` = 1, and the weight at which the random detector of one minute
scores zero is 0.19.

**How a result is read.** The bar is a score above zero: zero is a detector that never
fires. No baseline row sits in the results tables. One number is kept for scale: **a clock
that fires every 15 minutes scores −170 over the ten day scenarios** (it finds the 136
incidents and raises 739 false positives; 62 more of its detections fall in unlabelled
failures and are excluded). Before the exclusions it scored −192.

What `w` = 1 means for a detector that finds all 136 incidents at once, by its false
positives over the ten days: 10 (one a day) leave it at 96, 50 at 82, 189 (one an hour of
normal period) at 31.

## What the score does not say

- **Which part moved.** Two experiments with the same score can differ in everything: the
  table keeps the detection rate, the delay and the false positives beside it.
- **Some false positives are still not false.** The exclusions cover the unlabelled
  failures visible on the business KPIs of several services. A failure that only one
  component's telemetry shows is not in the list: detecting it costs a whole perfect
  detection. The score understates a good detector by an amount nobody knows.
- **The exclusion windows were set by one reading.** A window set too wide gives a detector
  time where it cannot be wrong; the 03-09 morning alone is about 9.5 hours.
- **The interval covers the incidents only** (above).
- **`w` is frozen.** It was chosen on 2026-12-02 from the positions of the incidents of all
  ten days and from the fixed-rate experiments, which read no telemetry. It is not changed
  once a method that reads telemetry has been scored.

## The explainer's score at the supplied-trigger stage

Written on 2026-12-18 (`.claude/decisions/evaluation.md`, "The explainer is scored on
triggers at t0"). The code is the definition: `pipelines/src/scoring/root_cause.py` for the
metric, `pipelines/src/scoring/supplied_trigger.py` for the stage, and the command
`just score-explainer <train | tuning | scenarios> --wait <s>`.

**What is scored.** Rule 9 of the `rca-evaluation` skill. For each labelled incident, a
trigger is supplied at its t0, carrying the time and nothing else. The explainer reads
telemetry up to the trigger time plus a wait and gives at most three ranked candidates
(component, reason, time). A candidate is right on the component and on the reason when it
equals the label, and on the time when it lies within one minute of t0. The table gives each
element alone, all three on one candidate, and component and reason together on one candidate
whatever its time (`comp+reason`, metric `root_cause.component_reason_top<k>`, added on
2026-12-19: runs logged before it lack the metric), at top-1 and top-3, as counts out of the
incidents, with a 95% bootstrap interval resampled by incident (the seed and resamples of the
detection rate). A component or reason off the closed lists of the module is invalid: it is
counted and is right on nothing, never mapped to the nearest value. The triggers are
explained in order of time across every scenario of the list. The first line of the table
names the day roles pooled, the stage and the wait.

**The waits.** Three are measured, 3, 5 and 10 minutes (`WAITS`); 3 minutes is the
detector's median delay on `rule-levels-v4`. Which one the end-to-end stage keeps is the
owner's call, after the tuning days.

**The number to beat.** Until the explainer has a score of its own (rule 11), it is the
constant of `explainer.constant`. That constant reads no telemetry: it names the most
frequent component and the most frequent reason of the train days' labels (Tomcat01, high
CPU usage, from 43 incidents) at the trigger time, as one candidate. Measured on 2026-12-18,
wait 180 s; top-3 equals top-1, since there is one candidate:

| days | component | reason | all three | MLflow run (experiment `explainer-result`) |
|---|---|---|---|---|
| tuning (50 incidents) | 8/50, 16% [6%, 28%] | 12/50, 24% [12%, 36%] | 1/50, 2% [0%, 6%] | `6ed7eb5972904d2f9753f91e644cd972` |
| train (43 incidents, in-sample) | 6/43, 14% [5%, 26%] | 11/43, 26% [12%, 40%] | 1/43, 2% [0%, 7%] | `0612e793296846d98b81f85fc9bc2735` |

Both runs sit on commit `b4db8c5`, which holds the code that made them; they are tagged
`git_dirty=true` because this page was not committed yet. The train row is in-sample (the constant was counted on
those labels) and says so; the tuning row is the bar.

**The time is given at this stage.** The trigger is t0, so an explainer that names the
trigger time is always right on the time: the constant scores 50/50. The time element is not a
measure of the explainer here, and "all three" is component and reason together. The metric
is not changed for it; the table and the MLflow run (tag `time_given_by_trigger`) say so.
The time measures something only end to end, where the trigger is a detection.

**What the number does not say.**

- **What the platform does.** The trigger is supplied: an incident the detector misses, or
  finds late, is still explained here. The end-to-end stage, on the detector's real
  detections, is scored afterwards, and the two are reported apart (rule 10).
- **Whether a candidate is useful when it is wrong.** The right component with the wrong
  reason counts for the component alone; a neighbour on the call path counts for nothing.
- **Whether the mix of incidents will hold.** The constant is as good as the train days'
  mix is like the other days'. It is not: network packet loss is 4 of 43 incidents on train
  and 15 of 50 on tuning.
- **Small segments.** Some reasons have two or three incidents on a role's days: their
  breakdown rows are counts, not rates.

### The rules explainer `rules-v1`, measured on 2026-12-18

The first explainer that reads telemetry (`pipelines/src/explainer/rules.py`; the design:
`.claude/decisions/architecture.md`, 2026-12-18). Components where a rule of the frozen
detector decided come first, then the component whose rarest cause family is the most
unusual against the control windows of the train days (normal state
`family-calibration-train-v2`); the reason comes from a fixed table. Two sources: `rules`
(with the detector's rule decisions) and `families` (the calibrated families alone).
Candidates: the first component with its two likeliest reasons, then the second component.

Tuning days, 50 incidents, counts of incidents right on the first candidate and within the
three (`just score-explainer tuning --explainer rules-v1 ...`; no rule or value was changed
after these numbers were seen):

| source | wait | component | reason | both | both, top-3 | MLflow run |
|---|---|---|---|---|---|---|
| constant | any | 8 | 12 | 1 | 1 | `6ed7eb5972904d2f9753f91e644cd972` |
| rules | 180 s | 44 | 38 | 35 | 46 | `1f5fa12641564812aba30b7fddd3b44a` |
| rules | 300 s | 46 | 42 | 39 | 48 | `c57f5da0aae143c8b06e11697b2b9f58` |
| rules | 600 s | 47 | 39 | 36 | 49 | `b0f749c4eb894c74bfb09e7b840fb6cd` |
| families | 180 s | 40 | 29 | 28 | 39 | `26731a22a96e46ebb3c69a137574b815` |
| families | 300 s | 37 | 27 | 26 | 35 | `5b26417ac66949e4bc42b0f3928639d1` |
| families | 600 s | 33 | 21 | 20 | 35 | `b761d61532f24f168f603e236410323f` |

Train days, in-sample (the rules were written from these 43 incidents), `rules`: both right
first on 32, 36 and 38 of 43 at the three waits; `families`: 28, 27 and 29.

- **The interval** of 39 of 50 is 33 to 45 (95%, resampled by incident): the three waits are
  inside each other's intervals, and so are the changes of the review pass.
- **The `rules` rows are flattered on the tuning days**: the detector's rules were designed
  with those days in view. The table of a run says so (`RULES IN VIEW`). The `families` rows
  owe nothing to that history. The eval days are not scored.
- **The 11 misses at 300 s**: 7 have the right component and name network latency for a
  packet loss (the right reason is the second candidate); the error lines on the Apaches,
  which separate the two on the train days, do not appear on the tuning days. Two come from
  a rule of `Tomcat02` that stays raised for two hours on 03-09 and outranks the incident's
  component, one from two rules deciding at once, one from a near tie.
- The runs were logged from the working tree before its commit (`4febd7b`).

### The rules explainer `rules-v2`, measured on 2026-12-18

The one pass the owner allowed before the eval days (`.claude/decisions/architecture.md`,
2026-12-18, "The explainer waits 300 s and gives the first component twice; `rules-v2` fixes
two rules before the eval days"). `rules-v1` is unchanged and still runs
(`--explainer rules-v1`); `rules-v2` (`--explainer rules-v2`) changes two rules and nothing
else (`pipelines/src/explainer/rules.py`, `Version`). Both were designed on the four train
days only (scratch `rules-v2/`), then measured once on the tuning days.

**A rule raised long before the trigger ranks nothing.** A run is the decisions of one rule
on one component, split where two consecutive ones are the detector's quiet period apart or
more (15 minutes, `quiet_minutes` of `rule-levels-v4`), as the detector opens a new episode.
The detector groups per component; a run is per rule so that a rule raised for hours on a
component does not swallow the new rule an incident raises on the same component. A rule whose run started over 15 minutes before the trigger is dropped
from the evidence: it neither ranks its component first nor names its reason. The component
can still rank by its cause families. Train evidence: the rules of the labelled component
start 0 to 5 minutes after t0 on the 43 incidents at 300 s (0 to 10 at 600 s), never
before it. Over the four whole train days the frozen detector's rules make 97 runs, the
longest 14 minutes, those near a label at most 9 minutes. At none of the 43 train triggers
does another component hold a rule run that started before the trigger. So 15 minutes is
"raised longer than any run of the train days". The train days hold no standing rule, so
they bound the value from one side only: it was never tested there against a standing rule.

**Packet loss against latency by the spread of the slowed calls.** On the 12 network
incidents of the train days (8 latency, 4 packet loss), the error counters of the network
KPIs stay at 0 under both reasons. TCP connections and packets fall and `TCP-FIN-WAIT` rises
under both. The dataset has no span status. The Apaches' non-2xx lines appear only on the
two packet losses whose calls ran into the 60 s timeout, which is the `rules-v1` splitter.
What separates the two is the shape of the slowed calls. A delay slows every call by about
the same amount. Lost packets are sent again after timeouts that double, so the calls they
slow are slowed by amounts far apart. For the inbound calls of a component (MG and Tomcat,
the callees of the inbound gap rule) slower than 1 s, the ratio q90 / q10 of their gaps
(client duration minus callee duration) at 300 s:

| reason | incidents with 5 or more slow calls | q90 / q10 |
|---|---|---|
| network latency | Tomcat04, Tomcat01, Tomcat02, MG01 (Tomcat03: 4 calls) | 1.02, 1.01, 1.01, 2.68 (1.00) |
| network packet loss | MG02, Tomcat04, Tomcat01 | 4.10, 9.55, 12.70 |

The rule: with 5 or more slow calls (the train packet loss on MG02 has exactly 5), a ratio of
3 or over is a packet loss and under 3 a latency. Otherwise the Apache errors decide, as in `rules-v1`. Two latency incidents have no
slow call by 300 s (Tomcat02 on 03-04, MG01 on 03-06 15:36), and the Apaches emit no span:
neither Apache incident of the train days (one of each reason) gets a reading. At 600 s the
window also holds the recovery: Tomcat03's latency reads 13.98 and becomes a packet loss.

Train days, 43 incidents, in-sample (both rules were written from them), source `rules`,
design D1; counts with their 95% bootstrap interval resampled by incident:

| version | wait | component | reason | both | both, top-3 | MLflow run |
|---|---|---|---|---|---|---|
| rules-v1 | 180 s | 37 [32, 41] | 33 [27, 38] | 32 [26, 37] | 35 [29, 40] | `97e62172f9ee4bd3a843a2f99e016ede` |
| rules-v2 | 180 s | 37 [32, 41] | 33 [27, 38] | 32 [26, 37] | 35 [29, 40] | `00ad66176aa548f0a68a2f0b7f2dcf24` |
| rules-v1 | 300 s | 41 [38, 43] | 36 [31, 40] | 36 [31, 40] | 39 [35, 42] | `030fe0235d4e4352b6a001f94937ed98` |
| rules-v2 | 300 s | 41 [38, 43] | 37 [32, 41] | 37 [32, 41] | 39 [35, 42] | `b9a3f696934143f98ba3df15a0f7364e` |
| rules-v1 | 600 s | 43 [43, 43] | 38 [34, 42] | 38 [34, 42] | 42 [40, 43] | `ad4a968bff4d4d0f948aabe648f0c3fc` |
| rules-v2 | 600 s | 43 [43, 43] | 39 [35, 42] | 39 [35, 42] | 42 [40, 43] | `ed4f16b8d0134616b2771071e705eba8` |

Tuning days, 50 incidents, same columns:

| version | wait | component | reason | both | both, top-3 | MLflow run |
|---|---|---|---|---|---|---|
| constant | any | 8 | 12 | 1 | 1 | `6ed7eb5972904d2f9753f91e644cd972` |
| rules-v1 | 180 s | 44 [39, 48] | 38 [32, 43] | 35 [29, 41] | 46 [42, 49] | `e1aa56b53edb46328780e86a873315fc` |
| rules-v2 | 180 s | 46 [42, 49] | 41 [36, 46] | 39 [34, 45] | 46 [42, 49] | `375722dbdd56498db07ba8c9256ba9e4` |
| rules-v1 | 300 s | 46 [42, 49] | 42 [37, 47] | 39 [33, 45] | 48 [45, 50] | `07263185b7ca4dc58d10f23e6cb0bd3c` |
| rules-v2 | 300 s | 47 [43, 50] | 45 [41, 49] | 43 [38, 47] | 48 [45, 50] | `02fb42e522d1498dbdc5fce315aeac47` |
| rules-v1 | 600 s | 47 [43, 50] | 39 [33, 44] | 36 [30, 42] | 49 [47, 50] | `8d47aedc5b9543fd8a4ffd87b7ff556b` |
| rules-v2 | 600 s | 48 [45, 50] | 41 [35, 46] | 39 [33, 44] | 49 [47, 50] | `3f3c3b2212f1436687bb2dd9ccb78962` |

- **The tuning number of `rules-v2` was chosen with the tuning days in view.** Its two
  rules were written from the train days, but the misses they fix were found on the tuning
  days, and the pass was decided after reading them. 43 of 50 is a tuning number, not a
  measure of what the explainer does on unseen days. The eval days, not read, are that
  measure. The `RULES IN VIEW` line of the `rules-v1` rows holds for these rows too.
- **The gain is inside the intervals**: at 300 s, both right first goes from 39 to 43 of
  50, and each count lies inside the other's interval. It is four incidents, read one by one
  below, not a measured improvement.
- **Same code, same result.** The `rules-v1` rows are runs of the current code. Their
  candidates equal, incident by incident, those of the runs first reported for `rules-v1`
  (`dfb6eff`, `1f5fa126`, `c57f5da0`, `b0f749c4`; 0 of 193 incidents differ). Two runs of
  `rules-v2` on the train days at 300 s give the same candidates on all 43 incidents
  (`b9a3f696`, `2f5b52d8`). The runs are tagged `git_dirty=true` (logged before the commit,
  from the tree at `39bab3c`), except the `rules-v2` tuning row at 300 s: it was scored
  again on the committed code (`9a529ff`), after the review made a run split at a gap of
  the quiet period or more, as the detector groups. Its counts equal those of the first
  run (`b765ccd8`); the 180 s and 600 s rows were not scored again.

**What changed on the tuning days, per incident.** At 180 s and 300 s no incident gets
worse. At 300 s, four get better: three packet losses on MG01 and MG02 (spread slow calls)
and apache02 on 03-09 00:13, no longer outranked by Tomcat02's `tier_share_low`, dropped as
standing (also at the triggers of 01:18 and 01:57). The other incident that rule outranked (IG02 on 03-09 01:18) still
has a wrong first component: apache02 in place of Tomcat02. At 600 s, two latency incidents
of Tomcat01 (03-09 03:20 and 03-10 08:42) get worse: they become packet loss, as Tomcat03
does on the train days at 600 s. The longer window holds slowed calls from after the fault
that widen the spread.

**The 7 misses of `rules-v2` on the tuning days at 300 s**, and what they share:

- 4 packet losses on an Apache (apache01 03-09 12:25; apache02 03-10 07:02, 03-12 08:26 and
  15:33), 3 of them named as latency with the right component, and 15:33 with no rule at all
  (Tomcat03 ranks first). An Apache emits no span, so the slow-call rule has nothing to read.
  The Apache errors do not appear on these days. The train days have one Apache packet loss
  (apache02, 03-06), also missed: no signal for it was found on train.
- 1 packet loss on MG02 (03-12 06:03) with tight slow calls (q90 / q10 = 1.13): the rule
  reads latency. This is the case where the train-designed rule fails.
- 1 packet loss on IG02 (03-09 01:18): no rule decides on IG02, which is not among the three
  candidates (apache02 ranks first). An IG is not a callee of the inbound gap rule, so the
  slow-call rule has nothing to read either.
- 1 high CPU usage on Tomcat04 (03-09 01:57) with two rules at once: IG02's `user_cpu_high`
  outranks Tomcat04's `cpu_high` (out of this pass, as decided).

Five of the seven are packet losses on components without inbound spans (the Apaches, an IG),
where neither the slow calls nor the Apache errors give a reading on these days.

## The explainer's score at the end-to-end stage

Written on 2026-12-19 (`.claude/decisions/evaluation.md`, "The end-to-end stage explains each
detection of the frozen detector"; `rca-evaluation` rule 10, "what the platform does"). The
code is the definition: `pipelines/src/scoring/end_to_end.py` for the stage,
`pipelines/src/scoring/end_to_end_result.py` for the command
`just score-end-to-end <train | tuning | scenarios> --wait <s> [--explainer ... --calibration ...]`,
which takes the arguments and the explainers of `just score-explainer`.

**What a trigger is.** One `detection` row of the frozen detector `rule-levels-v4`, from the
latest `done` run on each day scenario, the runs `just aggregate` pools (the same function:
nothing is replayed, and a scenario without such a run refuses the result). The trigger carries
the detection time and nothing else: the explainer reads telemetry up to that time plus the
wait (300 s here) and never receives the component the detection names, its verdict or the
incident it matched. The detections are explained in time order across all the runs, and the
explainer keeps nothing from one call to the next. A detection explained with no candidate is
dismissed ("no root cause found").

**Two detection rows.** The detection scoring module scores the detections twice: every one
(the detector alone, the row of `just aggregate`), and with the dismissed ones removed first
(the detector and the explainer). `rules-v2` dismisses nothing, so the two rows are equal in
the runs below; the code path is tested with an explainer that dismisses.

**How a candidate reaches an incident.** Through the matching of rule 8, on the row with the
dismissals removed: an incident's candidates are those of the detection matched to it. An
incident without a matched detection has no candidate and is wrong on every element. A
duplicate's candidates reach no incident. Root cause is reported over every incident (the
platform) and over the detected ones (the explainer behind the detector).

**The time now measures something.** A candidate's time is the detection time, right when
within one minute of t0 (`TIME_TOLERANCE`). The detector reads once a minute and its delays
are whole minutes, so a candidate is on time only when the detection comes in the minute of
t0: 8 of 43 incidents on train, 6 of 50 on tuning. "All three" is now component, reason and
time together.

### `rules-v2` end to end, measured on 2026-12-19

`rules-v2`, source `rules`, design D1, calibration `family-calibration-train-v2`, wait 300 s,
on the runs of `rule-levels-v4` (build `0.1.0+8b773bf4215d`). Train days: in-sample (the
rules, the levels and the calibration were written or fitted on them). Tuning days: the
detector's rules were designed and `rules-v2` was chosen with them in view; the numbers there
are tuning numbers, not a measure on unseen days. No eval day was read. Counts with their 95%
bootstrap interval resampled by incident. The runs were logged from the working tree on top
of `483ec24`, before its commit (`git_dirty=true`).
Both `rules-v2` results were scored again on the committed code (`93629b2`): train
`6c9ba4944b5f4ee2b0b4513356dff719`, tuning `76dbb50e2db94c85903b083bd0fdc535`. Their
detection rows and their root-cause counts at top-1 and top-3 equal the ones below.

| detection row | days | NAB score [interval] | detected [interval] | own component | delay median / p90 | false positives, per hour of normal period | duplicates | excluded | detections |
|---|---|---|---|---|---|---|---|---|---|
| every detection | train | 70.17 [63.19, 75.04] | 41/43 [0.88, 1.00] | 41/43 | 180 s / 300 s | 20, 0.245/h over 81.60 h | 1 | 12 | 74 |
| dismissed removed | train | 70.17 [63.19, 75.04] | 41/43 [0.88, 1.00] | 41/43 | 180 s / 300 s | 20, 0.245/h over 81.60 h | 1 | 12 | 74 |
| every detection | tuning | 83.81 [75.91, 89.85] | 46/50 [0.84, 0.98] | 45/50 | 180 s / 270 s | 7, 0.146/h over 47.93 h | 10 | 17 | 80 |
| dismissed removed | tuning | 83.81 [75.91, 89.85] | 46/50 [0.84, 0.98] | 45/50 | 180 s / 270 s | 7, 0.146/h over 47.93 h | 10 | 17 | 80 |

The delay is over the detected incidents. The day without incident, 2021-03-05 (train), on
both rows: 10 false positives over 22.92 h of normal period, 0.436 per hour (its verdicts in the
run's `result/matching.json`, its normal period from the scoring of replay run `bc3385dc`,
MLflow `bc3385dce41b49768017e77114e35078`, the same exclusion list); the other 10 fall on the
three train days with incidents, 0.170 per hour over 58.68 h. That day has almost no traffic
for nine hours, so its rate says little about a busy day. The tuning days have no day without
incident. The table logged by these runs (`result/table.txt`) predates the per-hour rate, the
delay and this split in the table; the metrics above are the ones the runs logged.

The every-detection rows equal those of `just aggregate rule-levels-v4 train | tuning`
(MLflow `ee201c0047214405a20b4c4468c89ffa`, `f6d2e3ff19c04f8786f034e5de99030e`).

Root cause, train (43 incidents, 41 detected), MLflow `724eb32d2d7c47029576f7855f9d9602`:

| element | top-1, every incident | top-3, every incident | top-1, detected | top-3, detected |
|---|---|---|---|---|
| component | 41/43 [0.88, 1.00] | 41/43 [0.88, 1.00] | 41/41 [1.00, 1.00] | 41/41 [1.00, 1.00] |
| reason | 36/43 [0.72, 0.95] | 41/43 [0.88, 1.00] | 36/41 [0.78, 0.95] | 41/41 [1.00, 1.00] |
| time | 8/43 [0.07, 0.30] | 8/43 [0.07, 0.30] | 8/41 [0.10, 0.32] | 8/41 [0.10, 0.32] |
| all three | 7/43 [0.05, 0.26] | 8/43 [0.07, 0.30] | 7/41 [0.07, 0.29] | 8/41 [0.10, 0.32] |

Root cause, tuning (50 incidents, 46 detected), MLflow `381ca52428d94aca8663e8ea33521a65`:

| element | top-1, every incident | top-3, every incident | top-1, detected | top-3, detected |
|---|---|---|---|---|
| component | 46/50 [0.84, 0.98] | 46/50 [0.84, 0.98] | 46/46 [1.00, 1.00] | 46/46 [1.00, 1.00] |
| reason | 38/50 [0.62, 0.88] | 46/50 [0.84, 0.98] | 38/46 [0.72, 0.93] | 46/46 [1.00, 1.00] |
| time | 6/50 [0.04, 0.22] | 6/50 [0.04, 0.22] | 6/46 [0.04, 0.24] | 6/46 [0.04, 0.24] |
| all three | 6/50 [0.04, 0.22] | 6/50 [0.04, 0.22] | 6/46 [0.04, 0.24] | 6/46 [0.04, 0.24] |

Per reason, every incident, counts at top-1 (component, reason, time, all three):

| reason | train: incidents | train: c / r / t / all | tuning: incidents | tuning: c / r / t / all |
|---|---|---|---|---|
| JVM Out of Memory (OOM) Heap | 5 | 5 / 3 / 3 / 3 | 2 | 2 / 0 / 0 / 0 |
| high CPU usage | 11 | 11 / 11 / 0 / 0 | 12 | 12 / 12 / 0 / 0 |
| high JVM CPU load | 3 | 3 / 3 / 0 / 0 | 0 | |
| high disk I/O read usage | 4 | 3 / 3 / 1 / 1 | 8 | 8 / 8 / 2 / 2 |
| high disk space usage | 1 | 1 / 1 / 1 / 1 | 3 | 3 / 3 / 3 / 3 |
| high memory usage | 7 | 6 / 6 / 1 / 1 | 2 | 1 / 1 / 0 / 0 |
| network latency | 8 | 8 / 7 / 1 / 1 | 8 | 8 / 6 / 1 / 1 |
| network packet loss | 4 | 4 / 2 / 1 / 0 | 15 | 12 / 8 / 0 / 0 |

The per-component tables are in each run's `result/table.txt`. The constant explainer end to
end, the number to beat (rule 11), scores 0/43 and 0/50 on all three (component 6/43 and 8/50,
reason 11/43 and 12/50; MLflow `7a34d34452e8411e95fb683799c13cf7`,
`ce21020d015e4678a02ae10f584f8103`).

**The first component is the detection's own.** A new detector episode always starts a fresh
rule run on the component it names, and `rules-v2` ranks a component with a rule first: on
41 of 41 train matches and 45 of 46 tuning matches, its first component is the one the
detection names. The component element end to end is almost "found on own component", and
says little about the explainer apart from the detector.

**Against the supplied-trigger stage**, incident by incident (rules-v2 at 300 s, train
`09074d45d2114bfd92eea9823c9ec373`, tuning `02fb42e522d1498dbdc5fce315aeac47`), on component and reason together at top-1, the "all three" of
that stage, where the time is given (scratch `end-to-end/compare.py`; times in UTC):

| days | right at both stages | supplied only | end to end only | neither |
|---|---|---|---|---|
| train (43) | 34 | 3 | 2 | 4 |
| tuning (50) | 37 | 6 | 1 | 6 |

At top-3: train 39, 0, 2, 2; tuning 46, 2, 0, 2. Why the 9 incidents right at the supplied
stage are wrong end to end:

- **Not detected: 2**, both on tuning (apache02 packet loss 03-09 00:13, Mysql01 memory 03-12
  02:12).
- **Detected late, so the windows sit later: 7.** At a trigger time T and a wait of 300 s,
  `rules-v2` uses four intervals (`explainer/rules.py`, `explainer/calibration.py`): it reads
  telemetry over [T − 2 h, T + 300 s] (`LOOKBACK`); it judges the rules and the families'
  points in (T − 60 s, T + 300 s] (`TRIGGER_LEAD`); it scores those points against a
  reference, the same series' points in [T − 60 min, T − 60 s] (`REFERENCE_SPAN`); and a rule
  whose run started more than 15 min before T counts for nothing (`standing_after`). These 7
  were detected 3 to 4 minutes after t0, so T is the detection, not t0, in all four. The
  judged window opens 2 to 3 minutes after t0 and runs 3 to 4 minutes further into the
  incident; the incident's first 2 to 3 minutes are out of it and inside the reference,
  where they raise the normal the window is scored against. Checked on these 7, train and
  tuning days only (scratch `end-to-end/window_check.py`, times in UTC):
  - 3 OOMs of Tomcat02 read as high memory (03-06 19:59, 03-09 08:23, 03-10 09:51). A memory
    rise names an OOM only with the GC or OOM log family abnormal (p below 0.01). No OOM log
    line is there from t0 − 10 min to the end of the window; the GC log lines burst from
    about 1 to 60 a minute from t0 + 1 min to t0 + 5 min, then fall back. With T = t0, the
    burst is judged against a quiet reference: GC p 0.004 to 0.006, the OOM is named. With T
    at the detection, 2 or 3 of the burst minutes are in the reference and the rest in the
    judged window: GC p 0.043 to 0.067, not abnormal, and the rise reads as high memory.
  - 3 latency incidents read as packet loss (Tomcat03 03-06 06:46, Tomcat01 03-09 03:20 and
    03-10 08:42). The split counts only the calls slower than 1 s (`LossSplit.slow_gap_ms`)
    known in the judged window, with no reference. 1 to 7 such calls (gaps of 16 to 30 s) are known in t0's minute; 58
    to 84 (gaps of 1 to 15 s) become known about 5 minutes after t0, after T + 300 s for
    T = t0 and inside the window for T at the detection. Their spread, 7.0 to 14.4, names
    packet loss, as at the 600 s wait. Here the later end of the window is the cause; the
    first-minute calls are in the reference but the split does not use one.
  - 1 packet loss reads as latency (MG02 03-06 16:32). The split needs 5 slow calls
    (`LossSplit.min_slow_calls`); 2 are
    known in t0's minute and 4 after t0 + 3 min. With T = t0 the window holds 5 (spread
    4.1, packet loss); at the detection the first 2 are before the window opens and 4 remain.
- **Matched to a detection on another component: 0. Other: 0.**
- **Candidate time off**: it takes every incident whose detection came more than a minute
  after t0 off "all three": 36 of 43 and 38 of 50 right on component and reason together at
  top-1, 7 and 6 on all three.

The 3 right end to end only: a later window helps where the signal comes late (Mysql02 memory
03-04 06:57 and Tomcat02 latency 03-04 11:22, both detected 8 minutes after t0), and IG02's
rule, which outranked Tomcat04 at t0 (03-09 01:57), is out of the window at the detection.

**What the misses share** (rule 13). The detector's 6 misses are the hard cases of the
supplied stage: MySQL memory (Mysql02 train, Mysql01 tuning), a disk I/O on Tomcat03 (train),
packet loss on components without inbound spans (apache02 twice and IG02, tuning). The wrong
reasons of the 13 detected incidents with a wrong first reason are the two splitters: packet
loss against latency (9), and an OOM named high memory (3) or high JVM CPU load (1). Both
read signs near t0 that a window opened after the detection leaves out, puts in the
reference, or mixes with later calls.

**The non-incident detections.** On each false positive (20 train, 7 tuning), `rules-v2` names
the detection's own component with the reason of the rule that fired: on train, disk I/O 9,
disk space 2, JVM CPU 2, memory 2, network 3, CPU 1, OOM 1; on tuning, disk I/O 3, JVM CPU 3,
latency 1. No standing rule was dropped and no symptom family (latency, errors) was abnormal
at any of them. On 9 of the 10 tuning duplicates it names another component, mostly the one
of the incident under way (MG02's `tier_share_low` on 03-09). The excluded detections are where
symptoms show: a symptom family is abnormal at 11 of 12 on train and 11 of 17 on tuning, and
`rules-v2` names packet loss or latency at the Apaches' log count drop (8 on tuning) or a
memory rise with an OOM.

**Proposal, not applied: a dismissal rule.** Studied on the train days only (scratch
`end-to-end/evidence.py`, `dismissal.py`), scored by the detection module with the dismissed
detections removed. Nothing in `rules-v2`'s evidence separates the 20 false positives from the
41 matches. At every detection, a rule has just decided on the detection's component; no
rule is standing; the rarest family is as rare (p 0.002 to 0.07 against 0.002 to 0.11). A
symptom family is abnormal at 3 of the 41 matches (the Apaches' `log_errors`, 2021-03-07-day
detections 5, 15 and 19) and at 0 of the 20 false positives: dismissing a detection with no
abnormal symptom family would also dismiss 38 of the 41 matches. The best simple rule found: **dismiss a detection whose
only rule is a disk I/O rise on the only component with a rule**. On train it dismisses 9
detections: 7 false positives and 2 matches (Tomcat01's two disk I/O incidents, 03-06 19:21 and
03-07 07:41). Incidents found go from 41 to 39, false positives from 20 to 13, the score from
70.17 to 73.69, inside the interval. Frozen from train, then counted on tuning: it dismisses 2
false positives and 5 matches (tuning has 8 disk I/O incidents), found 46 to 41, score 83.81
to 75.93. It trades found incidents for false positives against the target (every incident
found), and it does not carry over: the recommendation is not to adopt it. The false
positives look like real resource events (disk reads, memory rises) on the named component
that no label covers.

**Proposal, not applied: an onset estimate for the candidate's time.** Train days only, the 41
detected incidents (scratch `end-to-end/onset.py`), error = estimate − t0:

| estimate | within 1 min | median error | 10th to 90th percentile | all three at top-1 |
|---|---|---|---|---|
| detection time (today) | 8/41 | 180 s | 1 to 396 s | 7 |
| first decision of the rule that nominated the first component | 10/41 | 180 s | 0 to 396 s | 9 |
| first reading of that rule's held run (a rise: the lowest point it rose from) | 23/41 | 0 s | −240 to 216 s | 19 |
| detection time − 180 s, the median train delay | 23/41 | 0 s | −179 to 216 s | 21 |
| a rise at its decision, any other rule at its held run's first reading | 30/41 | 60 s | 0 to 240 s | 27 |

The median shift gives the same 23/41 with the median of the other three train days (leave
one day out). The last row was chosen after reading the train errors, so it is in-sample
twice over. A rise is measured from the lowest point of its 5-minute window, which is often the
window's first minute, too early. Any of them leaves `rules-v2` unchanged in what it names: only
the time element moves. The owner chose to apply one, with the windows moved to it: `rules-v3`,
below.

**Open for the owner** (the entry's "Open"): adopting a dismissal rule (none recommended);
the candidate's time as an onset estimate; and where the read window sits after a
detection. A window anchored at the estimated onset rather than at the detection would read
what the supplied stage read near t0, and 7 of the 9 lost incidents come from the window.

### `rules-v3`, measured on 2026-12-19

The owner's decision of 2026-12-19 (`.claude/decisions/architecture.md`, "`rules-v3` estimates
the onset of the incident, states it as the candidate's time and reads from it"). `rules-v3`
is `rules-v2` plus an estimate of the onset (`pipelines/src/explainer/rules.py`, `V3`);
`rules-v1` and `rules-v2` are unchanged and still run. The explainer dismisses nothing, so
the two detection rows end to end are equal, and equal to those of `rules-v2` above.

**The estimate.** At a trigger T read up to R = T + 300 s, the evidence of `rules-v2` names
the first component. Its onset is the earliest start of the runs of its rules that decided in
(T − 60 s, R], standing ones excepted. A run's start comes from how the rule decides
(`Holding`, `rule_onset`):

- a value rule decides at the third reading in a row beyond its level, so its run starts at
  the first of the three;
- a reading that stands at the end of the minute it counts (the trace rules, the log share
  drop, the log count drop) starts at that minute's start;
- a rise is measured from the lowest point of the 5 minutes before it, so its run starts at
  the first reading over the latest such lowest point.

The decision is first walked back along the readings that decided in a row. The onset is never
after T and never over 15 minutes before it (`onset_within`: a run that started earlier is
standing). When the first component has no rule, the onset is T. It uses the telemetry known
at R and the trigger's time, nothing else: no label and nothing from the detection but its
time.

**Where it reads from.** The evidence is read again with the onset O in place of T: the rules,
the families, the slow calls and the standing test in (O − 60 s, O + 300 s], and the families'
reference in [O − 60 min, O − 60 s]. The read limit stays R, and O + 300 s is at most R. The
judged window ends at O + 300 s, not at R: the controls of the calibration were scored on
windows of exactly that length, and on train the read limit as the end puts the recovery
back in the window (Tomcat03 on 03-06 06:46 UTC is named packet loss again, below). Every
candidate's time is O.

A known limit: read again from O, the evidence can rank first another component than the one
whose onset O is, and the candidates are then that ranking's, still at O. It happened on none
of the 84 train triggers (43 at t0, 41 matched detections); the code leaves it as it is
(`explainer/rules.py`, module docstring).

**The train study** (scratch `rules-v3/onset_raw.py`, `onset_forms.py`, `onset_pass2.py`; train
days only, in-sample; times in UTC; error = estimate − t0, end to end on the 41 detected train
incidents; at a trigger at t0 on the 43 train incidents, how often the estimate moves the
onset off t0):

| estimate | end to end: within 1 min | median error | 10th to 90th percentile | min, max | at t0: moved | at t0: within 1 min |
|---|---|---|---|---|---|---|
| detection time (`rules-v2`) | 8/41 | 180 s | 1 to 396 s | 0, 480 s | 0/43 | 43/43 |
| first decision of the first component in the window | 10/41 | 180 s | 0 to 396 s | 0, 480 s | 0/43 | 43/43 |
| run start, a rise at its earliest lowest point | 23/41 | 0 s | −240 to 216 s | −300, 360 s | 13/43 | 32/43 |
| run start, a rise at its latest lowest point | 29/41 | 60 s | −120 to 216 s | −240, 360 s | 11/43 | 38/43 |
| run start, a rise at the first reading over its latest lowest point | 29/41 | 60 s | 0 to 216 s | −120, 360 s | 2/43 | 42/43 |
| the same, a minute-end reading from its minute's start (**kept**; from the `rules-v3` train runs below) | 29/41 | 0 s | 0 to 216 s | −120, 360 s | 2/43 | 42/43 |
| detection time − 180 s, the median train delay | 23/41 | 0 s | −179 to 216 s | −180, 300 s | 43/43 | 0/43 |

The fixed shift is the only fitted constant. Fitted on each three train days and applied to the
fourth (leave one day out), it is 180 s every time and gives the same 23/41. It moves every
trigger at t0 by 3 minutes, so it is not sensible at the supplied stage. The kept form has no
fitted value. It and the row above it differ only on the minute-end readings (a median error
of 0 s against 60 s, both within the tolerance), and the windows placed from them differ on
one incident: with the onset taken at the minute's start, the judged window of Tomcat03 on
03-06 06:46 ends a minute earlier and it is named latency, not packet loss. That is in-sample
and rests on one incident; the reason for the form is how a trace reading is stamped. The rule
of the first component that decided first, or the earliest of its rules, give the same onsets
on train.

**The two choices rest on the same incident.** The minute's start and the judged window's end
(below) are not two pieces of evidence: Tomcat03 on 03-06 06:46 is right only with both. With
both, 39 of 41 are right on component and reason end to end; with either one alone, 38; with
neither, 38. Each choice has a reason of its own (how a trace reading is stamped; the length
of the windows the calibration was scored on), but on train the data decided them together,
on one incident.

The kept form at t0 moves 2 of 43 train triggers: Redis02's CPU on 03-03 23:01 by 60 s (still
within the tolerance), and IG02's disk space on 03-06 07:19 by 120 s, a rise from a low point
3 minutes before t0.

The window's end, on train, component and reason together right first (the windows placed from
the kept onset, scratch `rules-v3/onset_pass2.py`, which reproduces `rules-v2`'s logged
candidates on all 84 train triggers):

| onset | judged window up to | end to end (41 detected) | at t0 (43) |
|---|---|---|---|
| the detection time (`rules-v2`) | the read limit | 36 | 37 |
| kept form | onset + 300 s (**kept**) | 39 | 37 |
| kept form | the read limit | 38 | 37 |
| the row above it in the first table (minute-end readings not moved) | onset + 300 s | 38 | 37 |
| the row above it in the first table (minute-end readings not moved) | the read limit | 38 | 37 |

The design above was fixed on the train days, then each stage was scored once on the tuning
days; nothing of `rules-v3` was changed after (the sha256 of the explainer's files, taken
before the tuning runs, still matched after them).

**Results.** Source `rules`, design D1, calibration `family-calibration-train-v2`, wait 300 s.
Counts with their 95% bootstrap interval resampled by incident, at top-1 / top-3; MLflow
experiment `explainer-result`. Train is in-sample (the rules and the estimate were written on
it). The tuning numbers are chosen ones: `rules-v3` was designed after reading the tuning days'
end-to-end misses, and the detector's rules were designed with those days in view; the eval
days, not read, are the clean measure. The `rules-v3` rows cite the runs made on the committed code (`2714f12`); their counts at top-1 and top-3 equal those of the runs first made on the working tree (`6b6c3d00`, `f4049829`, `c63ffdf4`, `e4bff0c5`), on which tuning was read once per stage. The `rules-v2` rows were logged from a working tree (`git_dirty=true`), except the tuning ones. The `rules-v2` train rows are runs of the current code,
equal incident by incident (times included) to the runs cited above (`09074d45`, `6c9ba494`; 0
of 43 differ at each stage). The `comp+reason` of the `rules-v2` tuning rows, logged before that
element existed, is recomputed by `scoring.root_cause` from their logged candidates (scratch
`rules-v3/pool_from_artifact.py`, which reproduces every logged metric of the eight runs).

Supplied trigger at t0, every incident:

| days | version | component | reason | time | all three | comp+reason | MLflow run |
|---|---|---|---|---|---|---|---|
| train (43) | rules-v2 | 41 [0.88, 1.00] / 41 | 37 [0.74, 0.95] / 40 | 43 [1.00, 1.00] / 43 | 37 [0.74, 0.95] / 39 | 37 [0.74, 0.95] / 39 [0.81, 0.98] | `b7eb8854c2c24ee1a5f937abcc7857f9` |
| train (43) | rules-v3 | 41 [0.88, 1.00] / 41 | 37 [0.74, 0.95] / 40 | 42 [0.93, 1.00] / 42 | 36 [0.72, 0.93] / 38 | 37 [0.74, 0.95] / 39 [0.81, 0.98] | `eca9492d6d024447abe2f9b9e01839f0` |
| tuning (50) | rules-v2 | 47 [0.86, 1.00] / 49 | 45 [0.82, 0.98] / 49 | 50 [1.00, 1.00] / 50 | 43 [0.76, 0.94] / 48 | 43 [0.76, 0.94] / 48 [0.90, 1.00] | `02fb42e522d1498dbdc5fce315aeac47` |
| tuning (50) | rules-v3 | 47 [0.86, 1.00] / 49 | 45 [0.82, 0.98] / 49 | 47 [0.86, 1.00] / 47 | 41 [0.72, 0.92] / 45 | 43 [0.76, 0.94] / 48 [0.90, 1.00] | `232860c86f6a43d0bfc3e31a290a676e` |

End to end, on the detections of `rule-levels-v4`, every incident (an undetected one has no
candidate):

| days | version | component | reason | time | all three | comp+reason | MLflow run |
|---|---|---|---|---|---|---|---|
| train (43) | rules-v2 | 41 [0.88, 1.00] / 41 | 36 [0.72, 0.95] / 41 | 8 [0.07, 0.30] / 8 | 7 [0.05, 0.26] / 8 | 36 [0.72, 0.95] / 41 [0.88, 1.00] | `9f07e7ae7a9349c590fb93398442f439` |
| train (43) | rules-v3 | 41 [0.88, 1.00] / 41 | 39 [0.81, 0.98] / 41 | 29 [0.53, 0.81] / 29 | 28 [0.51, 0.79] / 29 | 39 [0.81, 0.98] / 41 [0.88, 1.00] | `1ed179733c3b405ab56e1be4db8ceadb` |
| tuning (50) | rules-v2 | 46 [0.84, 0.98] / 46 | 38 [0.62, 0.88] / 46 | 6 [0.04, 0.22] / 6 | 6 [0.04, 0.22] / 6 | 38 [0.62, 0.88] / 46 [0.84, 0.98] | `76dbb50e2db94c85903b083bd0fdc535` |
| tuning (50) | rules-v3 | 46 [0.84, 0.98] / 46 | 42 [0.74, 0.94] / 46 | 35 [0.56, 0.82] / 35 | 31 [0.48, 0.76] / 35 | 42 [0.74, 0.94] / 46 [0.84, 0.98] | `8972f8b28e774f34a724a3187260bffe` |

Over the detected incidents only (41 train, 46 tuning), `rules-v3` end to end: comp+reason
39/41 [0.88, 1.00] and 42/46 [0.83, 0.98] at top-1; time 29/41 [0.56, 0.85] and 35/46 [0.63,
0.89]; all three 28/41 [0.54, 0.83] and 31/46 [0.52, 0.80]. The onset error end to end
(candidate time − t0, detected incidents): train median 0 s, 10th to 90th percentile 0 to 216 s,
−120 to 360 s; tuning median 0 s, −18 to 120 s, −180 to 240 s. The detection rows of the
`rules-v3` end-to-end runs equal those of `rules-v2` (NAB 70.17 train, 83.81 tuning; 20 and 7
false positives; on 2021-03-05, 10 over 22.92 h).

- **End to end, the gain on comp+reason is inside the intervals**: 36 to 39 of 43 on train and 38
  to 42 of 50 on tuning, each count inside the other's interval. It is the 7 incidents read one
  by one below, not a measured improvement. The time element moves far outside them (8 to 29,
  6 to 35): that is what the estimate was built for.
- **The target is every incident with the right component and reason, on time.** End to end on
  tuning, `rules-v3` is 8 short of it on component and reason and 19 short on all three.

**What changed, per incident** (scratch `rules-v3/changes.py`; times in UTC). No incident gets
worse on component, reason or comp+reason, at either k, at either stage, on either role.

- End to end, better on comp+reason, 3 of 43 on train and 4 of 50 on tuning. These are the 7
  incidents lost to the position of the windows (above), all recovered:
  - 3 latencies read as packet loss: Tomcat03 03-06 06:46 (train), Tomcat01 03-09 03:20 and
    03-10 08:42 (tuning). The judged window now ends 5 minutes after an onset near t0,
    before the 58 to 84 slow calls of the recovery become known (about 5 minutes after t0,
    above).
  - 3 OOMs of Tomcat02 read as high memory: 03-06 19:59 (train), 03-09 08:23 and 03-10 09:51
    (tuning). Their onsets are at most 2 minutes after t0, so at most one minute of the GC
    log burst (from about t0 + 1 min) falls in the reference instead of 2 or 3. The GC family
    is abnormal again, and the memory rise names an OOM.
  - 1 packet loss read as latency: MG02 03-06 16:32 (train). The slow calls of t0's minute are
    back in the window, enough for the spread.
- Time, better end to end on 22 of 43 train and 30 of 50 tuning incidents; worse on 1 at each
  role: IG02 disk space 03-06 07:19 (train) and apache02 disk I/O 03-10 07:43 (tuning), both
  detected at t0. The onset is 120 s before t0: IG02's disk space rise has its latest low
  point 3 minutes before t0, and apache02's first-component run starts 2 minutes before it.
- At the supplied stage, worse on time only: 1 of 43 on train (IG02, above) and 3 of 50 on
  tuning. These are apache02 disk I/O 03-10 07:43 (120 s early), Tomcat04 memory 03-09 15:53
  (180 s early) and Tomcat04 CPU 03-09 01:57 (180 s early; its first component is IG02, wrong
  under `rules-v2` too, whose run starts 3 minutes before t0). All three loses 1 on train (at
  top-1 and top-3), and 2 at top-1 and 3 at top-3 on tuning. The onset moves off t0 on 2 of 43
  train triggers (60 and 120 s) and 5 of 50 tuning ones (60, 60, 120, 180, 180 s), always
  earlier.
- The third candidate changes on 18 train incidents end to end. The second component is ranked
  again on the windows of the onset. No incident gains or loses an element through it.

**The remaining misses** (rule 13), end to end, `rules-v3`, component and reason together at
top-1:

- train, 4 of 43. Not detected: Mysql02 memory 03-03 18:45, Tomcat03 disk I/O 03-04 11:49.
  Wrong reason: MG01 OOM 03-04 14:00 named high JVM CPU load, and apache02 packet loss 03-06
  10:52 named latency.
- tuning, 8 of 50. Not detected: apache02 packet loss 03-09 00:13 and 03-12 15:33, IG02 packet
  loss 03-09 01:18, Mysql01 memory 03-12 02:12. Wrong reason, packet loss named latency:
  apache01 03-09 12:25, apache02 03-10 07:02 and 03-12 08:26, MG02 03-12 06:03 (tight slow calls,
  q90 / q10 1.13).

What they share: 8 of the 12 are packet losses, 7 of them on components without inbound
spans (the Apaches, an IG), where neither the slow calls nor the Apache errors give a reading
on these days. The rest are MySQL memory (2, undetected), a disk I/O on Tomcat03 (undetected)
and an OOM named high JVM CPU load. The 6 undetected are the detector's misses. The 6 wrong
reasons are wrong at the supplied stage too, under both versions. The estimate added no miss
on component and reason, and removed the 7 that the position of the windows made.

The time misses of detected incidents with the right component and reason: 11 of 39 on train
and 11 of 42 on tuning. On tuning:

- 6 disk I/O incidents, the onset 120 to 240 s after t0; on 4 of them the onset is the
  detection time itself.
- 3 CPU incidents, the onset 120 to 180 s after t0: the first of the 3 held readings comes
  that late.
- 2 early: Tomcat04 memory (180 s) and apache02 disk I/O (120 s).

On train: 3 memory incidents (120 to 360 s late), 3 CPU (120 s), 2 disk I/O on Tomcat01 (120 s,
at the detection time), Tomcat02's OOM (120 s), Tomcat02's latency of 03-04 11:22 (300 s,
detected 8 minutes after t0), and IG02's disk space (120 s early). The estimate places the
onset where the rule's own evidence starts. Where a series moves for minutes before it holds
beyond its level, that is after t0. Where a rise is measured from a low point before t0, it is
before t0.

### The eval days, scored once on 2026-12-22

`rules-v3` and the constant explainer on the three eval days (2021-03-23, 03-24, 03-25; 43
incidents), at both stages, wait 300 s, on the owner's grant (`.claude/decisions/evaluation.md`,
2026-12-22). Nothing of the explainer was designed on these days, and nothing is changed from
them. The detector had been scored on them three times before, so the end-to-end number is clean
for the explainer and less so for the platform. The runs were logged from committed code
(`8ca6e47`, whose pipeline code is that of `2714f12`). Counts with their 95% bootstrap interval
resampled by incident, first candidate / top 3.

| stage | explainer | component | reason | time | all three | comp+reason | run |
|---|---|---|---|---|---|---|---|
| end to end | constant | 5 [0.02, 0.21] / 5 | 8 [0.07, 0.30] / 8 | 4 [0.02, 0.19] / 4 | 0 / 0 | 1 [0.00, 0.07] / 1 | `ca68aa04e560423aae6bb2692a89ef7e` |
| end to end | rules-v3 | 37 [0.74, 0.95] / 38 | 35 [0.70, 0.93] / 38 | 34 [0.67, 0.91] / 34 | 30 [0.56, 0.84] / 34 | 34 [0.67, 0.91] / 38 | `b6496b150c5147498b317acb51e3cfe8` |
| t0 supplied | constant | 5 [0.02, 0.21] / 5 | 10 [0.12, 0.37] / 10 | given | 1 [0.00, 0.07] / 1 | 1 [0.00, 0.07] / 1 | `4959d9af8dae49a8944ce9f1dc2f49ca` |
| t0 supplied | rules-v3 | 40 [0.84, 1.00] / 42 | 36 [0.72, 0.95] / 42 | 43 / 43 | 35 [0.70, 0.93] / 40 | 35 [0.70, 0.93] / 40 | `52d7acafad9f4216bf53ebf515ed9829` |

The detections of `rule-levels-v4` on these days: 38 of 43 found, all 38 on their own component;
18 false positives (0.305 per hour of normal period), 6 duplicates, 7 excluded; NAB score 67.36
[55.97, 76.41]; delay median 180 s, p90 258 s.

**Beside the other days** (component and reason, first candidate, end to end): train 39 of 43
(in-sample), tuning 42 of 50 (chosen), eval 34 of 43. Over the detected incidents only: 39 of 41,
42 of 46, 34 of 38. The intervals overlap, so no drop is shown; what is lower on the eval days is
mostly the detector's share (5 of 43 missed).

**The misses end to end** (times in UTC):

- 5 not detected: MG01 packet loss 03-22 22:42, Tomcat03 CPU 03-23 10:43, MG02 disk I/O 03-24
  04:36, Mysql02 CPU 03-25 07:42, IG02 latency 03-25 10:13. With the trigger supplied at t0 only
  Mysql02 is right.
- 3 packet losses read as latency, the right reason second: Tomcat04 03-23 06:24 and 13:07,
  apache01 03-25 12:50. MG01 03-22 22:42 is a fourth at the supplied stage. Tomcat04 and MG01 have
  inbound calls, so the split of `rules-v2` also fails where it can apply, not only on the Apaches.
- 1 wrong component: MG01 disk I/O 03-22 17:01, Tomcat04 ranked first with the same reason, at
  both stages; MG01 is third.

**The time**: right on 34 of the 38 detected incidents, never early. The 4 others are late: 3 CPU
incidents by 120 s, one disk I/O by 180 s, the pattern of the tuning days. With the trigger at t0
the estimate moved no onset.

**What these days do not say**: they hold no incident of an OOM or of high JVM CPU load, so those
reasons are not tested here. The number to beat is far below: the constant has component and
reason right on 1 of 43.

## The LLM explainer `llm-v1`: the method

Built on 2026-12-22 (`.claude/decisions/architecture.md`, "The LLM explainer is one call over
evidence that code selects"; the model and its settings: `.claude/decisions/llm-policy.md`, same
date). This section says what it does; its first result, on the train days, is at its end. The
runs made while building it, on a few train triggers, checked that the chain works and are not a
measure. The runs of that morning (MLflow `dd3818b1`, `fa00ce8c`, `39835fa1`, `7f6148bf`) also predate the
corrections of an independent review, to the minutes of the evidence, the text of the prompt and
the setting of the reasoning: no result is read against them. No score chose a correction, so the
name stays `llm-v1`; from here on the hashes of the texts and the version of the evidence are
logged with every run.

**One call per trigger.** Code selects the evidence (`explainer.evidence`), the model reads it
once and gives three ranked candidates under a schema (`explainer.llm_prompt`,
`explainer.llm_answer`). It is scored by the two commands above, on the same triggers, waits,
guards and metrics as the rules explainer.

**What the model reads**, from the telemetry the rules explainer reads, nothing after the read
limit:

- each family of each component with its p against the quiet periods of the train days
  (`explainer.calibration`), and its excess over them;
- the most unusual series, minute by minute from 15 minutes before the trigger to the read
  limit, with the unit where it is known and the usual range (5th to 95th percentile of the
  hour before). A series is ranked against the controls of its family: there are none per
  series;
- the slowed inbound calls of each callee, per minute: how many, the spread of their gaps, and
  the minutes without any call;
- the log templates whose rate changed, digits and ids masked.

A series counted from the logs or the traces has one point per minute of the clock, known at its
end. It is written in the minute it covers, so that one event stands in the same minute in every
section. A section that leaves series or templates out says how many.

Every line has an id that the answer cites. Minutes are relative to the trigger: a prompt with a
date, a time of day or an epoch is refused, and so is a pack over its number of lines or a prompt
over the model's context. Nothing is cut in silence.

**Two modes.** `alone`: the evidence only; no rule of the detector is computed. `reviewer`: the
evidence, then the detector's rules that decided and the three candidates of `rules-v3`. The
reviewer inherits the caveats of `rules-v3`: its number on the tuning days is a chosen one. The
prompt itself is chosen on train days (tag `prompt_chosen_on`). It is not free of the tuning days
all the same: its general hints (a latency against a packet loss, the two JVM faults) are textbook
knowledge, written with the tuning misses behind `rules-v2` in view. Both modes say so in their
own line and tag (`prompt_hints_tuning_misses_in_view`): a number on the tuning days is not a
clean measure of either.

**An unusable answer is not a dismissal.** An answer that is cut, unparsable, off the schema or
that repeats a pair is never repaired. It is asked again once with another seed; after a second
one the trigger has no candidate and counts as wrong. End to end its detection stays, where an
explainer that answers "no candidate" dismisses it. The result gives the count. The model can
also doubt the alert: this is logged and dismisses nothing.

**Repeats.** The model samples, so a result is several repeats (3 by default), each scored on its
own: the range of each metric and the number of triggers with the same first candidate in every
repeat, never a vote. The repeats measure the sampling only. The interval over the incidents
is each repeat's own, and is the wider uncertainty with this few incidents. A seed does not
reproduce an answer: the server batches the requests that overlap. The logged exchanges are the
record. The server is checked again before each repeat, and a change refuses the result.

**The reasoning and its cap.** The reasoning is counted apart from the answer, by the server's
tokenizer: at the cap, the server closed it and the answer comes from an unfinished reasoning
(`llm.reasonings_cut`).
How often it happens was measured on 2026-12-22 on 10 train triggers, mode alone, one repeat,
without scoring an answer (scratch `llm-v1/finish_rate.py`):

| effort | cap | ended by itself | reasoning tokens, median | seconds, median / max | wall time, 8 at once |
|---|---|---|---|---|---|
| medium | 3,000 | 0 of 10 | 2,999 | 76 / 77 | 135 s |
| low | 3,000 | 0 of 10 | 2,999 | 74 / 76 | 133 s |
| medium | 6,000 | 6 of 10 | 4,760 | 108 / 130 | 160 s |
| **low** | **6,000** | **8 of 10** | 4,530 | 101 / 133 | 158 s |
| medium | 12,000 | 9 of 10 | 5,918 | 120 / 229 | 229 s |

The setting to take, fixed before the last two rows were measured, was the cheapest with 8 of
10: `llm-v1` runs at low and 6,000. Ten triggers do not separate 6 of 10 from 8 of 10; what they
do show is that 3,000 is too short. Some reasonings are still cut, and each result says how
many. The effort is a sentence that the model's chat
template adds before the instructions (`xhigh`, its default, and `low`; `medium` adds none).

**The contamination check** (`--swap-components`, train days only). The dataset is public, so the
model may have seen its incidents. The component numbers are exchanged within each type in what
the model reads, and its answer is mapped back. A score that falls would mean the answers lean on
the names. It does not test a memory of the values themselves.

**What it assumes, and when it fails.** It assumes that the cause shows in the selected lines
within the wait, and that general engineering knowledge is enough to tell a cause from its
effects. It fails when the selection leaves the deciding series out, when two faults leave the
same trace (a delay and a loss on a component without inbound spans), and when the reasoning
reaches its cap before it concludes (`llm.reasonings_cut`).

### `llm-v1` on the train days: IN-SAMPLE

43 incidents, trigger supplied at t0, wait 300 s, 2026-12-22. The calibration is fitted on these
days, for the reference too: the table compares the two, it does not say what either does on
other days. Counts of incidents, first candidate / among the three:

| explainer | MLflow run | component and reason | component | reason |
|---|---|---|---|---|
| `rules-v3 --source families`, the reference | `eee3e039` | 28 / 34 | 36 / 39 | 32 / 38 |
| `llm-v1` alone, repeat 1 | `7811d5f7` | 23 / 35 | 38 / 40 | 23 / 36 |
| `llm-v1` alone, repeat 2 | `7fd8a8f0` | 25 / 30 | 36 / 40 | 26 / 33 |
| `llm-v1` alone, repeat 3 | `9afa4590` | 26 / 35 | 37 / 40 | 27 / 35 |
| `llm-v1` alone, numbers exchanged | `a752eadd` | 26 / 33 | 38 / 41 | 26 / 36 |

The three repeats are inside the run `3598aa43`.

- **Alone, `llm-v1` does not beat the reference on train**: each repeat is 2 to 5 incidents under
  it at the first candidate. With 43 incidents that is not proof that it is worse either.
- **The loss is in the reason, not in the component**: it names the right component as often as
  the reference does, and the right reason 5 to 9 times less.
- A reasoning cut at its cap was right on 16 of 52, one that ended by itself on 58 of 77 (the
  three repeats together). The hard cases are also the long ones: this does not say that a
  higher cap would mend them.
- With the numbers exchanged the counts are those of the repeats: no sign that the model
  remembers the incidents.

### `llm-v2`: what changes

The second of the three prompt versions, written on 2026-12-22 from the TRAIN misses of `llm-v1`;
the first stays runnable, its requests unchanged. **On the train days `llm-v2` is in-sample twice,
by its calibration and by its text.** It keeps the caveat of `llm-v1` on the tuning days.

- **The kinds of fault** say what separates the ones that were confused: the two JVM faults, a
  latency and a loss (the fastest of the slowed calls), a component cut off by its network and a
  dead process, a memory fault and a small move of the free memory.
- **How to weigh**: a large x is a surprise, not a cause; the direction and the level count; only
  the IG and MG components measure the CPU of their Java process.
- **How to work**: four steps, at most three hypotheses, no step reopened. The cap of the
  reasoning is 10,000 tokens.
- **The evidence** (`evidence-v2`): the families with a p over 0.10, nine in ten of those written,
  are named without their p. `llm-v1` read a p of 1 as its opposite on several incidents ("the
  OOM log is maximally unusual"). The 0.10 is a convention, not fitted.

### `llm-v2` on the train days: IN-SAMPLE

Same 43 incidents, stage and wait as `llm-v1`. Counts, first candidate / among the three:

| explainer | MLflow run | component and reason | component | reason |
|---|---|---|---|---|
| `rules-v3 --source families` | `eee3e039` | 28 / 34 | 36 / 39 | 32 / 38 |
| `rules-v3` | `b3c2498d` | 37 / 39 | | |
| `llm-v2` alone, 3 repeats | `a52eed1c` | 33, 35, 35 / 38, 38, 38 | 38, 40, 38 / 41, 41, 41 | 33, 35, 36 / 39, 38, 39 |
| `llm-v2` reviewer, 3 repeats | `bc8fe8b1` | 35, 37, 35 / 39, 39, 39 | 40, 40, 39 / 41, 41, 40 | 35, 37, 35 / 39, 40, 39 |

- **Alone** is above its reference and above `llm-v1`, on the incidents its text was written
  from: only the tuning days can say what of it is real.
- **The reviewer gains nothing**: against `rules-v3`, incident by incident, it gains 0, 0 and 0
  and loses 2, 0 and 2. It mostly repeats the answer it is given.
- Five incidents are missed by `rules-v3` and by `llm-v2` alone in all three repeats (03-04/03,
  /08, /10, /12, /15).

### `llm-v2` alone on the tuning days, measured once on 2026-12-22

The prompt was frozen before any tuning number of an LLM explainer existed (`9fdcd18`). 50
incidents, wait 300 s, three repeats, each scored on its own. **Not a clean measure for
anyone**: `rules-v3` and its `families` source were chosen with these days in view, and the
general hints of `llm-v2` (latency against packet loss, the two JVM faults) were written
knowing what `rules-v3` misses on them. Counts of 50, first candidate / among the three:

| stage | explainer | MLflow run | component and reason | component | reason |
|---|---|---|---|---|---|
| trigger supplied | `rules-v3 --source families` | `1199466a` | 27 / 37 | 37 / 45 | 28 / 41 |
| trigger supplied | `llm-v2` alone | `1791bee7` | 39, 37, 41 / 48, 48, 48 | 46, 47, 46 / 49, 49, 48 | 39, 37, 41 / 48, 49, 48 |
| trigger supplied | `rules-v3` | `232860c8` | 43 / 48 | | |
| end to end | `rules-v3 --source families` | `41447154` | 18 / 26 | 27 / 35 | 19 / 33 |
| end to end | `llm-v2` alone | `2447754d` | 40, 38, 39 / 46, 46, 46 | 43, 43, 44 / 46, 46, 46 | 40, 38, 39 / 46, 46, 46 |
| end to end | `rules-v3` | `8972f8b2` | 42 / 46 | | |

End to end, 4 of the 50 incidents are not detected and count as wrong. Component, reason and
time all right, end to end, first candidate: `llm-v2` 35, 33, 33; `rules-v3` 31; families 4.

Incident by incident, component and reason, first candidate, per repeat:

| stage | against | gained | lost |
|---|---|---|---|
| trigger supplied | families | 16, 15, 17 | 4, 5, 3 |
| trigger supplied | `rules-v3` | 3, 3, 4 | 7, 9, 6 |
| end to end | families | 25, 24, 23 | 3, 4, 2 |
| end to end | `rules-v3` | 2, 2, 2 | 4, 6, 5 |

- **Above its reference at both stages**, and it does not fall on late triggers where
  families does.
- **Not above `rules-v3`**: it loses more incidents than it gains in every repeat. The
  differences are a few incidents, inside the intervals.
- **The right pair is among the three candidates for all 46 detected incidents**, in every
  repeat: what is left is the ranking. End to end the wrong first candidates, over the three
  repeats, are 8 wrong components, 11 confusions of latency and packet loss, 2 of disk I/O and
  disk space.
- **The component alone is not a gain of the platform**: the prompt does not say which component
  the detector alerted on, and that component is the right one for 45 of the 46 detected
  incidents, more than the 43 or 44 of the LLM.
- Every answer was valid (150 and 240). Reasonings cut at 10,000 tokens: 4, 2, 0 of 50 supplied;
  15, 16, 15 of 80 end to end. Same first component and reason in the three repeats: 40 of 50
  and 54 of 80 triggers. About 110 s per trigger with several requests at once.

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
