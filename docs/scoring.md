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
element alone and all three on one candidate, at top-1 and top-3, as counts out of the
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
