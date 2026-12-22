# Evaluation

## 2026-11-25: The platform is judged on three detection metrics, on replayed incident days

**Problem**: the project needs a measure fixed before any method is built, or each method
ends up with the metric that flatters it.
**Decided**: a backtest replays each incident day on its timeline and reports, against
`record.csv`: (1) how many incidents are detected inside `[t0 - 1 min, t0 + 15 min]`,
(2) the detection delay, (3) the false positives on normal periods. The precise
definitions (episodes, matching, how root causes are scored) are in the `rca-evaluation`
skill, then in the scoring module. Decided by the owner; the root-cause scoring by
component, reason and time follows OpenRCA and was added by Claude, to be confirmed.
**Rejected**:
- The OpenRCA protocol as the main measure (an agent is handed a half-hour window that is
  known to contain a failure): it skips detection and gives the window away. It can still
  be run, reported under its own name.
- Point-wise precision and recall on timestamps, with or without point adjustment: they
  reward long alarms and can rank a random scorer first.
**Open**: the assignment of the ten days to train, tuning and eval (the owner's call,
before the first tuned threshold); the gap that separates two detection episodes; how
false positives are reported given that the labels are a subset of the real failures and
that the only day without incident (2021-03-05) is a half-idle day (both found on
2026-11-25, see `docs/bank-dataset.md`).

## 2026-11-25: A knowledge base of past incidents is optional and comes after the backtest

**Problem**: explaining an incident from the X previous ones is a goal, but it changes what
"the past" means in a replay.
**Decided**: not built first. When it is, an incident enters the knowledge base only once
the replay clock has passed it, with the delay a real postmortem would have.
**Open**: everything else about it.

## 2026-11-30: The detector groups its detections; the scorer merges nothing

*Closes "the gap that separates two detection episodes", left open on 2026-11-25, and
replaces the merge gap named among the scoring parameters in
`.claude/decisions/architecture.md` (2026-11-26).*

**Problem**: a detector that stays raised for ten minutes must not count as ten
detections. Claude proposed a fixed quiet gap in the scoring module (5 minutes) that
merges successive detections into one episode. The owner asked why the platform should not
keep detecting and decide itself whether two close anomalies are the same incident.
`record.csv`, read on 2026-11-30: of the 7 pairs of consecutive incidents less than 16
minutes apart, none shares a component; of the 28 pairs under 30 minutes, 5 share a
component and none shares component and reason. So close incidents are always distinct
failures, and time alone cannot separate what the component separates.
**Decided** (by the owner, on Claude's proposal after the owner's question):
- **Grouping is the detector's job.** It writes a `detection` row only when it decides a
  new incident starts. Its grouping rule (per component, the quiet period before a new
  row) is part of the experiment and is tuned on tuning days like any parameter.
- **The scorer has no merge gap**: every `detection` row is one detection, as an on-call
  person would receive it.
- **Matching**: detections are taken in order of `detected_at`, then `sequence`. Each goes
  to the earliest incident not yet matched whose detection window contains it: a
  **match**. If every incident whose window contains it is already matched, it is a
  **duplicate**, reported as its own count. Outside every window it is a **false
  positive**.
- The detection metric does not look at the component of a detection: whether the
  component is right is the root-cause score.
**Rejected**:
- A fixed merge gap in the scorer: a detector raised across two close incidents on
  different components is merged into one episode and the second incident is counted as
  missed whatever the detector knew; and the gap is one more parameter in the metric.
- Matching a detection to "the earliest incident whose window contains it" (the previous
  rule 8 of `rca-evaluation`): inside the overlap of two windows the second incident could
  never be matched.
- Counting a duplicate as a false positive: the labels do explain it; it measures bad
  grouping, not a detection the labels cannot explain.
**Open**: a repeated detection about the first incident that falls inside the overlap of
two windows is credited to the second incident, since the component is not read. Known and
accepted; the audit artifact (the matching per detection) shows such cases.

## 2026-11-30: A replay is run on a scenario, a window cut in a quiet place

**Problem**: a replay window can be cut anywhere, and the score then depends on the cut.
An incident whose t0 is just before the window still has its detection window inside it:
with the matching of the previous entry it takes, as the earliest unmatched incident, a
detection that belongs to an incident inside the window, which is then counted as missed
(found by the reviewer of the scoring module, confirmed by a script). Claude proposed to
give incidents inside the window the first pick. The owner replaced the question: only
replay windows that are valid by construction, and keep close incidents together in one
window. `record.csv`, read on 2026-11-30: no day has a single incident (10 to 21 on the
nine incident days), and a day is not a clean window either (2021-03-09 has an incident at
23:53, whose detection window crosses midnight into 03-10, also a dataset day; 03-23 and
03-25 have one at 00:03 and 00:07).
**Decided** (the idea is the owner's; the parameters and the day scenarios were proposed by
Claude and accepted by the owner):
- A **scenario** is a named replay window `[start, end)` with the number of incidents it
  is expected to hold. No incident's detection window is cut by a bound of a scenario.
- **Incident scenarios**: consecutive incidents are in the same scenario when their t0 are
  at most 60 minutes apart. The window is `[first t0 - 30 min, last t0 + 20 min)`: the lead
  is the detector's warm-up, the tail covers the last detection window. At these values:
  69 scenarios, 39 with one incident, the largest with 8. A scenario may cross midnight.
- **Day scenarios**, for the numbers that need long normal periods (the false-positive
  rate): the timeline of the dataset days cut at each midnight (UTC+8), a cut being pushed
  later to the end of an incident scenario that straddles it. They cover every instant
  once; the day without incident is a scenario expecting no incident.
- The catalogue of scenarios is derived from the labels by code on the scoring side and
  lives in git; a test holds that it equals what the labels give. The replayer receives a
  scenario's window and nothing else: the publishing code still reads no label.
- **The scorer refuses a window that cuts an incident's detection window**, before
  anything is replayed. The handling of incidents outside the window is removed.
- A scenario has the role (train, tuning, eval) of its day. The reported numbers come from
  the day scenarios; incident scenarios are for developing and for reading misses.
- **A detection is never emitted on the end-of-replay marker** (service contract, `replay`
  skill): the marker carries no telemetry, and the scorer keeps refusing a detection
  stamped outside `[start, end)`.
**Rejected**:
- Inside incidents first, outside incidents absorbing the rest (Claude's proposal): it
  keeps arbitrary windows and adds a rule and a verdict to the metric to cope with them.
- Cutting at gaps over 30 minutes (107 scenarios, 85 single): the lead cannot reach into
  the previous incident's detection window, so it would be 14 minutes at most.
- Cutting at gaps over 120 minutes (33 scenarios, up to 20 incidents and 16 hours): close
  to replaying days, without the short scenarios that make a miss readable.
- Allowing a detection stamped at the window's end: it would score a detection that exists
  only because the replay stopped.
**Open**:
- The lead is also the longest warm-up a detector gets. If a method needs more, a scenario
  gains a "scored from" instant, with a warm-up before it replayed and not scored. Not
  built.
- A scenario that crosses midnight between two dataset days belongs to the earlier day;
  whether those two days must share a role is settled with the assignment of the days (the
  owner's call).
- Added on 2026-12-01: the integration tests of the replayer score scenarios of 2021-03-04
  on every run, so that day has been scored many times. It can be a train day and cannot
  be an eval day; to be settled with the assignment of the days.
- A scenario whose lead would start before the dataset's first telemetry (the incident of
  2021-03-23 at 00:03) has a shorter lead; the catalogue marks it.

## 2026-11-30: The start-of-replay message no longer carries the window's end; a scored run names a scenario

**Problem**: the start-of-replay message gave the detector `window_end` before any
telemetry. Since a scenario's bounds are derived from the labels (previous entry), the end
says when the last incident is: `window_end - 20 min` in an incident scenario, and in the
three day scenarios whose end was pushed past a straddling scenario. A detector could fire
there and get a match for free. Found by the reviewer of the scenarios delivery; nothing
used the field yet (the skeleton logged it).
**Decided** (by the owner, on Claude's recommendation):
- `window_end` is removed from `ReplayStart` (the Avro schema of the replay topic, the
  replayer, the detector). A service learns the end of a replay from the end-of-replay
  marker only. `window_start` stays: it is the time of the first message anyway.
- A scored run (an experiment with a service under test) requires `--scenario`.
  `--start/--end` remain for publish-only runs. Every scored number in MLflow then names
  the scenario it was measured on.
**Rejected**:
- Keeping the field and forbidding detection logic to read it: discipline, not
  construction.
- Scored runs on a hand-given window that happens to cut no detection window: valid, but
  with no expected incident count and no name to compare runs by.
**Open**: the start of an incident scenario cannot be hidden (the first incident comes one
lead after the first message). Accepted: incident scenarios are for developing, the
reported numbers come from the day scenarios, and the fixed-rate baseline shows what
firing on a schedule is worth.

## 2026-12-01: An experiment's result pools the incidents of its runs; it is never an average of runs

**Problem**: a replay run scores one scenario. An experiment's result covers many scenarios,
and scenarios hold from 0 to 21 incidents: the mean of the per-run rates weighs an incident
of a quiet scenario more than one of a busy day. Proposed by Claude, accepted by the owner.
**Decided**:
- The aggregation takes one experiment and a list of scenarios, and pools: the incidents of
  every run, their outcomes, the detections and the normal period. Each metric is then
  computed once on the pool by the scoring module (`pipelines/src/scoring/`), with the same
  definitions as a run's score: rate with its two counts, the bootstrap interval over the
  pooled incidents, the median and 90th percentile of the delay over the detected incidents,
  the duplicates, false positives over the pooled hours of normal period, and the detected
  and missed counts per reason and per component.
- The run that counts for a scenario is the latest `done` run of that experiment on that
  scenario. A scenario of the list without one makes the aggregation refuse: a result over
  part of the list is never printed as the result.
- An experiment can be marked as kept out of report tables (one that exploits a known leak
  on purpose, like the fixed rate anchored on the start of the replay); the aggregation
  refuses it unless asked explicitly, and then says so in its output.
- The result is one MLflow run per aggregation, naming the experiment, the scenarios and the
  replay runs it pooled, and the same table printed.
**Rejected**:
- The mean of the per-run metrics: wrong weights, and a percentile of percentiles is not a
  percentile.
- Aggregating whatever runs exist: a missing day would silently raise or lower the rate.
- Picking the best run per scenario: it selects on the score.
- The experiments kept out of report tables are a list next to the aggregation
  (`EXCLUDED_EXPERIMENTS`, `pipelines/src/scoring/experiment_result.py`), not a key of the
  experiment file: a key would change the experiment id, would reach the detector in the
  start message, and could never mark an experiment that already has runs.
- **The fixed-rate baselines are run on the ten day scenarios before the days have a role**
  (granted by the owner on 2026-12-01). The baseline reads no telemetry and its periods are
  fixed in committed experiment files, so nothing can be tuned on what it scores; such a run
  is not the one scoring of a future eval day. The grant covers the fixed-rate experiments
  only: a method with a fitted or chosen parameter waits for the assignment of the days.

## 2026-12-02: One score per experiment, NAB's formula, the false positive weight calibrated on the dataset

**Problem**: three metrics (detection rate, delay, false positives per hour) do not rank two
experiments, and reading them needed a baseline row beside every result. The owner asked for
one normalised score: points for a detection, more when it is early, points lost for a
false positive, 100 for every incident detected at once with no false positive. Proposed by
the owner on 2026-12-01; the formula and its sources are in `docs/scoring.md`.
**Decided**:
- The score is the one of the Numenta Anomaly Benchmark (Lavin and Ahmad, 2015), as its
  reference code computes it, on Shelkyr's detection windows and matching rule
  (`pipelines/src/scoring/`): a matched detection earns a credit that falls along NAB's
  scaled sigmoid from the window's start to zero at its end; a duplicate earns and costs
  nothing; a false positive costs the weight `w`, less just after a window, as in NAB; a
  missed incident costs NAB's standard weight. The score is normalised between a detector
  that never fires (0) and one that fires at the start of every window (100); it can be
  negative.
- `w` is calibrated as NAB's standard profile is: the value at which a detector firing at
  random 10% of the time scores zero on average, here one draw per minute over the ten day
  scenarios. The calibration is a command of the scoring module; the value is a constant of
  that module, and a check fails when the two disagree.
- The score is logged with a run's metrics and with an experiment's result, beside the three
  metrics, which stay: the score does not say which of them moved.
- `w` is fixed before any method that reads telemetry is scored, and is not changed after.
**Rejected**:
- A fixed-rate baseline as the reference to read results against (the owner, 2026-12-01):
  it stays as a check of the scoring path, not as the measure.
- `w` of 2 or more, so that a false alert outweighs a perfect detection (the owner's first
  position, for the trust of on-call engineers): left for the calibrated value, which has a
  rule behind it. The same concern is why the stricter profile of NAB exists; a second
  profile can be added without changing this one.
- A straight line from 1 at t0 to 0 at the window's end (Claude's first proposal): no
  reason to differ from the published curve.
- Penalising a duplicate like a false positive (Claude's proposal): NAB ignores a second
  detection in a window, and the duplicates stay counted in the table.
**Accepted by the owner on 2026-12-02**: a duplicate costs nothing, and a false positive just
after a window costs less than a full one, both as NAB's code does.
**Open**:
- A clock does not score zero: the calibration sets the *random* detector to zero, and a
  fixed rate whose period fits inside the window finds every incident with fewer
  detections. `docs/scoring.md` gives the scores of the fixed-rate experiments: a method is
  read against those, not against zero.
- The step of the random detector (one minute) sets `w`: a finer step makes more false
  positives for the same windows found and so a smaller `w`. NAB's step is one data point.
  One minute is the grain of the labels and of the business KPIs. The owner's call if
  another is wanted.
- The telemetry holds failures the labels do not list (`docs/bank-dataset.md`): a detection
  of one of them costs `w`. The score understates a good detector by an amount nobody knows.

## 2026-12-02: The false positive weight of the score is 1, not the calibrated value

**Problem**: the entry above calibrated `w` as NAB's standard profile does (a random
detector scores zero) and got 0.18. Measured the same day, the fixed-rate experiment that
fires every 15 minutes then scored 40 on the ten day scenarios: it finds every incident with
fewer detections than the random detector. Zero did not mean "knows nothing", and a result
still had to be read against a baseline, which is what the score was meant to end. Supersedes
the calibration rule of the entry above; the formula and its other rules stand.
**Decided** (the owner, 2026-12-02):
- `w` = 1 (`NAB_A_FP`, `pipelines/src/scoring/detection.py`): one false positive cancels
  one incident detected at once. The reason is operational: a platform that pages on-call
  engineers wrongly loses their trust.
- It is the strictest weight NAB's formula allows (the paper bounds it at 1), so the method
  stays the published one.
- `just calibrate-nab` stays as a report of the weight at which a random detector scores
  zero; it no longer checks the constant.
- Every fixed-rate experiment scores far below zero at this weight (`docs/scoring.md`):
  a result above zero is not explained by firing on a schedule.
- The weight is frozen from here: it is not changed once a method that reads telemetry has
  been scored.
**Rejected**:
- 0.18, the calibrated value: a clock scores 40.
- 0.33, the smallest weight at which every fixed-rate experiment scores below zero: it has a
  rule behind it, but a detector with one false positive per hour of normal period would
  still score 75 with every incident found at once, which does not answer the concern.
- 2 or more (the owner's first position): outside the bound of NAB's formula, and each
  failure the labels do not list would cost two perfect detections.
**Open**: the failures the labels do not list now cost a full detection each. If an analysis
of the false positives of a real method shows many of them are such failures, the answer is
to report them apart, not to lower the weight after seeing results.

## 2026-12-02: A detection result is read against zero; no baseline row is built or reported

**Problem**: rule 11 of `rca-evaluation` required two detection baselines (a static threshold
on the business KPIs, a fixed-rate detector) built first and shown in every table, because a
detection rate alone could not be read. The score with a false positive weight of 1 (the
two entries above) makes a detector that fires on a schedule score far below zero, so the
table no longer needs a row to be read against. Decided by the owner on 2026-12-02.
**Decided**:
- The bar for a detection method is a score above zero. Zero is a detector that never
  fires.
- No baseline row in the results tables. One number is kept for scale, in
  `docs/scoring.md`: the score of the clock that fires every 15 minutes over the ten day
  scenarios.
- The fixed-rate algorithm and its experiments stay: they check the path from the broker to
  the score, and their runs are the measurements behind that number.
- The static threshold on the business KPIs is no longer a baseline: it is the first method
  that reads telemetry, judged like any other.
- Rule 11 keeps its number and is rewritten; `docs/anomaly-detector.md` follows.
- Earlier entries that speak of baselines are left as written: they are the record.
**Rejected**: keeping the baseline rows beside the score (Claude's position on 2026-12-01):
two references for one judgement, and the owner does not read a result that way.
**Open**:
- The explainer has no score yet. Its number to beat stays the most frequent component and
  reason of the train days, until a score is defined for it (the owner's call then).
- The comments of `experiments/fixed-rate-15min.toml` and `fixed-rate-60min.toml` still say
  "baseline of rule 11": a file that has replay runs is not edited.

## 2026-12-02: The ten days are split in time: four train, three tuning, three eval

**Problem**: the first method with a parameter chosen on data needs days whose score it may
look at and days it may not. Open since 2026-11-25. Proposed by Claude, decided by the owner
on 2026-12-02.
**Decided**:
- train: 2021-03-04, 03-05, 03-06, 03-07. tuning: 03-09, 03-10, 03-12. eval: 03-23, 03-24,
  03-25. Counted on `record.csv` that day: 43, 50 and 43 incidents.
- The order is the order of time: nothing is learned from days after the ones a method is
  judged on.
- Each pair of days joined by a scenario that crosses midnight (03-06/07, 03-09/10,
  03-24/25) is in one role, and 03-04, which the integration tests score on every run, is
  train. 03-05, the day without incident, is train: a quiet day to learn normal from.
- The roles get one definition in the code, beside the scenario catalogue, and the
  aggregation refuses an eval day unless asked explicitly: every scoring of the eval days
  is the owner's call. Until that exists, nobody scores a method that reads telemetry on
  03-23, 03-24 or 03-25.
- The fixed-rate runs of 2026-12-01 on the eval days stand (granted that day): they read no
  telemetry.
- As built (`pipelines/src/scoring/day_roles.py`): a replay of a scenario of an eval day is
  refused too, publish-only included, since one rule is simpler than two; the flag that
  lifts the refusal is the same for a replay and an aggregation; every result table states
  on its first line the role or roles it pools. No exemption for an experiment that reads
  no telemetry: aggregating the fixed-rate runs on eval days again needs the flag.
**Rejected**: eval on 03-09, 03-10 and 03-12 with tuning on 03-23 to 03-25. It would put
incidents of every reason in eval, but the tuning would use days that come after the eval
days.
**Open** (costs accepted with the split):
- No "JVM Out of Memory (OOM) Heap" and no "high JVM CPU load" incident falls on an eval
  day (7 and 3 incidents, all between 03-04 and 03-10): the eval score says nothing of
  them, the tuning days do.
- The eval days are instrumented differently (traces in seconds, container metrics of
  several docker hosts missing, `docs/bank-dataset.md`): a method leaning on those signals
  is tested harder there than on the tuning days.
- `IG01`, `Mysql01` and `Redis01` have no incident on an eval day.

## 2026-12-02: A detection during an unlabelled user-facing failure is left out of the score

**Problem**: the telemetry holds failures seen by every user that `record.csv` does not
list (`docs/train-days-profile.md`: four on the train days with all 11 services failing,
none labelled). A detector that fires on one, as it should, was scored a false positive,
which at a weight of 1 cancels a perfect detection. The owner keeps the Bank dataset
(2026-12-02) and asked for the score to be corrected.
**Decided** (by the owner on 2026-12-02):
- Each unlabelled user-facing episode gets an exclusion window. A detection inside one is
  neither a match nor a false positive: it earns nothing, costs nothing, and takes no part
  in the score's formula. The excluded time leaves the normal period.
- Two categories, by the two rules of `pipelines/src/scoring/user_episodes.py`: strict and
  loose. Both are excluded. A result table says, per category, how many episodes the
  experiment detected, out of how many.
- The window of each episode is set by examining that episode by hand (its first and last
  failing minute, what precedes and follows it), not by one margin applied to all. A
  labelled incident's detection window wins where the two overlap.
- The episodes are searched on all ten days, the tuning and eval days included, and all of
  them are recorded in one committed file. Reading the business KPIs of the eval days for
  this is granted by the owner; no score is computed from it.
**Rejected**:
- Reporting those detections apart while still counting them as false positives (Claude's
  first proposal): the score would stay wrong.
- The strict rule only (Claude's proposal): the owner wants the loose episodes kept, in
  their own category.
- One window shape for every episode, the detection window's (Claude's proposal): the
  owner wants each episode examined.
**Open**:
- The owner raised deleting the telemetry inside the exclusion windows from a copy of the
  dataset. Claude recommends against; not decided.
- The rules only find a failure visible on the business KPIs: another unlabelled failure
  stays a false positive.
- The list of the eval days' episodes is known before the final evaluation.

## 2026-12-02: The exclusion windows of the unlabelled failures, as approved

**Problem**: the entry above asks for one window per episode, set by hand. The evidence
(`just episode-evidence`) gave 17 episodes on the ten days; five choices were left to the
owner, who approved Claude's recommendation on each on 2026-12-02.
**Decided**:
- The windows are those of `scenarios/bank-exclusions.toml`. A window runs from one minute
  before the first minute visibly wrong to 15 minutes after the first minute back at
  level: the margins of an incident's detection window, so a detector reacting late to a
  recovery is treated as it is after a t0.
- The 03-09 morning (the system degraded from the day's first row to 10:30) is one window,
  less the labelled windows inside it.
- The 03-04 episode starts where the telemetry shows it (the Tomcat threads), before the
  business KPIs move.
- Where an exclusion meets a labelled window the labelled window wins, the outage of 03-24
  14:20 included, which sits between two of them.
- The two episodes on thin night traffic (03-24 02:07, the night of 03-09) are kept.
- The telemetry inside the windows is not deleted from the dataset or from a copy: the
  replayed stream stays whole. A method that learns a normal state from the train days may
  leave those windows out of what it learns from.
**Rejected**:
- Excluding only the fragments of the 03-09 morning that the rules catch: a detection
  between two fragments would pay for the same failure. Removing that morning from the
  tuning scenarios: it changes the catalogue.
- A 5 minute allowance after the recovery.
- Carving the 03-24 14:20 outage out of the two labelled windows around it: it changes what
  an incident's window is for one case.
- Deleting the telemetry inside the windows (raised by the owner): the episodes of the eval
  days must be found all the same, the build-up and the recovery stay at the edges of the
  hole, and every method with a rolling window would have to handle the gap.
**Open**:
- The five incidents inside the 03-09 morning are scored on a system already degraded, and
  the exclusion takes about a fifth of the tuning days' normal period.
- A late reaction to the 03-24 14:20 outage after 14:29 is matched to the `Tomcat02`
  incident of 14:30.
- One reading set every window, from business KPIs and light telemetry.

## 2026-12-15: A detection that names a component is matched first to an incident on that component

**Problem**: the matching of 2026-11-30 reads time only. With a detector that names its
component (`robust_z`, 2026-12-11), the reading of step 2 found a detection on `IG02`, for
`IG02`'s own high CPU incident (2021-03-12 10:24, detected at 10:26), given to an earlier
`Mysql01` incident whose window still held it: `IG02` was counted missed and `Mysql01`
found. And a `Mysql02` incident was matched by a `Tomcat01` detection while `Mysql02`'s
own, later in the window, was scored a duplicate. The platform is meant to help an on-duty
engineer, so which component a detection names matters. Proposed by Claude, approved by
the owner on 2026-12-15 ("a scorer that prefers the incident on the detection's own
component, with found on the right component reported as its own count"); the two-pass
form below is Claude's reading of that approval.
**Decided**:
- The matching runs in two passes over the detections, each in the order of the 2026-11-30
  rule. First, a detection that names a component goes to the earliest incident not yet
  matched ON THAT COMPONENT whose detection window contains it. Then every detection still
  unmatched is treated as before: the earliest incident not yet matched whose window
  contains it, whatever its component; a duplicate when all are matched; excluded; false
  positive.
- A detection without a component (the static threshold, the fixed rate) only takes the
  second pass: the results of every earlier experiment are unchanged.
- A match on another component stays a match: the detector found that something was wrong
  at the right time. Each result also reports "found on its own component": the incidents
  whose matched detection names the incident's component, as a count beside the detection
  rate. The score's formula and weights do not change.
- The robust z results of 2026-12-11 are dated facts of the earlier matching; re-scored,
  they may move by a few matches.
**Rejected**:
- Requiring the component to be right for a match: a detector without a component could
  never match, and the root cause's component is the explainer's metric (`rca-evaluation`,
  rule 9), scored apart.
- One pass with a preference at each detection: an earlier detection on another component
  would still take the incident from its own component's later detection (the `Mysql02`
  case).
- Leaving the matching and reporting the mix-ups by hand: every reading would redo it.
**Open**: the family of a detection is not read: it names the wrong reason for some faults
(an out-of-memory seen through CPU), and the reason is the explainer's to give.

## 2026-12-16: The eval days are scored once, on the frozen detector `robust-z-floor1-gap1000-share20-apache03-rw50k-gate`

**Problem**: the detector was built on the train days and chosen on the tuning days over
some forty experiments; several choices were made on the tuning days themselves (which
variant to keep) and the log gate was designed after reading them. The tuning score
(75.2) is therefore optimistic by an unknown amount.
**Decided** (the owner, 2026-12-16: "run the detector on the eval days to get the score
and we will decide if we need to keep tuning or not"): the configuration
`experiments/robust-z-floor1-gap1000-share20-apache03-rw50k-gate.toml` is frozen and
replayed on the three eval days with `--eval-days-granted-by-owner`, then aggregated once
with the same flag. This grant covers that experiment, those replays and that aggregate,
nothing else. The train and tuning days are replayed again with the same build, after the
bronze correction of the docker span clock, so the three numbers come from one code and
one data.
**Rejected**:
- Scoring several candidates on the eval days and keeping the best: that would choose on
  the eval days.
**Open**: the owner will decide from this score whether to keep tuning. If tuning goes on
after it, the eval days have served a decision: any later number on them is a tuning
number, to be tagged as such (`ml-experiments`, rule 2), and no untouched day remains.

## 2026-12-18: The explainer is scored on triggers at t0 read after three waits, on three candidates, on the detector's day roles; a dismissed alert is removed before the detection scoring

**Problem**: the explainer's approach was approved on 2026-12-18
(`.claude/decisions/architecture.md`) with five points left open: how a dismissed alert is
scored, what a supplied trigger carries and how far the explainer reads after it, the role
of the days, the language of the first version, and how many candidates it outputs.
**Decided** (proposed by Claude, approved by the owner on 2026-12-18; the three waits are
the owner's):
- A dismissed alert: the platform is scored twice by the one detection scoring module,
  once on every detection (the detector alone) and once with the dismissed detections
  removed first (the detector and the explainer). A dismissed false positive is one false
  positive fewer; a dismissed true alert is an incident no longer found. Both rows are
  reported side by side.
- A supplied trigger carries a time only, the t0 of a labelled incident, and no component.
  The explainer reads telemetry up to the trigger time plus a wait and nothing after it.
  Three waits are measured, 3, 5 and 10 minutes; 3 minutes is the detector's median delay
  on `rule-levels-v4`.
- The role of each day stays the one of `DAY_ROLES`, as used for the detector: rules are
  written on the train days, chosen on the tuning days, and the eval days are scored on
  the owner's grant. That the eval days were scored three times for the detector is
  accepted: none of those scorings chose anything of the explainer.
- The first version is Python, run offline: the supplied-trigger stage needs no service.
  The language of `service-explainer` is chosen when it runs behind the detector.
- The explainer outputs three ranked candidates, reported at top-1 and top-3 (rule 9 of
  the `rca-evaluation` skill).
**Rejected**:
- A trigger that carries the incident's component: a third of the answer would be given.
- Reading only up to t0: the fault has just started and most series do not show it yet.
- A penalty or a credit of its own for a dismissal: a second definition beside the
  detection scoring, with a weight to choose.
- A new split of the days for the explainer: every earlier detector result would sit on
  other roles than the explainer's.
**Open**: which of the three waits the end-to-end stage keeps (the owner's call, after the
tuning days). With a 10-minute wait the evidence of an incident can hold the start of the
next one: incidents can be 11 minutes apart.

## 2026-12-18: An invalid candidate is right on no element

**Problem**: rule 9 of the `rca-evaluation` skill says a candidate that names a component or
a reason outside the closed lists is invalid, counted and never mapped, but not what it
scores. The telemetry holds four nodes that never carry a label (`dockerA1-2`,
`dockerB1-2`), so an explainer can name one. The review of `b30a927` raised it as a metric
definition.
**Decided** (proposed by Claude, approved by the owner on 2026-12-18): an invalid candidate
is right on no element, its valid elements included, and keeps its rank among the three.
The count of invalid candidates is reported. It is what `scoring.root_cause` already does.
**Rejected**:
- Credit for the elements that are on their lists: a second rule for one case, and no
  pressure to answer inside the lists, which a rules explainer always can.
- Mapping a docker host to a labelled component in the scoring (the owner's question): a
  docker host is a node of its own, with its own spans and container metrics, and no
  document links it to a labelled component; a mapping would be a guess that turns a wrong
  answer into a right one. Following the call graph from a docker host to the component
  at fault is the explainer's work and is scored as such.

## 2026-12-19: The end-to-end stage explains each detection of the frozen detector, read 300 s after it, and is scored by incident through the detection matching

**Problem**: the owner asked on 2026-12-19 for the end-to-end stage on the train and tuning
days (rule 10 of the `rca-evaluation` skill). The earlier entries fix the two detection
rows and the 300 s wait but not what a trigger is once it comes from the detector, nor how
a candidate reaches an incident.
**Decided** (by Claude, as the reading of the earlier entries closest to the
supplied-trigger stage; put to the owner with the first results, cheap to redo):
- A trigger is one `detection` row of the latest `done` run of `rule-levels-v4` on a day
  scenario. It carries its time only, as at the supplied-trigger stage: the explainer
  under test is the same `rules-v2`, unchanged, and it reads up to the detection time plus
  300 s.
- An incident's candidates are those of the detection matched to it by the detection
  scoring module (rule 8). An incident without a matched detection has no candidate and is
  wrong on every element. Results are reported over all incidents (the platform) and over
  the detected ones (the explainer behind the detector).
- The time element is scored as rule 9 says (within one minute of t0) and reported beside
  component and reason together: the trigger is no longer t0, so it now measures something.
- `rules-v2` has no dismissal rule, so the two detection rows are equal in this first
  run. What it says on false positives and duplicates is reported as counts and read, and
  a dismissal rule is proposed from the train days only, not applied.
- No eval day is read.
**Rejected**:
- Giving the explainer the detection's component: the supplied-trigger numbers would no
  longer compare, and `rules-v2` recomputes the detector's rule decisions anyway.
- Scoring candidates by detection instead of by incident: duplicates would count an
  incident several times.
**Open** (the owner's calls, after the results): the dismissal rule and its level; whether
the candidate's time becomes an estimate of the onset; whether the wait after a detection
should be shorter than after t0, the detection coming a few minutes after t0 already.

## 2026-12-19: Component and reason together is a root-cause element of its own; the day without incident has its own false positive row

**Problem**: end to end, "all three" (rule 9) is dominated by the time element, which
measured the detection's delay: 7 of 43 and 6 of 50, while component and reason together
were right on 36 and 38, counted by a study script only. And `just aggregate` does not
print the false positives of the day without incident on their own, which rule 6 asks.
**Decided** (by the owner, 2026-12-19, on Claude's proposal):
- `scoring/root_cause.py` scores a fourth element, component and reason together, at
  top-1 and top-k, logged and printed at both stages beside component, reason, time and
  all three. No existing element changes.
- `just aggregate` prints the false positives of the scenarios without incident as their
  own row, with the helper the end-to-end table already uses.
**Rejected**: replacing "all three" by the new element: rule 9 and OpenRCA score the time.

## 2026-12-22: The eval days are scored once for the explainer, on `rules-v3` and the constant explainer, at both stages

**Problem**: every number of the explainer so far is in-sample (train) or chosen with the
tuning days in view (`docs/scoring.md`). The eval days are the only days on which nothing of
the explainer was designed.
**Decided** (the owner, 2026-12-22, on Claude's proposal): with
`--eval-days-granted-by-owner`, four scorings on the three eval days at the wait of 300 s:
`rules-v3` (source `rules`, design D1, calibration `family-calibration-train-v2`) and the
constant explainer, each at the supplied-trigger stage and end to end. The code is `2714f12`.
The end-to-end stage reads the existing `rule-levels-v4` runs of these days; nothing is
replayed. This grant covers those four scorings and reading their misses, nothing else.
How the result is read, written before it is known:
- The number to beat is the constant explainer, and the main number is component and reason
  together, first candidate, end to end, over every incident.
- `rules-v3` is reported as it comes out. Nothing of it is changed from these days; a later
  version scored on them is a tuning number and is tagged as such.
- The end-to-end number is clean for the explainer, less so for the platform: the detector
  was scored on these days three times before.
**Rejected**:
- Scoring `rules-v1`, `rules-v2` or the other waits beside it: it would invite choosing on
  the eval days.
- One more pass on the onset estimate first: each pass on tuning makes its number less clean.
