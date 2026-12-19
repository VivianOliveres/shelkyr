---
name: rca-evaluation
description: Rules for any code that replays incident days, scores the anomaly detector or the root-cause explainer, or reports a detection or RCA metric - replay integrity, metric definitions, the score, what to report. Load before writing or reviewing a detector, an explainer, the replayer or the backtest.
---

# RCA evaluation: replay and backtest

The vocabulary is the glossary of `CLAUDE.md`. Splits, seeds, MLflow logging and the
reviewer brief are in `ml-experiments`; LLM calls are in `llm-inference`. This skill adds
what is specific to detecting and explaining incidents on a replayed timeline.

The detection metrics (rules 6 to 8) have ONE definition, the scoring module
`pipelines/src/scoring/detection.py`: the backtest and every report import it, nothing
restates its constants, and where the text below and the module disagree, say so and stop.
The root-cause metrics (rule 9) have ONE definition too, the scoring module
`pipelines/src/scoring/root_cause.py`, under the same rule.

## Replay integrity

**1. Nothing under test reads past the replay clock.** A detector or an explainer receives
only events whose available time is at or before the clock. This covers what is easy to miss:

- an aggregate, a baseline, a scaler or a seasonal profile fitted on the whole day or on
  days after the one replayed;
- a log template dictionary or a dependency graph built from the full dataset;
- a threshold tuned on the incidents it is then scored on;
- a file read by path instead of through the stream (the whole day is on disk).

Anything fitted offline is fitted on train days only, and states which days.

**2. Labels never enter the stream.** `record.csv` and `query.csv` are read by the scoring
code and by nothing else. The explainer never receives an OpenRCA task window either: in
Shelkyr it is triggered by a detection, not by the half-hour window of `query.csv`. A run
that does give it the window is an OpenRCA-protocol run and is reported under that name.
The replayer both publishes and scores, so it keeps the two apart: the publishing code
never imports the label reader, and a test holds that. A replay runs on a scenario
of the catalogue (the `replay` skill): a window derived from the labels on the scoring
side, cut where no detection window is, with a lead for the detector to build its state.
The bounds of an incident scenario say when its incidents are (the first comes one lead
after the start), so a reported number comes from the day scenarios.

**3. Time comes from the data.** Ordering, the replay clock, the detection time and the
detection delay are computed from `available_time` (UTC), the instant a row could first be
known, never from the wall clock of the machine running the replay. `event_time` says when
the thing happened and is kept beside it. Both are written once, when bronze is written
(`.claude/decisions/storage-layout.md`); units differ by signal (`docs/bank-dataset.md`).

**4. The replay is deterministic.** Same day, same code, same configuration: the same
detections. Events with equal timestamps have a defined order. A component that samples or
calls a model at temperature above 0 is run several times and reported with its spread.

**5. Days are the unit of splitting.** Incidents of one day share their context, so a day
is entirely train, tuning or eval. The assignment of days is one constant, imported
everywhere: `DAY_ROLES` in `pipelines/src/scoring/day_roles.py` (the decision:
`.claude/decisions/evaluation.md`, 2026-12-02, "The ten days are split in time"). Tests hold
that every dataset day has exactly one role and that no scenario of the catalogue touches
days of two roles; a scenario's role is its day's (`Scenario.role`). The day without
incident is not spent on tuning thresholds unless another source of normal periods exists
for the reported false-positive number.

**The eval guard.** Scoring an eval day is the owner's decision, each time. `just replay`,
`just replay-scenarios` and `just aggregate` refuse a scenario of an eval day (exit 1, one
line naming the eval scenarios, before the reset and before anything is read) unless given
`--eval-days-granted-by-owner`; `days` holds the eval days, `train` and `tuning` do not. With
the flag, the replay run is tagged `eval_days_scored=true` (a publish-only run scores
nothing and stays `false`), and the result is tagged `eval_days_scored` and `day_roles` and
says so on the first line of its table. Every result's first line names the day roles it
pools, so a tuning-day number is never read as an eval number. There is no exemption in
code, not even for a detector that reads no telemetry: the fixed-rate runs already made on
eval days stay valid `done` runs, and aggregating them again needs the flag like anything
else. The flag is never passed without the owner's grant for that command.

## Metrics

**6. Detection.** For each incident with root cause time t0:

| metric | definition |
|---|---|
| detected | a detection is matched to the incident (rule 8): it lies inside the detection window `[t0 - 1 min, t0 + 15 min]` |
| detection rate | detected incidents / incidents, as a count and a share |
| found on own component | detected incidents whose matched detection names the incident's component, as a count out of the incidents; 0 for a detector that names none, and the table says so |
| detection delay | the matched detection's time minus t0; negative when it comes before t0 |
| false positive | a detection outside every incident's detection window and outside every exclusion |
| excluded | a detection outside every incident's detection window and inside an exclusion: the window of an unlabelled user-facing failure listed by hand (the file and its rule: `docs/scoring.md`). Neither found nor false |
| duplicate | a further detection for an incident already matched (rule 8) |

**The labels are a subset of the failures in the telemetry** (`docs/bank-dataset.md`): a
false positive is a detection that neither the labels nor the exclusions explain, not a
proven mistake: the exclusions hold only the failures visible on the business KPIs. Report the
count, and read a sample of them (rule 13) before calling a detector noisy. The day
without incident has almost no traffic for nine hours, so its false-positive rate says
little about a busy day.

Report the delay as median and 90th percentile over detected incidents, never as a mean
over all incidents. Report false positives as a count and a rate per hour of normal
period (the exclusions are not normal period), and separately for the day without
incident. Report the excluded detections as their own count, and per category how many
exclusions hold one, out of those the scored windows reach.

**7. One row, one detection; the detector groups.** A detector that stays raised for ten
minutes produced one detection, at the time it first raised: it writes a `detection` row
only when it decides a new incident starts. That grouping rule (per component, the quiet
period before a new row) is part of the experiment, tuned on tuning days. The scorer
merges nothing: every row counts, as an on-call person would receive it
(`.claude/decisions/evaluation.md`, 2026-11-30). Never use point adjustment (counting a
whole labelled segment as found when one point in it is flagged): it makes a random scorer
look good.

**8. One detection, one incident.** Incidents can be 11 minutes apart and each is an
independent failure to be found on its own, so detection windows overlap. Detections are
taken in order of `detected_at`, then `sequence`, in two passes
(`.claude/decisions/evaluation.md`, 2026-12-15): first, a detection that names a component
goes to the earliest incident not yet matched ON THAT COMPONENT whose detection window
contains it; then every detection still unmatched is exactly one of:

| verdict | definition |
|---|---|
| match | goes to the earliest incident not yet matched whose detection window contains it, whatever its component |
| duplicate | inside at least one window, but every such incident is already matched |
| excluded | outside every incident's detection window, inside an exclusion |
| false positive | outside every incident's detection window and every exclusion |

An incident's window wins over an exclusion. The exclusion list is read by the scoring
only, like the labels: no publishing code and no component under test reads it.

Duplicates are reported as their own count, never folded into the false positives: they
measure bad grouping. A detection without a component only takes the second pass, so a
detector that names none is matched by time alone. A match on another component stays a
match: whether the root cause's component is right is rule 9. The matching is logged, with
each detection's component, so a reader can audit it.

**The score.** One number per run and per result: NAB's score
(`.claude/decisions/evaluation.md`, 2026-12-02), computed by the scoring module from the
verdicts above (`nab_parts`, `nab_metrics`). The formula, its sources and what it does not
say are in `docs/scoring.md`; the module is the definition. It is logged beside the metrics
of rule 6, which stay: the score does not say which of them moved.

- Its false positive weight (`NAB_A_FP`) is the owner's decision
  (`.claude/decisions/evaluation.md`, 2026-12-02, "The false positive weight of the score is
  1"). It is never changed once a method that reads telemetry has been scored: every earlier
  result would stop being comparable. `just calibrate-nab` only reports the weight at which a
  random detector would score zero; it checks nothing.
- A result is read against zero: at the stored weight every fixed-rate experiment scores far
  below it, so a score above zero is not explained by firing on a schedule. The fixed-rate
  experiments stay as a check of the scoring path.
- Its interval resamples the incidents only and holds the false positive cost fixed (its
  metric names say `incident`): it is not an interval over the false positives.

**9. Root cause.** A candidate is scored on three elements, each against `record.csv`:
component (exact), reason (exact, from the closed list), time (within one minute of t0, as
OpenRCA does). Report each element alone and all three together, at top-1 and top-k for
the k the explainer outputs. Report as a fourth element component and reason together, one
candidate right on both whatever its time, beside the others (`.claude/decisions/evaluation.md`,
2026-12-19). An explanation that names a component or a reason outside the
known lists is invalid: count it, do not map it to the nearest value. It is right on no
element (`.claude/decisions/evaluation.md`, 2026-12-18).

**10. Measure the stages separately, then end to end.** The explainer is scored twice: on
every incident with a detection supplied at t0 (what it can do), and on the detector's real
detections (what the platform does). Low end-to-end accuracy with a missed detection is a
detector problem, not an explainer problem.

## What a result needs before it is believed

**11. The bar is a score above zero.** No baseline row is built or reported for detection
(`.claude/decisions/evaluation.md`, 2026-12-02, "A detection result is read against zero"):

- detection: a method is judged on its score (rule 8, "The score"). Zero is a detector that
  never fires; a method that does not score above zero adds nothing. For scale only,
  `docs/scoring.md` gives the score of a clock that fires every 15 minutes and reads no
  telemetry, on the ten day scenarios. The fixed-rate experiments exist to check the scoring
  path, not to sit in a results table;
- root cause: the number to beat is the most frequent component and the most frequent
  reason of the train days, with no telemetry read at all: the constant explainer
  (`pipelines/src/explainer/constant.py`), scored by `just score-explainer`; its result is
  in `docs/scoring.md`.

**12. Few incidents, wide margins.** The dataset has 136 incidents and some reasons have
fewer than ten. Report counts beside every share, a bootstrap interval resampled by
incident, and per-reason and per-component tables as counts. A difference inside the
interval is not a result.

An experiment's result over several scenarios pools their incidents, never averages their
runs (`.claude/decisions/evaluation.md`, 2026-12-01): `just aggregate <experiment>
<scenario>... | days | train | tuning` takes the latest `done` run of the experiment on each scenario,
refuses a list with a scenario lacking one, re-scores each run from its `detection` rows and
computes every metric once on the pool (`pool_scores` in the scoring module). An experiment
kept out of report tables (`EXCLUDED_EXPERIMENTS`, `pipelines/src/scoring/experiment_result.py`)
is refused unless `--allow-excluded` is given, and runs made by different builds of a
service under test (`replay_run.service_versions`) unless `--allow-mixed-builds` is given;
either result then says so.

**13. Read the misses.** For missed incidents, false positives and wrong root causes, look
at the telemetry around the time and say what they share (a reason, a component without
logs or traces, an overlap with the previous incident).

**14. Every backtest is an MLflow run** with: the days replayed and their role, the
detector and explainer versions and parameters, the scoring parameters (the detection
window, NAB's weights, the version of the exclusion list),
the code provenance, the metrics above, and the list of detections with their matching as
an artifact.

## Before writing: answer in one line each

1. Which days are train, tuning and eval (`DAY_ROLES`, `pipelines/src/scoring/day_roles.py`),
   and does this scoring touch an eval day (the owner's grant, rule 5)?
2. For every input of the component under test: at what available time does it become
   available, and what guarantees it is not read earlier?
3. Which earlier experiment does this compete with, and what is that experiment's score?
4. Is this scored in isolation (detection supplied) or end to end?

## Delivery evidence

5. The MLflow run id, the days replayed and the number of incidents scored.
6. The metrics table with the score first, then the counts and intervals.
7. Two replays of the same day giving the same detections (or the measured spread).
8. What the misses have in common, and the reviewer brief of `ml-experiments`.
