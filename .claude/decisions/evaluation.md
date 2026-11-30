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
