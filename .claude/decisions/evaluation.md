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
