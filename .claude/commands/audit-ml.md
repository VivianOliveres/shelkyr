---
description: Audit a detector, explainer, backtest or training script against the ML and RCA evaluation rules. Invokes the ml-python agent.
argument-hint: "<file> [<file2> ...]"
---

# /audit-ml

Delegate an audit of the given script(s) to the `ml-python` agent; pass a training script
and its evaluation script together. Relay its report as it is, including whether results
already produced can be trusted or must be re-run.
