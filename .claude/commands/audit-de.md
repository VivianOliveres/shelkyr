---
description: Audit a data pipeline script against the data-engineering rules. Invokes the data-engineer-python agent.
argument-hint: "<file> [<file2> ...]"
---

# /audit-de

Delegate an audit of the given script(s) to the `data-engineer-python` agent, which reads
the sibling scripts and the consumers even when they are not passed. Relay its report as it
is, including whether data already produced must be re-produced.
