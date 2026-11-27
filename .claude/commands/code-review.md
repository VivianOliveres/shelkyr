---
description: Independent review of recent changes by the code-reviewer agent
argument-hint: "[<commit range>]"
---

# /code-review

Invoke the `code-reviewer` agent on the uncommitted changes, or on the range given
(`HEAD~3`, `<sha>..HEAD`). Give it the range, not your conclusions: the value is a read not
anchored on yours. Relay its report as it is.

This project command replaces Claude Code's bundled `/code-review`.
