---
name: commit
description: Commit the current work on master after pre-commit passes. Use when the user asks to commit.
---

# Commit

1. `git status` and `git diff`: an unknown or unrelated change is reported, not committed.
2. `git add <explicit paths>`. Never `git add -u` or `git add .`.
3. `pre-commit run` (staged files). Fix what it reports, stage the fixes, run again.
4. One commit on `master`: `[scope] imperative subject`, body says why.
5. Do not push unless asked.
