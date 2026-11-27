# Git

- Work and commit directly on `master`. A branch or a worktree (`isolation: worktree`
  included) exists only when the owner asks for one: "the change is complex" is not a
  reason. The guard hook asks the owner before one is created, before `git push` and before
  `git reset --hard`.
- Stage explicit paths after reading `git status`, never `git add -u` or `git add .`: an
  unrelated change is reported, not swept in. Run `pre-commit run` on the staged files. The
  pre-commit git hook gates every commit; a hook that is wrong is reported, never bypassed
  or weakened.
- Message: `[scope] imperative subject`, under 50 characters; the body says why.
- The author and the committer are the owner, from the git configuration: never `--author`,
  never a `Co-Authored-By` or "Generated with" line, never a change to `user.name` or
  `user.email`. `attribution` in `.claude/settings.json` is empty for the same reason.
- Never commit secrets, personal data (fixtures included), model weights or generated files.
