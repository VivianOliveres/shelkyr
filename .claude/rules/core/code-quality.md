# Code quality

Function length, parameter count and nesting are limited by the linters
(`pipelines/pyproject.toml`, each crate's `clippy.toml`). What no linter holds:

- A value used in more than one place has ONE definition, and the others import it. Where a
  second copy cannot be removed, a test or an import-time assertion makes the disagreement
  fail; a comment saying "same as X" does not.
- No abstraction with a single implementation, no option for something that never changes,
  no code for a hypothetical requirement.
- One term per concept across code, tables, logs and docs; the glossary is in `CLAUDE.md`.
  `fetch` from an external system, `get` locally; `load` / `save` an artifact, `read` /
  `write` a dataset.
- A comment says why, never what. An error message names the offending value and the
  expected form.
- Batch database writes and model or API calls. Bound every queue and fan-out. Process large
  data partition by partition, never a whole date range in memory.
