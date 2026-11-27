---
paths:
  - "**/migrations/**"
---

# SQL migrations

- Schema changes go only through `infra-local/migrate.sh` (`create <name>`, then
  `status | up | down 1`), never ad-hoc SQL against a database.
- An applied migration is never edited: add a new one. Every migration has a working down
  migration.
- A migration that GRANTs to a new role or names a new database updates the test-database
  bootstrap of `.claude/rules/lang/rust.md` in the same commit.
- A new query pattern gets its index in the same migration. A change that takes a long lock
  on a large table says so in a comment and in the delivery report.
- Dropping a table or a column that holds data is a destructive operation: prepare it and
  hand it back.
