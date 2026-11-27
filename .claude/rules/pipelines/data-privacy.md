---
paths:
  - "pipelines/**"
  - "**/migrations/**"
---

# Data privacy

Shelkyr holds no personal data: the Bank dataset is public and its identifying values are
masked at the source (`IPAddress`, `OperName`, `DatabaseName`, `TableName` in the log
lines; `docs/bank-dataset.md`). The rule is to keep it that way.

- A new data source (another dataset, real logs, incident reports, chat exports) is checked
  for personal data before its first write to bronze: names, emails, handles, account ids,
  IP addresses, device ids, and free text a person wrote. In doubt, treat the field as
  personal data and ask.
- If it holds any, stop and ask. The owner's decision is an entry in
  `.claude/decisions/data-privacy.md` naming the dataset, the exact columns, the purpose,
  the retention period and how one person's rows are deleted in every derived dataset.
  Without that entry the fields are dropped at ingestion, before the first write.
- No data of another project is copied into Shelkyr's lake, database, MLflow or prompts.
