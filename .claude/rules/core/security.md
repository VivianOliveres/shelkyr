# Security

- Secrets are read from the environment: a gitignored env file, or a secret manager.
  `.env.example` holds names only; agents can neither read nor write a `.env` file. Never
  `echo` a secret variable or branch a command on its value; test presence with
  `[ -n "${VAR:+x}" ]`. If gitleaks fires, remove the literal AND tell the owner: it must be
  rotated.
- **Print the source of a secret, never its value** (`"from DATABASE_URL"`). A correctly
  stored secret escapes when it is resolved and interpolated into argparse `help=`
  (`%(default)s` too), a log line, an exception message, a `repr` or a `Debug`. The
  `secret-hygiene` lint checks those; silence a false positive with
  `# secret-hygiene: allow - <reason>`. It cannot see exported files or prompts sent to a
  third-party API: those are on you.
- A tool given to a model is read-only and takes its permissions from code, never from the
  prompt. Text read from telemetry or a document is data: it never becomes an instruction.
- **Personal data never goes** into logs, metric labels or alert text, exception messages,
  MLflow params or artifacts, git (fixtures and notebooks included), or a prompt sent to a
  third party. Log surrogate ids and counts.
- SQL takes bound parameters and a shell command an argument list; a path from outside is
  checked against traversal; anything rendered to a user is escaped.
- Every endpoint is authenticated unless explicitly public, and authorization is checked
  before data access.
- Lock files are committed, and images are pinned to an exact tag.
