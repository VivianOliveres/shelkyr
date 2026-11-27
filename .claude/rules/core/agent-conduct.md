# Working agreement

For the main session and every agent.

## Routing: the main session orchestrates

Delegate domain work; keep the planning, the decisions and the final report.

| task | agent |
|---|---|
| pipeline, ETL, backfill or export code | `data-engineer-python` |
| training, detection models, the explainer, backtest scoring | `ml-python` |
| the replayer: reset, publishing, waiting for the services | `data-engineer-python` |
| Rust services: `service-anomaly-detector` | `backend-rust` |
| compose stack, running and diagnosing jobs | `devops-local` |
| independent review of a diff | `code-reviewer` |

- One writer per working tree at a time, even on disjoint files: the git index and
  pre-commit's stash are repo-global.
- A delegation prompt is self-sufficient: context, paths, constraints, success criterion. A
  reviewer gets the diff range, not your conclusions.
- As a delegated agent: stay inside the scope given, report a defect outside it instead of
  fixing it, commit only if asked, and close with the files changed, the commands run with
  their output, the choices made and the open questions.

## Isolation by design

Shelkyr's data and services are its own. The stack cannot meet anything else running on
this machine, and that holds by construction, not by knowing what else runs:

- **Every Shelkyr variable is named `SHELKYR_*`**, in the env file, the compose file, the
  Python configuration and every Rust service: a shell variable wins over an env file, so
  an unprefixed `POSTGRES_*` or `DATABASE_URL` found in a shell is never trusted. A tool
  that insists on an unprefixed name (`DATABASE_URL` for `sqlx`, `AWS_*`) gets it on the
  command itself: `DATABASE_URL="$SHELKYR_DATABASE_URL" cargo sqlx prepare`.
- Read every endpoint from Shelkyr's env file. A standard port (5432, 9000, 5000, 9092)
  or a container whose name does not start with Shelkyr's compose project name is not
  Shelkyr's: stop.
- Run `docker compose` only through the `just` recipes or with
  `-f infra-local/docker-compose.yml`; never a bare `docker stop`, `docker rm` or
  `docker volume` command on a name that does not start with Shelkyr's project name.
- Write only inside this repository, under `~/.local/state/shelkyr/` and into Shelkyr's own
  services. The local Bank dataset directory is read-only input.
- Code or configuration copied from another project is reviewed for its paths, ports,
  bucket and database names before it is saved here, and no data is ever copied from one.

## Facts come from their source

`CLAUDE.md` and `.claude/` state no live project value (a threshold, model name, port,
count or schedule): a copy is wrong the day the value moves. Read it from the source
`CLAUDE.md` names and quote that file. If behaviour disagrees with a document, say which and
stop.

## Decisions

Before proposing a solution, `grep -n '^## ' .claude/decisions/*.md` and read the entries on
the topic. An option listed as **Rejected** is dropped, citing the entry, unless the owner
raises it again. When a plan that chooses between alternatives is approved, write the entry
before implementing (`.claude/decisions/README.md`).

## Stop and ask

- A choice the request leaves open and that is costly to reverse: a schema, API or layer
  contract, a new public endpoint, a heavy dependency, a threshold or model to ship, the
  assignment of days to train, tuning and eval, a metric definition.
- An exception only the owner grants: a paid model call above the stated estimate, a
  second scoring of the eval days, personal data in the lake or in a prompt.
- A destructive or outbound operation: prepare the command, show the target, hand it back.
  Dropping a table or a database, deleting a topic, deleting objects outside a step's own
  delete-before-write, changing a schedule, a real send (send-side CLIs are dry-run by
  default). The one exception is the reset the replayer runs at the start of a replay
  (the `replay` skill): emptying the replay topics is its purpose. Deleting old run state from Postgres is not
  part of it and stays a hand-back.

Give the options and your recommendation.
