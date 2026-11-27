# Infrastructure

## 2026-11-25: Shelkyr's stack is isolated by design

**Problem**: the machine runs other stacks with the same kind of services (Postgres, an
object store, MLflow, a broker), and a shell can export unprefixed `POSTGRES_*` and
`DATABASE_URL` variables, which win over an env file. With the template's defaults (standard
ports, unprefixed names, a compose project named after the `infra-local` directory), `just
up` took a foreign port and `just migrate` would have reached a foreign database.
**Decided**: the stack cannot meet another one, whatever else runs or is exported: a
separate compose project (its name, a literal, prefixes every container, volume and
network), every environment variable named `SHELKYR_*`, its own port range for every
published port, its own bucket, database and MLflow store, and defaults in
`pipelines/src/config.py` that point at Shelkyr's ports. The values are in
`infra-local/.env.example`. No file names another project: the protection is in the
design, not in a list of things to avoid (owner, 2026-11-26). The isolation was required by
the owner; the port range and the names were chosen by Claude.
**Rejected**:
- Unprefixed variable names, with `dotenv-override` in the `justfile` and a guard in
  `migrate.sh`, on the grounds that two stacks never run together: Claude judged it
  sufficient; the owner chose the prefix as the safer option.
- Reusing services that already run on the machine with a separate bucket and database:
  less to run, but one mistake in a variable mixes two projects.
- Keeping the standard ports and never running two stacks together: fails the day both are
  needed, and a default then reaches the wrong stack silently.
- Deny rules and conduct rules naming the other project's directories (in place until
  2026-11-26): removed by the owner, who wants no reference to another project here.

## 2026-11-25: A partition is one UTC+8 day

**Problem**: the dataset ships one directory per day of the Asia/Shanghai timezone, and
`record.csv` and `query.csv` speak in that wall time.
**Decided**: the partition timezone is `Asia/Shanghai`, so one source directory is one
partition; timestamps inside the data are UTC. Chosen by Claude during setup, to be
confirmed by the owner before the first bronze write.
**Rejected**: UTC partitions, which split every source day over two partitions and every
incident day of the labels over two as well.

## 2026-11-27: First start of the stack: two tables, a smoke test, a manual raw copy

**Problem**: the stack had never been started; the plan needed a first step that proves
the services, their logins and the isolation before any pipeline or service is written.
**Decided** (by the owner, on Claude's proposal unless stated):
- The first migration creates `experiment` and `replay_run` only, the two tables whose
  shape is settled; the others come with the first detector.
- The check of every login is a repeatable smoke test (`just smoke`), which also checks
  the container prefix and the port range.
- The raw dataset is copied to `raw/Bank/` by hand, once, with the S3 client of the
  compose file (`.DS_Store` files excluded). The owner's choice: a one-shot copy needs no
  code; the real code starts with the normalisation pipeline.
- No topic is created: their layout is open and belongs with the replayer.
**Rejected**:
- All seven tables up front: five of them would be rewritten once a detector exists.
- A pipeline step for the raw copy, with the path builder and checksums (Claude's
  proposal): rejected by the owner as code for something done once.
