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
