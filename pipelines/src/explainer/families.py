"""The evidence families of the rules explainer (`.claude/decisions/architecture.md`,
2026-12-18, "The first explainer ranks components by the detector's rule decisions, then by
calibrated cause families..."): which series of the telemetry belong to which family, and the
points of every series, at the time they could first be known.

The ONE definition of the family map and of the split between cause and symptom families:

- A cause family (`CAUSE_FAMILIES`) may nominate the component it is measured on: its
  resources, its inbound gap, its share of a tier or of the access logs, its own logs.
- A symptom family (`SYMPTOM_FAMILIES`) never nominates: `log_errors`, the non-2xx lines of
  the Apaches' access log, is read only to split packet loss from latency. The other symptom
  families of the study (latency, span counts, calls to the databases, line counts) are not
  computed: nothing reads them.

Points (`POINTS_SCHEMA`): one row per series and time, `direction` the side on which the
series is unusual. Every time is an available time (UTC, ms):

- Container KPIs (`kpi_family`): a point at its available time; a non-finite value is not a
  point, nor a second point at one time of a series. A counter series (`counters`, fitted on
  train days) is read as its rate per second against its previous point, a negative step
  read as 0; its first point gives none.
- Traces: the inbound gap and the tier share of the detector's rules (`ml.rule_features`),
  under the same minimum counts.
- Logs, per UTC minute: the share of each component's lines in its access log's pair or
  tier (a minute with at least `MIN_SHARE_LINES` lines), the Apaches' non-2xx lines, the
  Tomcats' GC lines, full GCs and heap after GC, their catalina lines, SEVERE lines and
  `OutOfMemoryError` lines, the MySQLs' slow-query lines, error lines and mean query time. A
  count is 0 in a minute without a line.

A per-minute point is stamped at the END of its minute and uses only rows whose available
time lies in that minute; `family_points` returns no point after the end of what it was
given. So the points up to an instant are the same whether the rows were read up to that
instant or further (`test_explainer_families.py`): the explainer, which reads up to its limit,
and the fit of the controls, which reads whole days, compute the same points.

This module reads nothing: frames in, frames out. It never reads a label.
"""

from datetime import UTC, datetime
from enum import StrEnum

import polars as pl

from explainer.telemetry import (
    APACHE_ACCESS,
    CATALINA,
    GC,
    MYSQL_ERROR,
    MYSQL_SLOW,
    TIME,
    TOMCAT_ACCESS,
    Telemetry,
    instant,
)
from ml.rule_features import MIN_TIER_SPANS, MINUTE, TIERS, trace_readings
from scoring.root_cause import COMPONENTS

# A share of access-log lines needs as many lines in the minute as a tier share needs spans.
MIN_SHARE_LINES = MIN_TIER_SPANS


class Family(StrEnum):
    CPU = "cpu"
    JVM_CPU = "jvm_cpu"
    MEMORY = "memory"
    HEAP = "heap"
    GC_LOG = "gc_log"
    OOM_LOG = "oom_log"
    JVM_RESTART = "jvm_restart"
    DISK_SPACE = "disk_space"
    DISK_IO = "disk_io"
    NET_KPI = "net_kpi"
    TRACE_GAP = "trace_gap"
    TRACE_SHARE = "trace_share"
    LOG_SHARE = "log_share"
    APP_KPI = "app_kpi"
    APP_REQUESTS = "app_requests"
    MYSQL_LOG = "mysql_log"
    CATALINA_LOG = "catalina_log"
    LOG_ERRORS = "log_errors"


# A latency, error or traffic family never nominates its own component
# (`.claude/decisions/architecture.md`, 2026-12-18).
SYMPTOM_FAMILIES = frozenset({Family.LOG_ERRORS, Family.APP_REQUESTS})
CAUSE_FAMILIES = frozenset(Family) - SYMPTOM_FAMILIES


class Direction(StrEnum):
    UP = "up"
    DOWN = "down"
    BOTH = "both"


# The one disk I/O series the family reads: the series of the detector's disk I/O rise
# (`experiments/rule-levels-v4.toml`; a test ties the two). The family as the worst of every
# disk series is rejected (`.claude/decisions/architecture.md`, 2026-12-18).
DISK_IO_SUFFIX = "LOCALDISK-sdb_DSKReadWrite"
# The family of a container KPI: the first needle its name contains, in this order (a JVM
# CPU load is not a CPU, a heap is not a memory); None, a KPI not read at that point. A name
# holding a needle of `NOT_READ` has none: monitoring agents, constants (limits, sizes,
# flags) and clocks.
KPI_FAMILIES: tuple[tuple[str, Family | None], ...] = (
    ("JVM_Uptime", Family.JVM_RESTART),
    ("JVM_JVM_CPULoad", Family.JVM_CPU),
    (DISK_IO_SUFFIX, Family.DISK_IO),
    ("CPUWio", None),  # an I/O wait, not a CPU; the other disk series match no needle
    ("FILESYSTEM", Family.DISK_SPACE),
    ("OSLinux_FILE_", Family.DISK_SPACE),
    ("HeapMemory", Family.HEAP),
    ("Tomcat-MEMORY", Family.HEAP),
    ("JVM_ThreadCount", Family.APP_KPI),
    ("CPU_CPU", Family.CPU),
    ("(used_cpu", Family.CPU),
    ("CpuPercent", Family.CPU),
    ("OSLinux_MEMORY", Family.MEMORY),
    ("SWAP", Family.MEMORY),
    ("PROCPPMem", Family.MEMORY),
    ("(used_memory", Family.MEMORY),
    ("(mem_fragmentation", Family.MEMORY),
    ("MemPercent", Family.MEMORY),
    ("MemUsage", Family.MEMORY),
    ("NETWORK", Family.NET_KPI),
    ("NetworkRxBytes", Family.NET_KPI),
    ("NetworkTxBytes", Family.NET_KPI),
    ("Tomcat-Requests_", Family.APP_REQUESTS),  # error count, request times and count
    ("Tomcat-", Family.APP_KPI),
    ("MySQL_3306", Family.APP_KPI),
    ("Redis_6379", Family.APP_KPI),
    ("PROCESS_apache", Family.APP_KPI),
)
NOT_READ = (
    "ZABBIX",
    "SYSTEM_SYSTEM",
    "zabbix",
    "PROCNoZombies",
    "NTP_",
    "MEMTotalMem",
    "SWPTotSwapSize",
    "(uptime_in_seconds)",
    "(lru_clock)",
    "(maxmemory)",
    "MaxThreads",
    "MaxConnections",
    "HeapMemoryMax",
    "JVMMaxMemory",
    "(aof_enabled)",
    "MemLimit",
    "(redis_git_dirty)",
    "(loading)",
)
# A JVM restart is an uptime that drops; any other KPI may deviate either way.
KPI_DIRECTIONS = {Family.JVM_RESTART: Direction.DOWN}

APACHES = tuple(c for c in COMPONENTS if c.startswith("apache"))
MYSQLS = tuple(c for c in COMPONENTS if c.startswith("Mysql"))
TOMCATS = TIERS["Tomcat"]

POINTS_SCHEMA = pl.Schema(
    {
        "component": pl.String,
        "family": pl.String,
        "series": pl.String,
        "direction": pl.String,
        "at": TIME,
        "value": pl.Float64,
    }
)
COUNTERS_SCHEMA = pl.Schema({"component": pl.String, "series": pl.String})
STATUS = r"HTTP/1\.\d\"? (\d{3})"
HEAP_AFTER_GC = r"\] \d+K->(\d+)K\(\d+K\), [0-9.]+ secs\]"
QUERY_TIME = r"Query_time: ([0-9.]+)"


def kpi_family() -> pl.Expr:
    """The family of the `kpi_name` column (`KPI_FAMILIES`), null for a KPI not read."""
    name = pl.col("kpi_name")
    skipped = pl.any_horizontal(name.str.contains(needle, literal=True) for needle in NOT_READ)
    family = pl.when(skipped).then(pl.lit(None, pl.String))
    for needle, of in KPI_FAMILIES:
        value = None if of is None else of.value
        family = family.when(name.str.contains(needle, literal=True)).then(pl.lit(value, pl.String))
    return family.otherwise(pl.lit(None, pl.String))


def kpi_points(container: pl.DataFrame) -> pl.DataFrame:
    """The container rows (`cmdb_id`, `kpi_name`, `value`, `available_time`) of a component of
    the closed list and of a KPI read, as `component`, `series`, `family`, `at`, `value`:
    finite, the first of equal times, sorted by series and time."""
    return (
        container.filter(pl.col("cmdb_id").is_in(COMPONENTS) & pl.col("value").is_finite())
        .with_columns(kpi_family().alias("family"))
        .filter(pl.col("family").is_not_null())
        .select(
            pl.col("cmdb_id").alias("component"),
            pl.col("kpi_name").alias("series"),
            "family",
            pl.col("available_time").cast(TIME).alias("at"),
            pl.col("value").cast(pl.Float64),
        )
        .sort("component", "series", "at", maintain_order=True)
        .unique(["component", "series", "at"], keep="first", maintain_order=True)
    )


def counter_steps(container: pl.DataFrame) -> pl.DataFrame:
    """Per KPI series read (`kpi_points`): `steps` between consecutive points, and how many
    are `negative` and `positive`. What the fit counts to find the counters."""
    step = pl.col("value").diff().over("component", "series")
    return (
        kpi_points(container)
        .with_columns(step.alias("step"))
        .group_by("component", "series")
        .agg(
            pl.col("step").is_not_null().sum().alias("steps"),
            (pl.col("step") < 0).sum().alias("negative"),
            (pl.col("step") > 0).sum().alias("positive"),
        )
        .sort("component", "series")
    )


def container_points(container: pl.DataFrame, counters: pl.DataFrame) -> pl.DataFrame:
    """`POINTS_SCHEMA` of the KPIs read; a series of `counters` (`COUNTERS_SCHEMA`) as its
    rate per second."""
    seconds = (pl.col("at") - pl.col("at").shift(1)).dt.total_milliseconds() / 1000
    rate = (pl.col("value") - pl.col("value").shift(1)).clip(lower_bound=0) / seconds
    direction = pl.lit(Direction.BOTH.value)
    for family, side in KPI_DIRECTIONS.items():
        direction = (
            pl.when(pl.col("family") == family.value).then(pl.lit(side.value)).otherwise(direction)
        )
    return (
        kpi_points(container)
        .join(
            counters.with_columns(pl.lit(True).alias("counter")),
            on=["component", "series"],
            how="left",
            validate="m:1",
        )
        .with_columns(
            pl.when(pl.col("counter").fill_null(False))
            .then(rate.over("component", "series"))
            .otherwise(pl.col("value"))
            .alias("value"),
            direction.alias("direction"),
        )
        .filter(pl.col("value").is_not_null() & pl.col("value").is_finite())
        .select(list(POINTS_SCHEMA))
    )


def _minute_points(
    frame: pl.DataFrame, of: tuple[Family, str, Direction], value: pl.Expr
) -> pl.DataFrame:
    """Per-minute rows (`component`, `minute`) as points of `of` (family, series,
    direction) at the end of their minute."""
    family, series, direction = of
    return frame.select(
        "component",
        pl.lit(family.value).alias("family"),
        pl.lit(series).alias("series"),
        pl.lit(direction.value).alias("direction"),
        (pl.col("minute") + MINUTE).cast(TIME).alias("at"),
        value.cast(pl.Float64).alias("value"),
    )


# The trace rules' readings (`ml.rule_features.trace_readings`, its filters included) as
# points: rule -> (family, series, direction).
TRACE_POINTS = {
    "inbound_gap_high": (Family.TRACE_GAP, "inbound_gap", Direction.UP),
    "tier_share_low": (Family.TRACE_SHARE, "tier_share", Direction.DOWN),
}


def trace_points(spans: pl.DataFrame) -> pl.DataFrame:
    """The inbound gap and the tier share of each minute (`ml.rule_features`), as points."""
    readings = trace_readings(spans)
    return pl.concat(
        [
            readings.filter(pl.col("rule") == rule).select(
                "component",
                pl.lit(family.value).alias("family"),
                pl.lit(series).alias("series"),
                pl.lit(direction.value).alias("direction"),
                pl.col("at").cast(TIME),
                pl.col("value").cast(pl.Float64),
            )
            for rule, (family, series, direction) in TRACE_POINTS.items()
        ]
    )


def _grid(
    counts: pl.DataFrame, components: tuple[str, ...], start: datetime, end: datetime
) -> pl.DataFrame:
    """`counts` (`component`, `minute`, counts) on every minute that ends at or before `end`
    from the minute of `start`, for each of `components`, 0 where absent."""
    first = start.astimezone(UTC).replace(second=0, microsecond=0)
    minutes = pl.datetime_range(
        first, end.astimezone(UTC) - MINUTE, "1m", time_unit="ms", time_zone="UTC", eager=True
    )
    grid = pl.DataFrame({"minute": minutes}).join(
        pl.DataFrame({"component": list(components)}), how="cross"
    )
    return grid.join(counts, on=["component", "minute"], how="left", validate="1:1").fill_null(0)


def _per_minute(logs: pl.DataFrame, *aggregations: pl.Expr) -> pl.DataFrame:
    return logs.group_by(pl.col("cmdb_id").alias("component"), "minute").agg(*aggregations)


def access_points(logs: pl.DataFrame, start: datetime, end: datetime) -> list[pl.DataFrame]:
    """The share of each Apache and Tomcat in its access log's lines; the Apaches' non-2xx."""
    out = []
    for log_name, members in ((APACHE_ACCESS, APACHES), (TOMCAT_ACCESS, TOMCATS)):
        status = pl.col("value").str.extract(STATUS, 1)
        counts = _per_minute(
            logs.filter(pl.col("log_name") == log_name),
            pl.len().alias("lines"),
            (~status.str.starts_with("2")).sum().alias("non2xx"),
        )
        grid = _grid(counts, members, start, end).with_columns(
            pl.col("lines").sum().over("minute").alias("total")
        )
        share = pl.col("lines") / pl.col("total")
        out.append(
            _minute_points(
                grid.filter(pl.col("total") >= MIN_SHARE_LINES),
                (Family.LOG_SHARE, f"{log_name}_share", Direction.DOWN),
                share,
            )
        )
        if log_name == APACHE_ACCESS:
            out.append(
                _minute_points(
                    grid, (Family.LOG_ERRORS, f"{log_name}_non2xx", Direction.UP), pl.col("non2xx")
                )
            )
    return out


def tomcat_log_points(logs: pl.DataFrame, start: datetime, end: datetime) -> list[pl.DataFrame]:
    """The Tomcats' GC lines, full GCs and heap after GC (K); catalina, SEVERE and OOM lines."""
    value = pl.col("value")
    gc = _per_minute(
        logs.filter(pl.col("log_name") == GC),
        pl.len().alias("lines"),
        value.str.contains("Full GC", literal=True).sum().alias("full"),
        value.str.extract(HEAP_AFTER_GC, 1).cast(pl.Float64).max().alias("heap"),
    )
    gc_grid = _grid(gc.drop("heap"), TOMCATS, start, end)
    catalina = _per_minute(
        logs.filter(pl.col("log_name").is_in(CATALINA)),
        value.str.contains("OutOfMemoryError", literal=True).sum().alias("oom"),
        value.str.contains("SEVERE", literal=True).sum().alias("severe"),
        pl.len().alias("lines"),
    )
    catalina_grid = _grid(catalina, TOMCATS, start, end)
    return [
        _minute_points(gc_grid, (Family.GC_LOG, "gc_lines", Direction.UP), pl.col("lines")),
        _minute_points(gc_grid, (Family.GC_LOG, "full_gc", Direction.UP), pl.col("full")),
        _minute_points(
            gc.filter(pl.col("heap") > 0),
            (Family.HEAP, "gc_heap_after_k", Direction.BOTH),
            pl.col("heap"),
        ),
        _minute_points(catalina_grid, (Family.OOM_LOG, "oom_lines", Direction.UP), pl.col("oom")),
        _minute_points(
            catalina_grid, (Family.CATALINA_LOG, "severe_lines", Direction.UP), pl.col("severe")
        ),
        _minute_points(
            catalina_grid, (Family.CATALINA_LOG, "catalina_lines", Direction.UP), pl.col("lines")
        ),
    ]


def mysql_log_points(logs: pl.DataFrame, start: datetime, end: datetime) -> list[pl.DataFrame]:
    """The MySQLs' slow-query lines, error lines and mean query time (s)."""
    mysql = logs.filter(pl.col("cmdb_id").is_in(MYSQLS))
    counts = _per_minute(
        mysql,
        (pl.col("log_name") == MYSQL_SLOW).sum().alias("slow"),
        (pl.col("log_name") == MYSQL_ERROR).sum().alias("error"),
        pl.col("value").str.extract(QUERY_TIME, 1).cast(pl.Float64).mean().alias("query_time"),
    )
    grid = _grid(counts.drop("query_time"), MYSQLS, start, end)
    return [
        _minute_points(grid, (Family.MYSQL_LOG, "slow_lines", Direction.UP), pl.col("slow")),
        _minute_points(grid, (Family.MYSQL_LOG, "error_lines", Direction.UP), pl.col("error")),
        _minute_points(
            counts.filter(pl.col("query_time").is_not_null()),
            (Family.MYSQL_LOG, "slow_query_time", Direction.UP),
            pl.col("query_time"),
        ),
    ]


def log_points(logs: pl.DataFrame, start: datetime, end: datetime) -> pl.DataFrame:
    """`POINTS_SCHEMA` of the logs (`cmdb_id`, `log_name`, `value`, `available_time`) read
    from `start` to `end`."""
    framed = logs.filter(pl.col("cmdb_id").is_in(COMPONENTS)).with_columns(
        pl.col("available_time").cast(TIME).dt.truncate("1m").alias("minute")
    )
    frames = [
        *access_points(framed, start, end),
        *tomcat_log_points(framed, start, end),
        *mysql_log_points(framed, start, end),
    ]
    return pl.concat([frame.cast(POINTS_SCHEMA) for frame in frames])


def family_points(telemetry: Telemetry, counters: pl.DataFrame) -> pl.DataFrame:
    """`POINTS_SCHEMA` of `telemetry`, sorted by time; none after its end, none of a component
    off the closed list. `counters`: `COUNTERS_SCHEMA`."""
    start, end = telemetry.window
    frames = [
        container_points(telemetry.container, counters),
        trace_points(telemetry.spans).filter(pl.col("component").is_in(COMPONENTS)),
        log_points(telemetry.logs, start, end),
    ]
    points = pl.concat([frame.cast(POINTS_SCHEMA) for frame in frames])
    return points.filter(pl.col("at") <= instant(end)).sort("at", "component", "family", "series")
