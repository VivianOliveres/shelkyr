"""The evidence families of the rules explainer (`explainer.families`), on frames of the bronze
schema with invented values and log lines of the dataset's formats (`docs/bank-dataset.md`)."""

import tomllib
from datetime import timedelta

import polars as pl
import pytest
from replayer_bronze import D04, REPO, at, container, log, span

from explainer.families import (
    CAUSE_FAMILIES,
    KPI_FAMILIES,
    SYMPTOM_FAMILIES,
    Family,
    container_points,
    counter_steps,
    family_points,
    kpi_family,
    trace_points,
)
from explainer.telemetry import Telemetry, instant
from storage.datasets import build_frame

T = at(4, 10)  # 03-04 10:00 UTC+8
NO_COUNTERS = pl.DataFrame(schema={"component": pl.String, "series": pl.String})
APACHE_OK = '10.0.0.1 "POST /api HTTP/1.1" 200 253 "-" "k6/0.29.0 (api_url 65428 0'
APACHE_502 = '10.0.0.1 "POST /api HTTP/1.1" 502 253 "-" "k6/0.29.0 (api_url 65428 0'
TOMCAT_OK = "IG02 POST /api HTTP/1.1 200 118 - k6/0.29.0 (api_url 1097 1.097"
GC_LINE = (
    "2021-03-04T10:00:01.000+0800: [GC (Allocation Failure) [ParNew: 1K->2K(3K), 0.01 secs] "
    "1781745K->941878K(4089472K), 0.0157 secs] [Times: user=0.05 sys=0.00, real=0.02 secs]"
)
FULL_GC = GC_LINE.replace("[GC (Allocation Failure)", "[Full GC (Ergonomics)")
OOM = "SEVERE: Servlet.service() threw exception java.lang.OutOfMemoryError: Java heap space"
SLOW = "# Query_time: 0.88  Lock_time: 0.00 Rows_sent: 1  Rows_examined: 10"


def kpis(rows: list[tuple[str, str, float, float]]) -> pl.DataFrame:
    """(component, kpi, seconds after T, value) as container rows."""
    return build_frame(
        "bronze_bank_metric_container",
        [
            {**container(T + timedelta(seconds=s), kpi), "cmdb_id": c, "value": v}
            for c, kpi, s, v in rows
        ],
    )


def lines(rows: list[tuple[str, str, float, str]]) -> pl.DataFrame:
    """(component, log_name, seconds after T, line) as log rows."""
    return build_frame(
        "bronze_bank_log_service",
        [
            {**log(T + timedelta(seconds=s), f"l{i}"), "cmdb_id": c, "log_name": n, "value": v}
            for i, (c, n, s, v) in enumerate(rows)
        ],
    )


def no_spans() -> pl.DataFrame:
    return build_frame("bronze_bank_trace_span", [])


def of_family(points: pl.DataFrame, family: Family) -> pl.DataFrame:
    return points.filter(pl.col("family") == family.value)


def at_minutes(frame: pl.DataFrame) -> list[float]:
    return [(t - T).total_seconds() / 60 for t in frame["at"]]


@pytest.mark.parametrize(
    ("kpi", "family"),
    [
        ("JVM-Runtime_7779_JVM_JVM_Uptime", "jvm_restart"),
        ("JVM-Operating System_7779_JVM_JVM_CPULoad", "jvm_cpu"),
        ("OSLinux-CPU_CPU_CPUCpuUtil", "cpu"),
        # Disk I/O is the one series the detector's rise watches; the others are not read.
        ("OSLinux-OSLinux_LOCALDISK_LOCALDISK-sdb_DSKReadWrite", "disk_io"),
        ("OSLinux-OSLinux_LOCALDISK_LOCALDISK-sda_DSKReadWrite", None),
        ("OSLinux-OSLinux_LOCALDISK_LOCALDISK-sdb_DSKPercentBusy", None),
        ("OSLinux-OSLinux_LOCALDISK_LOCALDISK-sdc_DSKReadWrite", None),
        ("OSLinux-CPU_CPU_CPUWio", None),  # not a CPU either
        # A Tomcat's requests: latency, errors and traffic, a symptom.
        ('Tomcat-Requests_7441-"http-nio-8003"_ErrorCountRequestInfo', "app_requests"),
        ('Tomcat-Requests_7441-"http-nio-8003"_MaxTimeRequestInfo', "app_requests"),
        ('Tomcat-Requests_7441-"http-nio-8003"_ProcessingTimeRequestInfo', "app_requests"),
        ('Tomcat-Requests_7441-"http-nio-8003"_RequestCountRequestInfo', "app_requests"),
        ("Tomcat-Sessions_7441--_SESSIONActiveCounter", "app_kpi"),
        ('Tomcat-Threads_7441-"http-nio-8003"_CurrentThreadsBusyThreadInfo', "app_kpi"),
        ('Tomcat-Threads_7441-"http-nio-8003"_MaxThreadsThreadInfo', None),
        ("Tomcat-MEMORY_7441-MEMORY_JVMUsedMemory", "heap"),
        ("OSLinux-OSLinux_FILESYSTEM_-tomcat_FSCapacity", "disk_space"),
        ("JVM-Memory_7778_JVM_Memory_HeapMemoryUsed", "heap"),
        ("JVM-Memory_7778_JVM_Memory_HeapMemoryMax", None),
        ("OSLinux-OSLinux_MEMORY_MEMORY_NoCacheMemPerc", "memory"),
        ("OSLinux-OSLinux_NETWORK_NETWORK_TCP-FIN-WAIT", "net_kpi"),
        ("Mysql-MySQL_3306_Innodb data written", "app_kpi"),
        ("redis-Redis_6379_(used_memory)", "memory"),
        ("redis-Redis_6379_(uptime_in_seconds)", None),
        ("OSLinux-ZABBIX_agent", None),
        ("something-else", None),
    ],
)
def test_kpi_family_is_the_first_needle_of_the_name_and_none_for_a_kpi_not_read(kpi, family):
    found = pl.DataFrame({"kpi_name": [kpi]}).select(kpi_family())

    assert found.item() == family


def test_families_split_the_errors_and_the_tomcat_requests_as_symptoms_from_the_causes():
    assert SYMPTOM_FAMILIES == {Family.LOG_ERRORS, Family.APP_REQUESTS}
    assert CAUSE_FAMILIES | SYMPTOM_FAMILIES == set(Family)
    assert not CAUSE_FAMILIES & SYMPTOM_FAMILIES
    read = {family for _needle, family in KPI_FAMILIES if family is not None}
    assert read - CAUSE_FAMILIES == {Family.APP_REQUESTS}


def test_the_disk_io_family_reads_the_series_of_the_detector_disk_io_rise():
    from explainer.families import DISK_IO_SUFFIX

    detector = tomllib.loads((REPO / "experiments/rule-levels-v4.toml").read_text())["detector"]
    suffixes = [rise["suffix"] for rise in detector["rise"] if rise["family"] == "disk_io"]

    assert suffixes == [DISK_IO_SUFFIX]
    assert (DISK_IO_SUFFIX, Family.DISK_IO) in KPI_FAMILIES


def test_container_points_read_a_counter_as_its_rate_and_other_series_as_they_are():
    rows = kpis(
        [
            ("Mysql01", "Mysql-MySQL_3306_Com_select", 0, 100.0),
            ("Mysql01", "Mysql-MySQL_3306_Com_select", 60, 160.0),
            ("Mysql01", "Mysql-MySQL_3306_Com_select", 120, 40.0),  # reset: rate 0
            ("Mysql01", "Mysql-MySQL_3306_Threads", 0, 7.0),
        ]
    )
    counters = pl.DataFrame({"component": ["Mysql01"], "series": ["Mysql-MySQL_3306_Com_select"]})

    found = container_points(rows, counters).sort("series", "at")

    assert found.select("series", "value").rows() == [
        ("Mysql-MySQL_3306_Com_select", 1.0),
        ("Mysql-MySQL_3306_Com_select", 0.0),
        ("Mysql-MySQL_3306_Threads", 7.0),
    ]


def test_container_points_keep_components_of_the_closed_list_finite_values_first_of_a_time():
    cpu = "OSLinux-CPU_CPU_CPUCpuUtil"
    rows = kpis(
        [
            ("Tomcat01", cpu, 0, 10.0),
            ("Tomcat01", "OSLinux-CPU_CPU_CPUUserTime", 0, 99.0),
            ("dockerA1", cpu, 0, 20.0),
            ("Tomcat02", cpu, 0, float("nan")),
        ]
    )

    found = container_points(rows, NO_COUNTERS)

    assert sorted(found.select("component", "value").rows()) == [
        ("Tomcat01", 10.0),
        ("Tomcat01", 99.0),
    ]


def test_container_points_read_an_uptime_as_unusual_when_it_drops_and_others_either_way():
    rows = kpis(
        [
            ("MG01", "JVM-Runtime_7779_JVM_JVM_Uptime", 0, 10.0),
            ("MG01", "OSLinux-CPU_CPU_CPUCpuUtil", 0, 10.0),
        ]
    )

    found = container_points(rows, NO_COUNTERS).sort("family")

    assert found.select("family", "direction").rows() == [("cpu", "both"), ("jvm_restart", "down")]


def test_counter_steps_count_the_steps_and_their_signs_per_series():
    rows = kpis(
        [
            ("Redis01", "redis-Redis_6379_(total_commands)", s, v)
            for s, v in ((0, 1.0), (60, 2.0), (120, 2.0), (180, 1.0), (180, 9.0))
        ]
    )

    found = counter_steps(rows)

    assert found.select("steps", "negative", "positive").row(0) == (3, 1, 1)


def access(apache: dict[str, int], tomcat: dict[str, int], second: float) -> list[tuple]:
    """Access-log lines in one minute: per Apache, `n` lines (502 for `apache02` from the 3rd
    on, 204 for the first of `apache01`); per Tomcat, `n` lines."""
    rows = []
    for component, count in apache.items():
        for i in range(count):
            line = APACHE_OK.replace(" 200 ", " 204 ") if i == 0 else APACHE_OK
            if component == "apache02" and i >= 2:
                line = APACHE_502
            rows.append((component, "apache_access_log", second, line))
    for component, count in tomcat.items():
        rows += [(component, "localhost_access_log", second, TOMCAT_OK)] * count
    return rows


def test_log_points_give_the_access_shares_from_min_lines_and_the_apache_non2xx_zero_filled():
    logs = lines(
        access({"apache01": 15, "apache02": 5}, {"Tomcat01": 19}, 10)
        + access({"apache01": 3}, {}, 70)
    )

    points = family_points(
        Telemetry(T, T + timedelta(minutes=2), kpis([]), no_spans(), logs), NO_COUNTERS
    )

    shares = of_family(points, Family.LOG_SHARE)
    # Minute 0: 20 Apache lines, a share each; 19 Tomcat lines, none. Minute 1: 3 lines, none.
    assert sorted(shares.select("component", "value").rows()) == [
        ("apache01", 0.75),
        ("apache02", 0.25),
    ]
    errors = of_family(points, Family.LOG_ERRORS).sort("at", "component")
    assert errors.select("component", "value").rows() == [
        ("apache01", 0.0),
        ("apache02", 3.0),
        ("apache01", 0.0),
        ("apache02", 0.0),
    ]
    assert at_minutes(errors) == [1, 1, 2, 2]


def test_log_points_give_the_tomcat_gc_heap_catalina_and_oom_lines_of_a_minute():
    logs = lines(
        [
            ("Tomcat02", "gc", 5, GC_LINE),
            ("Tomcat02", "gc", 6, FULL_GC),
            ("Tomcat02", "catalina", 7, OOM),
            ("Tomcat02", "localhost", 8, "INFO: started"),
        ]
    )

    points = family_points(
        Telemetry(T, T + timedelta(minutes=1), kpis([]), no_spans(), logs), NO_COUNTERS
    )

    tomcat02 = points.filter(pl.col("component") == "Tomcat02")
    assert dict(tomcat02.select("series", "value").iter_rows()) == {
        "gc_lines": 2.0,
        "full_gc": 1.0,
        "gc_heap_after_k": 941878.0,
        "oom_lines": 1.0,
        "severe_lines": 1.0,
        "catalina_lines": 2.0,
    }
    assert of_family(points, Family.OOM_LOG).height == 4  # every Tomcat, 0 where no line


def test_log_points_give_the_mysql_slow_and_error_lines_and_the_mean_query_time():
    logs = lines(
        [
            ("Mysql02", "slow", 5, SLOW),
            ("Mysql02", "slow", 6, SLOW.replace("0.88", "1.12")),
            ("Mysql02", "error", 7, "[ERROR] Too many connections"),
        ]
    )

    points = family_points(
        Telemetry(T, T + timedelta(minutes=1), kpis([]), no_spans(), logs), NO_COUNTERS
    )

    mysql02 = points.filter(pl.col("component") == "Mysql02")
    assert dict(mysql02.select("series", "value").iter_rows()) == {
        "slow_lines": 2.0,
        "error_lines": 1.0,
        "slow_query_time": pytest.approx(1.0),
    }


def telemetry_rows() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Twelve minutes of every kind of row the families read, a few each second-ish."""
    kpi_rows, log_rows, span_rows = [], [], []
    for second in range(0, 720, 7):
        kpi_rows += [
            ("Tomcat01", "OSLinux-CPU_CPU_CPUCpuUtil", second, float(second % 13)),
            ("Mysql01", "Mysql-MySQL_3306_Com_select", second, float(second * 3)),
        ]
        log_rows += access({"apache01": 12, "apache02": 9}, {"Tomcat01": 6, "Tomcat02": 15}, second)
        log_rows += [("Tomcat01", "gc", second, GC_LINE), ("Mysql01", "slow", second, SLOW)]
        for n in range(11):
            end = T + timedelta(seconds=second, milliseconds=n)
            client = {
                **span(end, f"c{second}-{n}", 150),
                "cmdb_id": "Tomcat01",
                "parent_id": f"{second}{n}0",
            }
            server = {
                **span(end, f"{second}{n}1", 100),
                "cmdb_id": "MG01",
                "parent_id": f"c{second}-{n}",
            }
            span_rows += [client, server]
    container = kpis(kpi_rows)
    logs = lines(log_rows)
    spans = build_frame("bronze_bank_trace_span", span_rows)
    return container, spans, logs


@pytest.mark.parametrize("cut_seconds", [300, 330.5, 359.999])
def test_family_points_up_to_an_instant_are_the_same_read_up_to_it_or_further(cut_seconds):
    container, spans, logs = telemetry_rows()
    counters = pl.DataFrame({"component": ["Mysql01"], "series": ["Mysql-MySQL_3306_Com_select"]})
    cut = T + timedelta(seconds=cut_seconds)
    upto = pl.col("available_time") <= instant(cut)

    full = family_points(Telemetry(T, T + timedelta(minutes=12), container, spans, logs), counters)
    read_to_cut = family_points(
        Telemetry(T, cut, container.filter(upto), spans.filter(upto), logs.filter(upto)), counters
    )

    assert read_to_cut.equals(full.filter(pl.col("at") <= instant(cut)))
    assert set(read_to_cut["family"]) >= {
        "cpu",
        "app_kpi",
        "trace_gap",
        "log_share",
        "log_errors",
        "gc_log",
        "heap",
        "mysql_log",
    }
    assert read_to_cut["at"].max() <= cut


def test_counter_steps_and_rates_keep_two_components_of_one_series_apart():
    series = "Mysql-MySQL_3306_Com_select"
    rows = kpis(
        [
            ("Mysql01", series, 0, 100.0),
            ("Mysql02", series, 30, 5000.0),
            ("Mysql01", series, 60, 160.0),
            ("Mysql02", series, 90, 5060.0),
        ]
    )
    counters = pl.DataFrame({"component": ["Mysql01", "Mysql02"], "series": [series, series]})

    steps = counter_steps(rows)
    rates = container_points(rows, counters).sort("component")

    assert steps.select("component", "steps", "negative", "positive").rows() == [
        ("Mysql01", 1, 0, 1),
        ("Mysql02", 1, 0, 1),
    ]
    assert rates.select("component", "value").rows() == [("Mysql01", 1.0), ("Mysql02", 1.0)]


def test_trace_points_give_the_tier_share_as_its_spans_over_the_tier_spans():
    # Through the tier counts of `ml.rule_features`: Tomcat01 holds 1 in 4 of the Tomcat spans
    # of the minute, the Tomcats without a span 0; from the minimum on, a share, below it none.
    from ml.rule_features import MIN_TIER_SPANS

    def spans(component: str, n: int) -> list[dict]:
        return [
            {
                **span(T + timedelta(seconds=10, milliseconds=100 * i), f"{component}-{i}"),
                "cmdb_id": component,
            }
            for i in range(n)
        ]

    tomcats = spans("Tomcat01", MIN_TIER_SPANS) + spans("Tomcat02", 3 * MIN_TIER_SPANS)
    few = spans("Tomcat01", 1) + spans("Tomcat02", MIN_TIER_SPANS - 2)
    exact = spans("Tomcat01", 1) + spans("Tomcat02", MIN_TIER_SPANS - 1)

    share = of_family(
        trace_points(build_frame("bronze_bank_trace_span", tomcats)), Family.TRACE_SHARE
    )
    none = of_family(trace_points(build_frame("bronze_bank_trace_span", few)), Family.TRACE_SHARE)

    assert sorted(share.select("component", "value").rows()) == [
        ("Tomcat01", 0.25),
        ("Tomcat02", 0.75),
        ("Tomcat03", 0.0),
        ("Tomcat04", 0.0),
    ]
    assert set(share.select("series", "direction").rows()) == {("tier_share", "down")}
    assert none.is_empty()
    at_min = of_family(
        trace_points(build_frame("bronze_bank_trace_span", exact)), Family.TRACE_SHARE
    )
    assert at_min.filter(pl.col("component") == "Tomcat01")["value"].to_list() == [
        1 / MIN_TIER_SPANS
    ]


def test_counter_steps_and_rates_keep_two_series_of_one_component_apart():
    select, insert = "Mysql-MySQL_3306_Com_select", "Mysql-MySQL_3306_Com_insert"
    rows = kpis(
        [
            ("Mysql01", select, 0, 100.0),
            ("Mysql01", insert, 30, 5000.0),
            ("Mysql01", select, 60, 160.0),
            ("Mysql01", insert, 90, 5060.0),
        ]
    )
    counters = pl.DataFrame({"component": ["Mysql01", "Mysql01"], "series": [select, insert]})

    steps = counter_steps(rows)
    rates = container_points(rows, counters).sort("series")

    assert steps.select("series", "steps", "negative", "positive").rows() == [
        (insert, 1, 0, 1),
        (select, 1, 0, 1),
    ]
    assert rates.select("series", "value").rows() == [(insert, 1.0), (select, 1.0)]


def test_family_points_count_no_log_minute_before_the_first_partition_read(tmp_path):
    # A trigger 20 minutes into the first day of the dataset: its hour of reference holds the
    # 20 minutes read, not 40 made-up quiet minutes of the day before.
    from replayer_bronze import write_bronze

    from explainer.telemetry import read_telemetry
    from storage.s3_client import S3Client

    s3 = S3Client.for_directory(tmp_path)
    first_bound = at(4, 0, 0)
    for signal in ("metric_container", "trace_span", "log_service"):
        write_bronze(s3, signal, D04, [])
    trigger = first_bound + timedelta(minutes=20)

    points = family_points(read_telemetry(s3, trigger - timedelta(hours=2), trigger), NO_COUNTERS)

    from explainer.families import MINUTE

    gc = points.filter((pl.col("component") == "Tomcat01") & (pl.col("series") == "gc_lines"))
    assert gc["at"].min() == first_bound + MINUTE
    assert gc.height == 20


def test_log_points_count_the_minute_of_a_start_that_is_not_on_a_whole_minute():
    from explainer.families import log_points

    logs = lines([("Tomcat01", "gc", 40, GC_LINE)])

    points = log_points(logs, T + timedelta(seconds=30), T + timedelta(minutes=3))

    gc = points.filter((pl.col("component") == "Tomcat01") & (pl.col("series") == "gc_lines"))
    assert [(at_minutes(gc)[i], v) for i, v in enumerate(gc["value"])] == [
        (1.0, 1.0),
        (2.0, 0.0),
        (3.0, 0.0),
    ]
