"""Write `rule_levels.json`: the parity fixture of the detector's rule table.

The Rust rules are built against it: synthetic container points, spans and log lines of
production shape (the bronze columns, with their event and available times in ms; a log line's
text is a placeholder), the `normal_state` rows of a `rule_level.v1` version, and what the
Python reference computes from them: the readings of each rule with their statistic, the
restarts, the decisions, the per-minute calls and tier spans behind the trace readings, and
the lines, readings and decisions of the log share drop. Everything is computed by
`ml.rule_features` and the rows by
`steps.fit_rule_levels.state_rows`, the code that fits the levels; nothing here restates a
rule. `pipelines/tests/unit/test_rule_levels_fixture.py` fails when the committed file differs
from what this writes. From the repository root:

    PYTHONPATH=pipelines/src uv run --project pipelines python \
        service-anomaly-detector/tests/fixtures/generate_rule_levels.py

Times: 2021-03-04 from 10:00 UTC+8 (02:00 UTC). The levels are invented, not fitted: the
fixture pins the readings and the decisions, not the fit (the two IG rows of `user_cpu_high`
hold one level, as a level fitted per type is written; the two rows of `tier_share_low`, a
rule whose level is static, are not read). The experiment's parameters are invented too:
`parameters.floors` (`[detector.rule_levels.floors]`), `parameters.static_levels`
(`[detector.rule_levels.static_levels]`), `parameters.restart_silence_minutes` and
`parameters.log_share_drop` (`[detector.log_share_drop]`). The rule table leaves out
`pooled_types`, a concern of the fit only. At one time, MG02's non-heap point comes before its
uptime point in the stream (`container` is in the stream's order) and its decision is still
silenced: the restart counts first. Floats compare within 1e-9, relative: a mean of gaps may
be summed in another order.
"""

import json
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from ml import rule_features as rf
from steps.fit_rule_levels import KIND, rule_quantile, state_rows
from storage.datasets import build_frame

FIXTURE = Path(__file__).with_name("rule_levels.json")
REGENERATE = (
    "PYTHONPATH=pipelines/src uv run --project pipelines python "
    "service-anomaly-detector/tests/fixtures/generate_rule_levels.py"
)
START = datetime(2021, 3, 4, 2, 0, tzinfo=UTC)
CPU = "OSLinux-CPU_CPU_CPUCpuUtil"
USER_CPU = "OSLinux-CPU_CPU_CPUUserTime"
JVM_CPU = "JVM-Operating System_7779_JVM_JVM_CPULoad"
NOCACHE = "OSLinux-OSLinux_MEMORY_MEMORY_NoCacheMemPerc"
NONHEAP = "JVM-Memory_7778_JVM_Memory_NoHeapMemoryUsed"
MG_JVM_CPU = "JVM-Operating System_7779_JVM_JVM_CPULoad"
MG_NONHEAP = "JVM-Memory_7779_JVM_Memory_NoHeapMemoryUsed"
MG_UPTIME = "JVM-Runtime_7779_JVM_JVM_Uptime"
# (rule, component, series, level): invented; Redis02's NOCACHE has none on purpose.
LEVELS = [
    ("cpu_high", "Tomcat01", CPU, 80.0),
    ("jvm_cpu_high", "MG01", JVM_CPU, 2.0),
    ("jvm_cpu_high", "MG02", MG_JVM_CPU, 2.0),
    ("inbound_gap_high", "MG01", rf.INBOUND_GAP, 450.0),  # under its floor
    # A static rule: rows of an older version, never read (with them Tomcat04 would decide).
    ("tier_share_low", "Tomcat03", rf.TIER_SHARE, 0.1),
    ("tier_share_low", "Tomcat04", rf.TIER_SHARE, 0.1),
    ("memory_rise", "Redis01", NOCACHE, 0.5),  # under its floor
    ("memory_rise", "Tomcat01", NOCACHE, 3.0),  # above its floor
    ("memory_rise", "MG01", NOCACHE, 1.0),
    ("memory_rise", "MG02", NOCACHE, 1.0),
    ("nonheap_rise", "IG01", NONHEAP, 100000.0),  # under its floor
    ("nonheap_rise", "MG02", MG_NONHEAP, 100000.0),
    ("user_cpu_high", "IG01", USER_CPU, 26.0),
    ("user_cpu_high", "IG02", USER_CPU, 26.0),
]
# The experiment's parameters, invented. memory_rise has a floor above one level and under the
# other; the inbound gap's and the non-heap rise's are above their levels.
SETTINGS = rf.RuleSettings(
    floors={"memory_rise": 2.0, "inbound_gap_high": 500.0, "nonheap_rise": 2.0e6},
    static_levels={"tier_share_low": 0.05},
    restart_silence_minutes=60,
)
LOG_SHARE = rf.LogShareDrop(
    family="network",
    log_name="apache_access_log",
    components=("apache01", "apache02"),
    min_lines=5,
    level=0.2,
    hold_readings=3,
    prior_minutes=6,
    prior_level=0.25,
    min_prior_readings=4,
)


def instant(minute: float) -> datetime:
    return START + timedelta(milliseconds=round(minute * 60_000))


def kpi_rows() -> list[dict[str, Any]]:
    """(component, kpi, minute, value) as bronze `metric_container` rows."""
    series = [
        # 3 readings at or above 80, a missing minute between them changes nothing
        (
            "Tomcat01",
            CPU,
            [(0, 50), (1, 80), (2, 80), (3, 79.9), (4, 80), (5, 85), (7, 90), (8, 81), (9, 70)],
        ),
        ("dockerA1", CPU, [(0, 99), (1, 99), (2, 99)]),  # not a type of the rules
        ("MG01", JVM_CPU, [(0, 1), (1, 2), (2, 2), (3, 2)]),  # equal to the level counts
        (
            "Tomcat01",
            "JVM-Operating System_7777_JVM_JVM_CPULoad",
            [(0, 9), (1, 9), (2, 9)],
        ),  # MG, IG only
        # level 0.5, floor 2. Rises: none, 1 (at or above the level, under the floor), 2 (the
        # floor), 1.5, 2 over minute 3 (5 minutes back, included), none (nothing in [9, 14));
        # values exact in binary, so the equalities are
        (
            "Redis01",
            NOCACHE,
            [(0, 10.0), (1, 11.0), (2, 12.0), (3, 11.5), (8, 13.5), (14, 20.0)],
        ),
        # level 3, above the floor 2. Rises: none, 2.5 (above the floor, under the level), 3
        ("Tomcat01", NOCACHE, [(0, 40.0), (1, 42.5), (2, 43.0)]),
        ("Redis02", NOCACHE, [(0, 10.0), (1, 30.0)]),  # no level: decides nothing
        # level 1e5 under the floor 2e6. Rises: none, 1e5 (the level), 2e6 - 1, 2e6 (the floor)
        ("IG01", NONHEAP, [(0, 5.0e7), (1, 5.01e7), (2, 51_999_999.0), (3, 5.2e7)]),
        # MG02 restarts at minute 3: its uptime falls (the first point is no restart)
        ("MG02", MG_UPTIME, [(0, 1000.0), (1, 1060.0), (3, 30.0), (4, 90.0)]),
        # Rises of 3 (above the floor 2): at 1, before the restart, decides; at 3, the time of
        # the restart, and at 33 are silenced; at 63, 60 minutes after it, decides
        (
            "MG02",
            NOCACHE,
            [(0, 10.0), (1, 13.0), (2, 10.0), (3, 13.0), (32, 10.0), (33, 13.0)]
            + [(62, 10.0), (63, 13.0)],
        ),
        # A non-heap rise of 3e6 at the time of the restart, before the uptime in the stream
        ("MG02", MG_NONHEAP, [(2, 1.0e8), (3, 1.03e8)]),
        ("MG02", MG_JVM_CPU, [(10, 3.0), (11, 3.0), (12, 3.0)]),  # not silent: decides at 12
        ("MG01", NOCACHE, [(4, 10.0), (5, 13.0)]),  # another component: decides at 5
        # user CPU on IG, level 26: 3 readings at or above it from minute 1, decided at 3
        ("IG01", USER_CPU, [(0, 25.0), (1, 26.0), (2, 26.5), (3, 27.0), (4, 25.5)]),
        ("IG02", USER_CPU, [(0, 26.0), (1, 25.75), (2, 26.0), (3, 26.0)]),  # never 3 in a row
        ("IG01", CPU, [(0, 99), (1, 99), (2, 99)]),  # total CPU is not read on IG
        ("Tomcat01", USER_CPU, [(0, 99), (1, 99), (2, 99)]),  # user CPU is read on IG only
    ]
    return [
        {
            "timestamp": int(instant(minute).timestamp()),
            "cmdb_id": component,
            "kpi_name": kpi,
            "value": float(value),
            "event_time": instant(minute),
            "available_time": instant(minute),
        }
        for component, kpi, points in series
        for minute, value in points
    ]


class Spans:
    """Spans of production shape: numeric ids for server spans, `c`-prefixed hex for clients."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []
        self.next_id = 1000

    def add(self, component: str, parent: str, span_id: str, end: float, duration: int) -> str:
        available = instant(end)
        event = available - timedelta(milliseconds=duration)
        self.rows.append(
            {
                "timestamp": int(event.timestamp() * 1000),
                "cmdb_id": component,
                "parent_id": parent,
                "span_id": span_id,
                "trace_id": f"t{len(self.rows):07x}",
                "duration": duration,
                "event_time": event,
                "available_time": available,
            }
        )
        return span_id

    def new_id(self) -> str:
        self.next_id += 1
        return str(self.next_id)

    def call(self, caller: str, callee: str, ends: tuple[float, float], gap: int) -> None:
        """A client span of `caller` ending at minute `ends[0]` and the server span of `callee`
        it parents ending at `ends[1]`, the client `gap` ms longer."""
        client = self.add(caller, self.new_id(), f"c{self.next_id:015x}", ends[0], 100 + gap)
        self.add(callee, client, self.new_id(), ends[1], 100)

    def roots(self, component: str, minute: float, count: int) -> None:
        for _ in range(count):
            span_id = self.new_id()
            self.add(component, span_id, span_id, minute + 0.5, 20)


def span_rows() -> list[dict[str, Any]]:
    spans = Spans()
    for n in range(10):  # minute 0: 10 calls, gap 600
        spans.call("Tomcat01", "MG01", (0.1 + n / 100, 0.1 + n / 100), 600)
    for n in range(9):  # minute 1: 9 calls of gap 500 ...
        spans.call("Tomcat01", "MG01", (1.1 + n / 100, 1.1 + n / 100), 500)
    spans.call("Tomcat01", "MG01", (0.99, 1.01), 500)  # ... and one in the minute of its later span
    for n in range(9):  # minute 2: 9 calls, no reading
        spans.call("Tomcat01", "MG01", (2.1 + n / 100, 2.1 + n / 100), 900)
    for n in range(9):  # minute 3: 9 calls and a call of MG01 to itself, gap 700
        spans.call("Tomcat01", "MG01", (3.1 + n / 100, 3.1 + n / 100), 700)
    spans.call("MG01", "MG01", (3.5, 3.5), 700)
    # Gap level 450, floor 500: 499.5 in minute 5 (between the two), then 500 three times
    for n in range(10):
        spans.call("Tomcat01", "MG01", (5.1 + n / 100, 5.1 + n / 100), 499 + n % 2)
    for minute in (6, 7, 8):
        for n in range(10):
            spans.call("Tomcat01", "MG01", (minute + 0.1 + n / 100, minute + 0.1 + n / 100), 500)
    spans.call("Tomcat02", "MG02", (15, 5), 50)  # exactly the pairing apart: a call
    spans.call("Tomcat02", "MG02", (15 + 1 / 60_000, 5), 50)  # 1 ms more: none
    spans.roots("MG02", 0, 10)  # MG tier, minute 0: 10 + 10 server spans, a reading
    # Tomcat tier: (Tomcat01, 02, 03, 04) server spans of minutes 5 to 12; 19 in minute 6.
    # Static level 0.05: Tomcat04 holds 0.05, 1/39, 0.05; Tomcat03 0.05, 2/39 (above), 0.05
    for minute, counts in [
        (5, (10, 5, 5, 0)),
        (6, (10, 4, 4, 1)),
        (7, (12, 4, 2, 2)),
        (8, (10, 5, 3, 2)),
        (10, (9, 9, 1, 1)),
        (11, (18, 18, 2, 1)),
        (12, (9, 9, 1, 1)),
    ]:
        for member, count in zip(rf.TIERS["Tomcat"], counts, strict=True):
            spans.roots(member, minute, count)
    return sorted(spans.rows, key=lambda row: row["available_time"])


# By minute: (apache01, apache02) access-log lines. Prior of 6 minutes, 4 readings at least.
LOG_LINES = (
    [(m, (3, 2)) for m in range(6)]  # apache02 at 0.4
    + [(6, (4, 1)), (7, (4, 1))]  # at the level 0.2
    + [(8, (3, 1))]  # 4 lines: under min_lines, no reading, the run goes on
    + [(9, (5, 0))]  # apache02 silent: 0; decides at the end of 9, 10 and 11
    + [(10, (4, 1))]
    + [(m, (5, 0)) for m in range(11, 15)]  # from 12, the prior falls under 0.25
    + [(m, (3, 2)) for m in range(26, 29)]  # 3 readings of 0.4 after 11 silent minutes
    + [(m, (4, 1)) for m in range(29, 33)]  # the prior of 29 holds 3: decides at 32 only
)


def log_rows() -> list[dict[str, Any]]:
    """Access-log lines of `LOG_LINES`, the n-th of a minute available at its 10 n + 0.1th
    second, 200 ms after its event (the first: its event is in the minute before), and two
    lines that do not count: another log of an Apache, the access log of another component."""
    lines = [
        (component, LOG_SHARE.log_name, minute + (10 * n + 0.1) / 60)
        for minute, pair in LOG_LINES
        for component, count in zip(LOG_SHARE.components, pair, strict=True)
        for n in range(count)
    ]
    lines += [("apache02", "apache_error_log", 9.5), ("Tomcat01", LOG_SHARE.log_name, 9.5)]
    rows = []
    for n, (component, log_name, minute) in enumerate(lines):
        available = instant(minute)
        event = available - timedelta(milliseconds=200)
        rows.append(
            {
                "log_id": f"log{n:05d}",
                "timestamp": int(event.timestamp()),
                "cmdb_id": component,
                "log_name": log_name,
                "value": "synthetic line",
                "event_time": event,
                "available_time": available,
            }
        )
    return rows


def ms(moment: datetime) -> int:
    return int(moment.timestamp() * 1000)


def records(frame: pl.DataFrame) -> list[dict[str, Any]]:
    """Rows as JSON objects, every instant in ms since the epoch with an `_ms` suffix."""
    times = [name for name, dtype in frame.schema.items() if isinstance(dtype, pl.Datetime)]
    renamed = frame.with_columns(pl.col(name).dt.epoch("ms") for name in times)
    return renamed.rename({name: f"{name}_ms" for name in times}).to_dicts()


def _without_pooled(rule: dict[str, Any]) -> dict[str, Any]:
    """A rule as the service holds it: one level per series, whatever the fit pooled."""
    return {key: value for key, value in rule.items() if key != "pooled_types"}


def build() -> dict[str, Any]:
    points = build_frame("bronze_bank_metric_container", kpi_rows())
    spans = build_frame("bronze_bank_trace_span", span_rows())
    logs = build_frame("bronze_bank_log_service", log_rows())
    readings = pl.concat([rf.kpi_readings(points), rf.trace_readings(spans)]).sort(
        "rule", "component", "series", "at"
    )
    restarts = rf.restarts(points)
    shares = rf.log_share_readings(logs, LOG_SHARE)
    levels = pl.DataFrame(
        [(*row, rule_quantile(row[0], 0.999), 2880) for row in LEVELS],
        schema={
            "rule": pl.String,
            "component": pl.String,
            "series": pl.String,
            "level": pl.Float64,
            "quantile": pl.Float64,
            "points": pl.UInt32,
        },
        orient="row",
    )
    rows = state_rows("rule-levels-fixture", levels)
    return {
        "about": __doc__.split("\n\n")[1].replace("\n", " "),
        "regenerate": REGENERATE,
        "kind": KIND,
        "parameters": {
            "readings": rf.READINGS,
            "rise_within_minutes": rf.RISE_WITHIN_MINUTES,
            "min_calls": rf.MIN_CALLS,
            "pairing_minutes": rf.PAIRING_MINUTES,
            "min_tier_spans": rf.MIN_TIER_SPANS,
            "tiers": {tier: list(members) for tier, members in rf.TIERS.items()},
            "relative_tolerance": 1e-9,
            "floors": dict(SETTINGS.floors),
            "static_levels": dict(SETTINGS.static_levels),
            "restart_silence_minutes": SETTINGS.restart_silence_minutes,
            "log_share_drop": {**asdict(LOG_SHARE), "components": list(LOG_SHARE.components)},
        },
        "rules": [
            {**_without_pooled(asdict(rule)), "types": list(rule.types)} for rule in rf.RULES
        ],
        "restart_series": rf.RESTART_SERIES,
        "normal_state": [
            {"component": c, "series": s, "payload_kind": kind, "payload": payload.obj}
            for _version, c, s, kind, payload in rows
        ],
        "container": records(points.sort("available_time", "cmdb_id", "kpi_name")),
        "spans": records(spans.sort("available_time", "span_id")),
        "logs": records(logs.sort("available_time", "log_id")),
        "inbound_calls": records(rf.inbound_calls(spans)),
        "tier_spans": records(rf.tier_spans(spans)),
        "readings": records(rf.statistics(readings)),
        "restarts": records(restarts),
        "decisions": records(rf.decisions(readings, levels, SETTINGS, restarts)),
        "log_share_lines": records(rf.log_share_lines(logs, LOG_SHARE)),
        "log_share_readings": records(shares),
        "log_share_decisions": records(rf.log_share_decisions(shares, LOG_SHARE)),
    }


def render() -> str:
    return json.dumps(build(), indent=1, sort_keys=False) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(render(), encoding="utf-8")
