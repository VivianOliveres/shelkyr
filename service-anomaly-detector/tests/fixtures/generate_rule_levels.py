"""Write `rule_levels.json`: the parity fixture of the detector's rule table.

The Rust rules are built against it: synthetic container points and spans of production shape
(the bronze columns, with their event and available times in ms), the `normal_state` rows of
a `rule_level.v1` version, and what the Python reference computes from them: the readings of
each rule with their statistic, the decisions, and the per-minute calls and tier spans behind
the trace readings. Everything is computed by `ml.rule_features` and the rows by
`steps.fit_rule_levels.state_rows`, the code that fits the levels; nothing here restates a
rule. `pipelines/tests/unit/test_rule_levels_fixture.py` fails when the committed file differs
from what this writes. From the repository root:

    PYTHONPATH=pipelines/src uv run --project pipelines python \
        service-anomaly-detector/tests/fixtures/generate_rule_levels.py

Times: 2021-03-04 from 10:00 UTC+8 (02:00 UTC). The levels are invented, not fitted: the
fixture pins the readings and the decisions, not the fit. Floats compare within 1e-9,
relative: a mean of gaps may be summed in another order.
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
JVM_CPU = "JVM-Operating System_7779_JVM_JVM_CPULoad"
NOCACHE = "OSLinux-OSLinux_MEMORY_MEMORY_NoCacheMemPerc"
NONHEAP = "JVM-Memory_7778_JVM_Memory_NoHeapMemoryUsed"
# (rule, component, series, level): invented; Redis02's NOCACHE has none on purpose.
LEVELS = [
    ("cpu_high", "Tomcat01", CPU, 80.0),
    ("jvm_cpu_high", "MG01", JVM_CPU, 2.0),
    ("inbound_gap_high", "MG01", rf.INBOUND_GAP, 500.0),
    ("tier_share_low", "Tomcat03", rf.TIER_SHARE, 0.1),
    ("tier_share_low", "Tomcat04", rf.TIER_SHARE, 0.1),
    ("memory_rise", "Redis01", NOCACHE, 0.5),
    ("nonheap_rise", "IG01", NONHEAP, 100000.0),
]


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
        # rises: none, 0.25, 0.5 (equal), -0.25, 0.5 over minute 3 (5 minutes back, included),
        # none (nothing in [9, 14)); values exact in binary, so the equalities are
        (
            "Redis01",
            NOCACHE,
            [(0, 10.0), (1, 10.25), (2, 10.5), (3, 10.25), (8, 10.75), (14, 11.0)],
        ),
        ("Redis02", NOCACHE, [(0, 10.0), (1, 30.0)]),  # no level: decides nothing
        ("IG01", NONHEAP, [(0, 5.0e7), (1, 5.01e7), (2, 5.005e7)]),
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
    spans.call("Tomcat02", "MG02", (15, 5), 50)  # exactly the pairing apart: a call
    spans.call("Tomcat02", "MG02", (15 + 1 / 60_000, 5), 50)  # 1 ms more: none
    spans.roots("MG02", 0, 10)  # MG tier, minute 0: 10 + 10 server spans, a reading
    # Tomcat tier: (Tomcat01, 02, 03, 04) server spans of minutes 5 to 8; 19 in minute 6
    for minute, counts in [
        (5, (10, 5, 5, 0)),
        (6, (10, 4, 4, 1)),
        (7, (12, 4, 2, 2)),
        (8, (10, 5, 3, 2)),
    ]:
        for member, count in zip(rf.TIERS["Tomcat"], counts, strict=True):
            spans.roots(member, minute, count)
    return sorted(spans.rows, key=lambda row: row["available_time"])


def ms(moment: datetime) -> int:
    return int(moment.timestamp() * 1000)


def records(frame: pl.DataFrame) -> list[dict[str, Any]]:
    """Rows as JSON objects, every instant in ms since the epoch with an `_ms` suffix."""
    times = [name for name, dtype in frame.schema.items() if isinstance(dtype, pl.Datetime)]
    renamed = frame.with_columns(pl.col(name).dt.epoch("ms") for name in times)
    return renamed.rename({name: f"{name}_ms" for name in times}).to_dicts()


def build() -> dict[str, Any]:
    points = build_frame("bronze_bank_metric_container", kpi_rows())
    spans = build_frame("bronze_bank_trace_span", span_rows())
    readings = pl.concat([rf.kpi_readings(points), rf.trace_readings(spans)]).sort(
        "rule", "component", "series", "at"
    )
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
        },
        "rules": [{**asdict(rule), "types": list(rule.types)} for rule in rf.RULES],
        "normal_state": [
            {"component": c, "series": s, "payload_kind": kind, "payload": payload.obj}
            for _version, c, s, kind, payload in rows
        ],
        "container": records(points.sort("available_time", "cmdb_id", "kpi_name")),
        "spans": records(spans.sort("available_time", "span_id")),
        "inbound_calls": records(rf.inbound_calls(spans)),
        "tier_spans": records(rf.tier_spans(spans)),
        "readings": records(rf.statistics(readings)),
        "decisions": records(rf.decisions(readings, levels)),
    }


def render() -> str:
    return json.dumps(build(), indent=1, sort_keys=False) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(render(), encoding="utf-8")
