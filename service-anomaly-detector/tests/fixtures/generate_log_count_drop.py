"""Write `log_count_drop.json`: the parity fixture of the log count drop (`log_count_drop.rs`).

The rule is that of `experiments/rule-levels-v4.toml` (`[detector.log_count_drop]` with its
gate), as written there and read by `ml.rule_features.LogCountDrop.of_table`, the reader the
explainer uses. The stream is synthetic, of production shape, described as runs that both
sides expand the same way: run `[kind, component, name, start_ms, step_ms, count]` is `count`
messages of `component` at `start_ms + i * step_ms` after `start_ms` of the fixture, kind
`line` (a line of log `name`), `server_span` (a span whose parent is a client span) or
`inner_span` (a span whose parent is numbered, not a server span); the messages are read in
the order of their times, runs in their order on a tie. The decisions are what
`ml.rule_features.log_count_decisions` computes from them, read from the first message to the
last: (minute judged, component). `log_count_drop.rs` reads the fixture and decides the same
minutes (`the_log_count_drop_decides_the_minutes_of_the_parity_fixture`);
`pipelines/tests/unit/test_log_count_drop_fixture.py` fails when the committed file differs
from what this writes. From the repository root:

    PYTHONPATH=pipelines/src uv run --project pipelines python \
        service-anomaly-detector/tests/fixtures/generate_log_count_drop.py

Times: 2021-03-04 from 10:00 UTC+8 (02:00 UTC), one minute after the other. The minutes cover:
a drop before `min_points` minutes of reference (no decision); a count exactly at `ratio`
times the median (decided) and one line above it (not); a drop in a minute whose gate lines
fall under its spans (held back); a drop in a minute without a gate line or span (judged);
spans of an inner call (not counted by the gate); a line exactly at the start of a minute;
the last minute, opened by the last message, never judged.
"""

import json
import tomllib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from ml.rule_features import LogCountDrop, log_count_decisions
from storage.datasets import build_frame

FIXTURE = Path(__file__).with_name("log_count_drop.json")
EXPERIMENT = Path(__file__).resolve().parents[3] / "experiments" / "rule-levels-v4.toml"
REGENERATE = (
    "PYTHONPATH=pipelines/src uv run --project pipelines python "
    "service-anomaly-detector/tests/fixtures/generate_log_count_drop.py"
)
START = datetime(2021, 3, 4, 2, 0, tzinfo=UTC)
MINUTE_MS = 60_000
APACHES = ("apache01", "apache02")
TOMCATS = ("Tomcat01", "Tomcat02", "Tomcat03", "Tomcat04")
ACCESS = "apache_access_log"
TOMCAT_ACCESS = "localhost_access_log"
BASELINE = {"apache01": 120, "apache02": 120, "gate_lines": 20, "spans": 20}
# The minutes that are not the baseline: the counts that change.
CHANGED: dict[int, dict[str, int]] = {
    3: {"apache02": 0},  # three minutes of reference: nothing decided
    34: {"apache01": 36, "apache02": 37},  # 0.3 * 120 = 36: decided; 37: not
    36: {"apache01": 10, "apache02": 10, "gate_lines": 2},  # gate stopped: held back
    38: {"apache01": 10, "gate_lines": 0, "spans": 0},  # no gate line nor span: judged
}
LAST_MINUTE = 42  # opened by the last message, not judged


def runs() -> list[list[Any]]:
    """The stream as runs, minute after minute, then the one line that opens the last."""
    found: list[list[Any]] = []
    for minute in range(LAST_MINUTE):
        counts = {**BASELINE, **CHANGED.get(minute, {})}
        at = minute * MINUTE_MS
        found += [
            ["line", "apache01", ACCESS, at, 100, counts["apache01"]],  # the first on the minute
            ["line", "apache02", ACCESS, at + 50, 100, counts["apache02"]],
            *(
                ["line", tomcat, TOMCAT_ACCESS, at + 20_000 + i, 100, counts["gate_lines"]]
                for i, tomcat in enumerate(TOMCATS)
            ),
            *(
                ["server_span", tomcat, "", at + 30_000 + i, 100, counts["spans"]]
                for i, tomcat in enumerate(TOMCATS)
            ),
            ["inner_span", "Tomcat01", "", at + 45_000, 100, 30],
        ]
    found.append(["line", "apache01", ACCESS, LAST_MINUTE * MINUTE_MS, 100, 1])
    return found


def messages() -> list[tuple[int, int, list[Any]]]:
    """(time in ms after START, run index, run) of each message, in the order read."""
    expanded = [
        (run[3] + i * run[4], index, run)
        for index, run in enumerate(runs())
        for i in range(run[5])
    ]
    return sorted(expanded, key=lambda message: (message[0], message[1]))


def frames() -> tuple[pl.DataFrame, pl.DataFrame, datetime, datetime]:
    """The log lines and the spans of the stream, and the times of its first and last."""
    logs, spans = [], []
    times = []
    for n, (offset, _index, (kind, component, name, *_)) in enumerate(messages()):
        moment = START + timedelta(milliseconds=offset)
        times.append(moment)
        if kind == "line":
            logs.append(
                {
                    "log_id": f"log-{n}",
                    "timestamp": int(moment.timestamp()),
                    "cmdb_id": component,
                    "log_name": name,
                    "value": 'IPAddress "POST /api HTTP/1.1" 200 64 "-" "Client"',
                    "event_time": moment,
                    "available_time": moment,
                }
            )
            continue
        parent = f"client-{n}" if kind == "server_span" else str(9_000_000 + n)
        spans.append(
            {
                "timestamp": int(moment.timestamp() * 1000) - 12,
                "cmdb_id": component,
                "parent_id": parent,
                "span_id": str(1_000_000 + n),
                "trace_id": "trace-1",
                "duration": 12,
                "event_time": moment - timedelta(milliseconds=12),
                "available_time": moment,
            }
        )
    log_frame = build_frame("bronze_bank_log_service", logs)
    span_frame = build_frame("bronze_bank_trace_span", spans)
    return log_frame, span_frame, times[0], times[-1]


def build() -> dict[str, Any]:
    table = tomllib.loads(EXPERIMENT.read_text(encoding="utf-8"))["detector"]["log_count_drop"]
    logs, spans, first, last = frames()
    decided = log_count_decisions(logs, spans, LogCountDrop.of_table(table), (first, last))
    minute = (pl.col("at") - pl.duration(minutes=1)).dt.strftime("%Y-%m-%dT%H:%M:%S.000Z")
    return {
        "about": (__doc__ or "").split("\n\n")[1].replace("\n", " "),
        "regenerate": REGENERATE,
        "log_count_drop": table,
        "start_ms": int(START.timestamp() * 1000),
        "runs": runs(),
        "decisions": decided.select(minute.alias("minute"), "component").to_dicts(),
    }


def render() -> str:
    return json.dumps(build(), indent=None, sort_keys=False, separators=(",", ":")) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(render(), encoding="utf-8")
