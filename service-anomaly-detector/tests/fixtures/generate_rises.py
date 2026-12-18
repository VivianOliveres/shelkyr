"""Write `rises.json`: the parity fixture of the rise rules (`rise.rs`).

The rules are those of `experiments/rule-levels-v4.toml` (`[[detector.rise]]`), read by
`ml.rule_features.rises_of`, the reader the explainer uses; the container points are synthetic,
of production shape (the bronze columns, event and available times in ms, in the stream's
order); the decisions are what `ml.rule_features.rise_decisions` computes from them, with the
rise of each. `rise.rs` reads the fixture and decides the same points
(`a_rise_decides_the_points_of_the_parity_fixture`);
`pipelines/tests/unit/test_rises_fixture.py` fails when the committed file differs from what
this writes. From the repository root:

    PYTHONPATH=pipelines/src uv run --project pipelines python \
        service-anomaly-detector/tests/fixtures/generate_rises.py

Times: 2021-03-04 from 10:00 UTC+8 (02:00 UTC). The points cover: a rise exactly at
`rise_min` and one just under; a low point exactly `within_minutes` before and one a
millisecond earlier; a drop; a held level after a step; two points at one time (the first
counts); two series of one component; a docker component; a KPI no rule reads. A non-finite
value is not a point on either side, but JSON cannot carry one: `test_ml_rule_features.py`
holds the Python side, `robust_z.rs` the Rust side. Floats compare within 1e-9, relative.
"""

import json
import tomllib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from ml.rule_features import rise_decisions, rises_of
from storage.datasets import build_frame

FIXTURE = Path(__file__).with_name("rises.json")
EXPERIMENT = Path(__file__).resolve().parents[3] / "experiments" / "rule-levels-v4.toml"
REGENERATE = (
    "PYTHONPATH=pipelines/src uv run --project pipelines python "
    "service-anomaly-detector/tests/fixtures/generate_rises.py"
)
START = datetime(2021, 3, 4, 2, 0, tzinfo=UTC)
FS = "OSLinux-OSLinux_FILESYSTEM_-tomcat_FSCapacity"
FS_HOME = "OSLinux-OSLinux_FILESYSTEM_-home_FSCapacity"
READ_WRITE = "OSLinux-OSLinux_LOCALDISK_LOCALDISK-sdb_DSKReadWrite"
CPU = "OSLinux-CPU_CPU_CPUCpuUtil"
# (component, KPI, seconds after START, value), in the stream's order.
POINTS: list[tuple[str, str, float, float]] = [
    ("Tomcat01", FS, 0, 50.0),
    ("Tomcat01", FS_HOME, 0, 10.0),
    ("Mysql02", READ_WRITE, 0, 1000.0),
    ("dockerA1", FS, 0, 20.0),
    ("Tomcat01", CPU, 0, 10.0),
    ("Tomcat01", FS, 60, 54.999),  # just under the rise
    ("Tomcat01", FS_HOME, 60, 15.0),  # exactly the rise
    ("Mysql02", READ_WRITE, 60, 51000.0),  # exactly the rise
    ("dockerA1", FS, 60, 26.0),
    ("Tomcat01", CPU, 60, 95.0),  # no rule reads it
    ("Tomcat01", FS, 120, 56.0),
    ("Tomcat01", FS, 120, 40.0),  # a second point at one time: ignored
    ("Tomcat01", FS, 180, 40.0),  # a drop
    ("Mysql02", READ_WRITE, 180, 900.0),
    ("Tomcat01", FS_HOME, 300, 15.0),  # held: the low point at 0 s is exactly 5 min before
    ("Tomcat01", FS_HOME, 300.001, 15.0),  # held: the low point is a millisecond too old
    ("Mysql02", READ_WRITE, 400, 60000.0),
]


def kpi_rows() -> list[dict[str, Any]]:
    rows = []
    for component, kpi, seconds, value in POINTS:
        moment = START + timedelta(seconds=seconds)
        rows.append(
            {
                "timestamp": int(moment.timestamp()),
                "cmdb_id": component,
                "kpi_name": kpi,
                "value": value,
                "event_time": moment,
                "available_time": moment,
            }
        )
    return rows


def records(frame: pl.DataFrame) -> list[dict[str, Any]]:
    """Rows as JSON objects, every instant in ms since the epoch with an `_ms` suffix."""
    times = [name for name, dtype in frame.schema.items() if isinstance(dtype, pl.Datetime)]
    renamed = frame.with_columns(pl.col(name).dt.epoch("ms") for name in times)
    return renamed.rename({name: f"{name}_ms" for name in times}).to_dicts()


def build() -> dict[str, Any]:
    rises = rises_of(tomllib.loads(EXPERIMENT.read_text(encoding="utf-8"))["detector"]["rise"])
    points = build_frame("bronze_bank_metric_container", kpi_rows())
    return {
        "about": (__doc__ or "").split("\n\n")[1].replace("\n", " "),
        "regenerate": REGENERATE,
        "relative_tolerance": 1e-9,
        "rises": [
            {
                "family": rise.family,
                "suffix": rise.suffix,
                "rise_min": rise.rise_min,
                "within_minutes": rise.within_minutes,
            }
            for rise in rises
        ],
        "container": records(points),
        "decisions": records(rise_decisions(points, rises).drop("rule")),
    }


def render() -> str:
    return json.dumps(build(), indent=1, sort_keys=False) + "\n"


if __name__ == "__main__":
    FIXTURE.write_text(render(), encoding="utf-8")
