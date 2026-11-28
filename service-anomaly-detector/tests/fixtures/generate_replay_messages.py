"""Write `replay_messages.json`: messages encoded by the replayer's own encoder.

The Rust decoder is tested against these bytes, so the fixture is the producer's output,
never a hand-made copy. It records the SHA-256 of the files that define the bytes; the Rust
test fails when one of them changes until the fixture is regenerated, from the repository
root:

    PYTHONPATH=pipelines/src uv run --project pipelines python \
        service-anomaly-detector/tests/fixtures/generate_replay_messages.py

Values are synthetic, in the shape bronze gives them: one message of each kind of the
payload union, the times of one five-minute window.
"""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from replayer import contract
from replayer.experiment import Experiment, canonical_json
from replayer.window import ReplayWindow

FIXTURE = Path(__file__).with_name("replay_messages.json")
REPOSITORY = Path(__file__).resolve().parents[3]
# The files whose content defines the bytes: the schema, and the encoder that frames it.
SOURCES = ("pipelines/src/replayer/replay_message.avsc", "pipelines/src/replayer/contract.py")
REGENERATE = (
    "PYTHONPATH=pipelines/src uv run --project pipelines python "
    "service-anomaly-detector/tests/fixtures/generate_replay_messages.py"
)
SCHEMA_ID = 7
WINDOW = ReplayWindow(
    datetime(2021, 3, 4, 2, 0, tzinfo=UTC), datetime(2021, 3, 4, 2, 5, tzinfo=UTC)
)
START_MS = WINDOW.start_ms
SECOND_MS = 1000


def _experiment() -> Experiment:
    config = {"name": "fixture", "detector": {"algorithm": "skeleton"}}
    config_json = canonical_json(config)
    digest = hashlib.sha256(config_json.encode()).hexdigest()
    return Experiment("fixture", config, config_json, digest[:16])


def _rows() -> list[tuple[str, contract.Row]]:
    """(name, row) per signal; a row is (available ms, event ms, signal, columns)."""
    minute_s = START_MS // SECOND_MS
    return [
        (
            "metric_app",
            (
                START_MS + 60 * SECOND_MS,
                START_MS,
                "metric_app",
                (minute_s, 99.5, 100.0, 412, 23.25, "ServiceTest3"),
            ),
        ),
        (
            "metric_container",
            (
                START_MS + 1 * SECOND_MS,
                START_MS + 1 * SECOND_MS,
                "metric_container",
                (minute_s + 1, "Tomcat01", "OSLinux-CPU_CPU_CPUCpuUtil", 37.5),
            ),
        ),
        (
            "log_service",
            (
                START_MS + 2 * SECOND_MS,
                START_MS + 2 * SECOND_MS,
                "log_service",
                (
                    "8c7f0aa1d2",
                    minute_s + 2,
                    "Tomcat02",
                    "localhost_access_log",
                    '172.20.1.1 - - "GET /bank/transfer HTTP/1.1" 200 1294 – réponse',
                ),
            ),
        ),
        (
            "trace_span",
            (
                START_MS + 3 * SECOND_MS + 250,
                START_MS + 3 * SECOND_MS,
                "trace_span",
                (
                    START_MS + 3 * SECOND_MS,
                    "IG01",
                    "f2c1b0e7a9d84c3b",
                    "1a2b3c4d5e6f7081",
                    "9e8d7c6b5a493827",
                    250,
                ),
            ),
        ),
    ]


def _messages() -> list[tuple[str, dict]]:
    experiment = _experiment()
    ids = (experiment.experiment_id, "4f9c2a7e1b3d4c5e8f6a7b8c9d0e1f2a")
    rows = _rows()
    counts = {signal: 0 for signal in contract.SIGNALS}
    for _, row in rows:
        counts[row[2]] += 1
    return [
        ("replay_start", contract.start_message(ids, experiment, WINDOW)),
        *[(name, contract.signal_message(ids, row)) for name, row in rows],
        ("replay_end", contract.end_message(ids, WINDOW, counts)),
    ]


def _sha256(relative: str) -> str:
    return hashlib.sha256((REPOSITORY / relative).read_bytes()).hexdigest()


def build() -> dict:
    entries = []
    for name, message in _messages():
        value = contract.encode(SCHEMA_ID, message)
        schema_id, decoded = contract.decode(value)
        entries.append(
            {"name": name, "value_hex": value.hex(), "schema_id": schema_id, "decoded": decoded}
        )
    return {
        "regenerate": REGENERATE,
        "sources_sha256": {relative: _sha256(relative) for relative in SOURCES},
        "messages": entries,
    }


if __name__ == "__main__":
    FIXTURE.write_text(json.dumps(build(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
