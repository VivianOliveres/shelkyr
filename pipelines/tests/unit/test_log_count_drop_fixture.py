"""The parity fixture of the log count drop
(`service-anomaly-detector/tests/fixtures/log_count_drop.json`) is what its generator writes
from `ml.rule_features` and `experiments/rule-levels-v4.toml` today: a change of the Python
form, or of the experiment's table, fails here until the fixture is regenerated, and
`log_count_drop.rs` then holds the service to it."""

import importlib.util
import json

from replayer_bronze import REPO

FIXTURES = REPO / "service-anomaly-detector" / "tests" / "fixtures"


def generator():
    path = FIXTURES / "generate_log_count_drop.py"
    spec = importlib.util.spec_from_file_location("generate_log_count_drop", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_log_count_drop_fixture_is_what_the_generator_writes_from_the_rule_today():
    module = generator()

    committed = (FIXTURES / "log_count_drop.json").read_text(encoding="utf-8")

    assert committed == module.render(), f"Regenerate the fixture: {module.REGENERATE}"


def test_log_count_drop_fixture_decides_and_holds_minutes_that_do_not():
    fixture = json.loads((FIXTURES / "log_count_drop.json").read_text(encoding="utf-8"))

    decided = {row["minute"] for row in fixture["decisions"]}
    # Decided at the ratio and without a gate line; held back by the gate; too early; one
    # line above the ratio.
    assert decided == {"2021-03-04T02:34:00.000Z", "2021-03-04T02:38:00.000Z"}
    assert {row["component"] for row in fixture["decisions"]} == {"apache01"}
    assert "gate" in fixture["log_count_drop"]
