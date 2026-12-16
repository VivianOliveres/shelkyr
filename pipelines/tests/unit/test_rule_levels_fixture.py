"""The parity fixture of the detector's rule table
(`service-anomaly-detector/tests/fixtures/rule_levels.json`) is what its generator writes
from `ml.rule_features` today: a change of a rule's reading or decision fails here until the
fixture is regenerated, and the Rust parity test then holds the service to it."""

import importlib.util
import json

from replayer_bronze import REPO

FIXTURES = REPO / "service-anomaly-detector" / "tests" / "fixtures"


def generator():
    spec = importlib.util.spec_from_file_location(
        "generate_rule_levels", FIXTURES / "generate_rule_levels.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_rule_levels_fixture_is_what_the_generator_writes_from_the_rules_today():
    module = generator()

    committed = (FIXTURES / "rule_levels.json").read_text(encoding="utf-8")

    assert committed == module.render(), f"Regenerate the fixture: {module.REGENERATE}"


def test_rule_levels_fixture_decides_with_every_rule_and_reads_trace_minutes_that_are_skipped():
    fixture = json.loads((FIXTURES / "rule_levels.json").read_text(encoding="utf-8"))

    # Every rule decides at least once, and the skipped minutes are in the inputs: a call
    # count under min_calls, a tier under min_tier_spans.
    assert {row["rule"] for row in fixture["decisions"]} == {
        rule["name"] for rule in fixture["rules"]
    }
    parameters = fixture["parameters"]
    assert any(row["calls"] < parameters["min_calls"] for row in fixture["inbound_calls"])
    assert any(row["tier_spans"] < parameters["min_tier_spans"] for row in fixture["tier_spans"])
    assert {row["payload_kind"] for row in fixture["normal_state"]} == {"rule_level.v1"}
