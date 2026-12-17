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


def test_rule_levels_fixture_pins_a_floor_above_a_level_and_under_another():
    fixture = json.loads((FIXTURES / "rule_levels.json").read_text(encoding="utf-8"))
    floors = fixture["parameters"]["floors"]
    levels = {
        (row["component"], row["series"]): row["payload"]["level"]
        for row in fixture["normal_state"]
    }
    decided = {(row["component"], row["series"], row["at_ms"]) for row in fixture["decisions"]}
    cases = set()
    for reading in fixture["readings"]:
        key = (reading["component"], reading["series"])
        floor, level, statistic = floors.get(reading["rule"]), levels.get(key), reading["statistic"]
        if floor is None or level is None or statistic is None:
            continue
        is_decided = (*key, reading["at_ms"]) in decided
        assert is_decided == (statistic >= max(level, floor)), reading
        if level < floor:
            cases.add("between level and floor" if level <= statistic < floor else "")
            cases.add("at the floor" if statistic == floor else "")
        else:
            cases.add("between floor and level" if floor <= statistic < level else "")

    assert {"between level and floor", "at the floor", "between floor and level"} <= cases
