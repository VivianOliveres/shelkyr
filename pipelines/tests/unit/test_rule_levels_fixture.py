"""The parity fixture of the detector's rule table
(`service-anomaly-detector/tests/fixtures/rule_levels.json`) is what its generator writes
from `ml.rule_features` today: a change of a rule's reading or decision fails here until the
fixture is regenerated, and the Rust parity test then holds the service to it."""

import importlib.util
import json
from typing import Any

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


def fixture() -> dict[str, Any]:
    return json.loads((FIXTURES / "rule_levels.json").read_text(encoding="utf-8"))


MINUTE_MS = 60_000


def silenced_keys(fixture: dict[str, Any]) -> set[tuple[str, str, int]]:
    """The readings of a rule silent after a restart within the silence of one of their
    component's restarts, at or after it."""
    silence = fixture["parameters"]["restart_silence_minutes"] * MINUTE_MS
    silent = {rule["name"] for rule in fixture["rules"] if rule["silent_after_restart"]}
    return {
        (reading["component"], reading["series"], reading["at_ms"])
        for reading in fixture["readings"]
        for restart in fixture["restarts"]
        if reading["rule"] in silent
        and reading["component"] == restart["component"]
        and 0 <= reading["at_ms"] - restart["at_ms"] < silence
    }


def test_rule_levels_fixture_pins_a_floor_above_a_level_and_under_another():
    fixture = json.loads((FIXTURES / "rule_levels.json").read_text(encoding="utf-8"))
    floors = fixture["parameters"]["floors"]
    levels = {
        (row["component"], row["series"]): row["payload"]["level"]
        for row in fixture["normal_state"]
    }
    decided = {(row["component"], row["series"], row["at_ms"]) for row in fixture["decisions"]}
    rises = {rule["name"] for rule in fixture["rules"] if rule["statistic"] == "rise"}
    silenced = silenced_keys(fixture)
    cases = set()
    for reading in fixture["readings"]:
        key = (reading["component"], reading["series"])
        floor, level, statistic = floors.get(reading["rule"]), levels.get(key), reading["statistic"]
        if reading["rule"] not in rises or floor is None or level is None or statistic is None:
            continue
        if (*key, reading["at_ms"]) in silenced:
            continue
        is_decided = (*key, reading["at_ms"]) in decided
        assert is_decided == (statistic >= max(level, floor)), reading
        if level < floor:
            cases.add("between level and floor" if level <= statistic < floor else "")
            cases.add("at the floor" if statistic == floor else "")
        else:
            cases.add("between floor and level" if floor <= statistic < level else "")

    assert {"between level and floor", "at the floor", "between floor and level"} <= cases


def test_rule_levels_fixture_pins_the_floor_of_a_value_rule_between_level_and_floor():
    fixture_ = fixture()
    floors = fixture_["parameters"]["floors"]
    levels = {
        (r["component"], r["series"]): r["payload"]["level"] for r in fixture_["normal_state"]
    }
    gaps = [r for r in fixture_["readings"] if r["rule"] == "inbound_gap_high"]
    decided = {r["at_ms"] for r in fixture_["decisions"] if r["rule"] == "inbound_gap_high"}
    floor = floors["inbound_gap_high"]

    level = levels[(gaps[0]["component"], gaps[0]["series"])]
    between = [r["at_ms"] for r in gaps if level <= r["value"] < floor]
    at_floor = [r["at_ms"] for r in gaps if r["value"] == floor]
    assert level < floor
    assert between and at_floor
    # The reading between the level and the floor breaks the hold of the next ones.
    assert not any(between[0] <= at < between[0] + 3 * MINUTE_MS for at in decided)
    assert at_floor[-1] in decided


def test_rule_levels_fixture_pins_a_static_level_at_and_just_above_and_an_unread_row():
    fixture_ = fixture()
    static = fixture_["parameters"]["static_levels"]
    rules = {rule["name"]: rule for rule in fixture_["rules"]}
    assert static and all(not rules[name]["fitted"] for name in static)
    shares = [r for r in fixture_["readings"] if r["rule"] in static]
    level = static[shares[0]["rule"]]
    decided = {(r["component"], r["at_ms"]) for r in fixture_["decisions"] if r["rule"] in static}
    rows = [r for r in fixture_["normal_state"] if r["payload"]["rule"] in static]

    assert any(r["value"] == level and (r["component"], r["at_ms"]) in decided for r in shares)
    assert any(level < r["value"] < 2 * level for r in shares)
    # A row of the static rule whose level, were it read, would make its series decide.
    assert any(
        r["payload"]["level"] > level and r["component"] not in {c for c, _ in decided}
        for r in rows
    )


def test_rule_levels_fixture_pins_the_restart_silence_from_its_time_to_its_end():
    fixture_ = fixture()
    silence = fixture_["parameters"]["restart_silence_minutes"] * MINUTE_MS
    restart = fixture_["restarts"][0]
    decided = {(r["component"], r["series"], r["at_ms"]) for r in fixture_["decisions"]}
    silenced = silenced_keys(fixture_)
    offsets = {key[2] - restart["at_ms"] for key in silenced if key[0] == restart["component"]}

    assert silenced and not silenced & decided
    assert 0 in offsets and any(0 < offset < silence for offset in offsets)
    # A decision of the component 60 minutes after the restart, and one before it.
    assert any(
        at - restart["at_ms"] == silence for c, _, at in decided if c == restart["component"]
    )
    assert any(at < restart["at_ms"] for c, _, at in decided if c == restart["component"])
    # At the restart's time, a silenced point comes before the uptime point in the stream.
    same_time = [r for r in fixture_["container"] if r["available_time_ms"] == restart["at_ms"]]
    names = [(r["cmdb_id"], r["kpi_name"]) for r in same_time]
    uptime = names.index((restart["component"], restart["series"]))
    assert any((c, s, restart["at_ms"]) in silenced for c, s in names[:uptime])


def test_rule_levels_fixture_pins_the_log_share_drop_cases():
    fixture_ = fixture()
    drop = fixture_["parameters"]["log_share_drop"]
    lines = fixture_["log_share_lines"]
    readings = fixture_["log_share_readings"]
    decided = {(r["component"], r["at_ms"]) for r in fixture_["log_share_decisions"]}

    # A minute under min_lines, a component silent in a minute that counts.
    assert any(r["total_lines"] < drop["min_lines"] for r in lines)
    assert any(r["lines"] == 0 and r["total_lines"] >= drop["min_lines"] for r in lines)
    assert any(r["value"] == 0 and (r["component"], r["at_ms"]) in decided for r in readings)
    # A reading at the level that decides; readings at or under it that do not (the prior).
    at_level = [r for r in readings if r["value"] == drop["level"]]
    assert any((r["component"], r["at_ms"]) in decided for r in at_level)
    low = [r for r in readings if r["value"] <= drop["level"]]
    undecided = [r for r in low if (r["component"], r["at_ms"]) not in decided]
    assert len(undecided) > 2 * drop["hold_readings"]
