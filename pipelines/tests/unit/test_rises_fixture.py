"""The parity fixture of the rise rules (`service-anomaly-detector/tests/fixtures/rises.json`)
is what its generator writes from `ml.rule_features` and `experiments/rule-levels-v4.toml`
today: a change of the Python rise, or of the experiment's rises, fails here until the fixture
is regenerated, and `rise.rs` then holds the service to it."""

import importlib.util
import json

from replayer_bronze import REPO

FIXTURES = REPO / "service-anomaly-detector" / "tests" / "fixtures"


def generator():
    spec = importlib.util.spec_from_file_location("generate_rises", FIXTURES / "generate_rises.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_rises_fixture_is_what_the_generator_writes_from_the_rises_today():
    module = generator()

    committed = (FIXTURES / "rises.json").read_text(encoding="utf-8")

    assert committed == module.render(), f"Regenerate the fixture: {module.REGENERATE}"


def test_rises_fixture_decides_with_both_rules_and_holds_points_that_do_not_decide():
    fixture = json.loads((FIXTURES / "rises.json").read_text(encoding="utf-8"))

    families = {rise["family"] for rise in fixture["rises"]}
    assert {row["family"] for row in fixture["decisions"]} == families == {"disk_space", "disk_io"}
    assert len(fixture["container"]) > 2 * len(fixture["decisions"])
