"""A rules explainer that reads nothing and answers at a fixed time before the trigger: what a
result table and its tags show for a version that estimates the onset (`explainer.rules`)."""

import tomllib
from datetime import datetime, timedelta

import polars as pl
from replayer_bronze import D04, REPO

from explainer.calibration import Calibration
from explainer.families import COUNTERS_SCHEMA
from explainer.rules import V3, DetectorEvidence, RulesExplainer, Version, rule_levels
from ml.rule_features import DetectorRules
from scoring.root_cause import Candidate


class Fixed(RulesExplainer):
    def explain(self, trigger_time: datetime, read_until: datetime) -> tuple[Candidate, ...]:
        return (Candidate("Tomcat01", "high CPU usage", trigger_time - timedelta(minutes=2)),)


def onset_explainer(version: Version = V3) -> RulesExplainer:
    """A rules explainer of `version` that answers Tomcat01, high CPU usage two minutes before
    the trigger, without reading anything."""
    text = (REPO / "experiments" / "rule-levels-v4.toml").read_text(encoding="utf-8")
    rules = DetectorRules.of_section(tomllib.loads(text)["detector"])
    detector = DetectorEvidence(
        "rule-levels-v4", "0123456789abcdef", rules, rule_levels([]), (D04,), timedelta(minutes=15)
    )
    calibration = Calibration("cal-v1", (D04,), {}, pl.DataFrame(schema=COUNTERS_SCHEMA))
    return Fixed(None, calibration, detector, version=version)  # type: ignore[arg-type]
