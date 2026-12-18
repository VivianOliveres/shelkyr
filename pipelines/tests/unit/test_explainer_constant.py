"""The constant explainer (`explainer.constant`, `rca-evaluation` rule 11): the most frequent
component and reason of the train days' labels, at the trigger time, one candidate."""

from datetime import timedelta

import pytest
from replayer_bronze import at

from explainer.constant import NAME, ConstantExplainer, fit_constant_explainer
from scoring.day_roles import TRAIN_DAYS, TrainDaysOnlyError
from scoring.detection import Incident
from scoring.root_cause import Candidate


def incidents(*labels: tuple[str, str], day: int = 4) -> list[Incident]:
    return [
        Incident(at(day, 1) + timedelta(hours=n), component, reason)
        for n, (component, reason) in enumerate(labels)
    ]


def test_fit_takes_the_most_frequent_component_and_the_most_frequent_reason_apart():
    labels = incidents(
        ("Tomcat01", "network latency"),
        ("Tomcat01", "high CPU usage"),
        ("Mysql01", "high CPU usage"),
        ("Redis01", "high CPU usage"),
    )

    fitted = fit_constant_explainer(labels, TRAIN_DAYS)

    assert (fitted.component, fitted.reason) == ("Tomcat01", "high CPU usage")
    assert fitted.incidents == 4
    assert fitted.fitted_on == TRAIN_DAYS


def test_fit_breaks_a_tie_by_the_first_name_in_sorted_order():
    labels = incidents(("Tomcat02", "network latency"), ("IG01", "high CPU usage"))

    fitted = fit_constant_explainer(labels, TRAIN_DAYS)

    assert (fitted.component, fitted.reason) == ("IG01", "high CPU usage")


def test_fit_on_a_tuning_day_given_with_its_incidents_raises_naming_the_day():
    tuning = incidents(("Tomcat01", "high CPU usage"), day=9)

    with pytest.raises(TrainDaysOnlyError, match=r"2021-03-09 \(tuning\): not a train day"):
        fit_constant_explainer(tuning, [*TRAIN_DAYS, tuning[0].t0.date()])


def test_fit_with_an_incident_off_the_days_given_raises_naming_it():
    with pytest.raises(TrainDaysOnlyError, match=r"2021-03-09.*not on the days fitted on"):
        fit_constant_explainer(incidents(("Tomcat01", "high CPU usage"), day=9), TRAIN_DAYS[:1])


def test_fit_with_no_incident_raises():
    with pytest.raises(ValueError, match="No incident"):
        fit_constant_explainer([], TRAIN_DAYS)


def test_explain_names_its_constant_at_the_trigger_time_whatever_it_may_read():
    explainer = ConstantExplainer("Tomcat01", "high CPU usage", TRAIN_DAYS, 43)

    candidates = explainer.explain(at(9, 10), at(9, 10, 3))

    assert candidates == (Candidate("Tomcat01", "high CPU usage", at(9, 10)),)


def test_params_name_the_constant_the_days_and_the_incidents_fitted_on():
    explainer = ConstantExplainer("Tomcat01", "high CPU usage", TRAIN_DAYS[:2], 16)

    assert explainer.params() == {
        "explainer.name": NAME,
        "explainer.component": "Tomcat01",
        "explainer.reason": "high CPU usage",
        "explainer.fitted_on_days": "2021-03-04,2021-03-05",
        "explainer.fitted_on_incidents": 16,
        "explainer.reads_telemetry": False,
    }
