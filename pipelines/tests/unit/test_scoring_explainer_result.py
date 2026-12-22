"""The explainer's result on a supplied trigger (`just score-explainer`): its arguments, the
eval guard, the constant fitted on the train days only, the incidents scored per scenario,
the table and what is logged."""

import dataclasses
import logging
import threading
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import pytest
from fixed_llm import RIGHT, fixed_llm
from llm_server_fake import MODEL, fake_server
from mlflow_fake import FakeMlflow
from normal_state_db import Forbidden
from onset_explainer import onset_explainer
from replayer_bronze import at
from scoring_labels import label, write_labels

import scoring.explainer_result as cli
from config import load_config
from explainer.calibration import CalibrationMismatchError, scoring_values
from explainer.constant import NAME, ConstantExplainer
from explainer.evidence import DateInPromptError, EvidenceTooLargeError
from explainer.llm import WORKERS, LlmExplainer, Mode
from explainer.llm_prompt import LLM_V1, LLM_V2
from explainer.rules import V1, V2, V3, Design, Source
from llm.client import ChatClient, LlmServerError, PromptTooLongError
from ml.normal_state import UnknownVersionError
from replayer.isolation import ForeignEndpointError
from replayer.replay import DATASET_VERSION
from scoring import llm_result
from scoring.catalogue import render
from scoring.day_roles import TRAIN_DAYS, EvalDaysNotGrantedError, TrainDaysOnlyError
from scoring.explainer_result import (
    BREAKDOWN_ARTIFACT,
    EXIT_FAILED,
    EXPECTED_ERRORS,
    INCIDENTS_ARTIFACT,
    RESULT_MLFLOW_EXPERIMENT,
    TABLE_ARTIFACT,
    ExplainerRequest,
    compute_result,
    log_result,
    parse_request,
    render_table,
)
from scoring.replay_run import MISSING_LABEL_DAYS_TAG, ExpectedIncidentsError
from scoring.root_cause import UnknownLabelError
from scoring.scenarios import Scenario, ScenarioKind
from scoring.supplied_trigger import TIME_ELEMENT_NOTE, WAITS
from storage.s3_client import S3Client

D04, D05, D06, D07, D09 = (date(2021, 3, day) for day in (4, 5, 6, 7, 9))
# Invented windows on real days: a tuning day, a train day, an eval day.
TUNING = Scenario("2021-03-09-day", ScenarioKind.DAY, D09, at(9, 0), at(10, 0), 2, False)
TRAIN = Scenario("2021-03-06-day", ScenarioKind.DAY, D06, at(6, 0), at(7, 0), 1, False)
EVAL = Scenario(
    "2021-03-23-day", ScenarioKind.DAY, date(2021, 3, 23), at(23, 0), at(24, 0), 1, False
)
INVENTED_URL = "postgresql://u:invented-pw@127.0.0.1:25432/shelkyr"
OWN = {
    "SHELKYR_DATABASE_URL": INVENTED_URL,
    "SHELKYR_S3_ACCESS_KEY_ID": "invented-id",
    "SHELKYR_S3_SECRET_ACCESS_KEY": "invented-secret",
}


@pytest.fixture(autouse=True)
def catalogue(tmp_path, monkeypatch):
    path = tmp_path / "bank.toml"
    path.write_text(render([TRAIN, TUNING, EVAL]), encoding="utf-8")
    monkeypatch.setattr(cli, "catalogue_path", lambda: path)
    return path


@pytest.fixture
def s3(tmp_path) -> S3Client:
    """Train days whose most frequent component is Tomcat01 and reason high CPU usage; a
    tuning day whose own labels would give another constant."""
    s3 = S3Client.for_directory(tmp_path / "lake")
    write_labels(
        s3,
        D04,
        [
            label(at(4, 1), "Tomcat01", "network latency"),
            label(at(4, 2), "Tomcat01", "high CPU usage"),
            label(at(4, 3), "Mysql02", "high CPU usage"),
        ],
    )
    write_labels(s3, D05, [])
    write_labels(s3, D06, [label(at(6, 0, 30), "Redis01", "high CPU usage")])
    write_labels(s3, D07, [])
    write_labels(
        s3,
        D09,
        [
            label(at(9, 0, 30), "Tomcat01", "high CPU usage"),  # right on everything
            label(at(9, 0, 50), "Mysql01", "network packet loss"),  # right on the time only
        ],
    )
    return s3


def request(*scenarios: Scenario, wait: int = 180, granted: bool = False) -> ExplainerRequest:
    return ExplainerRequest(scenarios, timedelta(seconds=wait), granted)


# The arguments.


def test_parse_request_resolves_a_role_and_the_wait_in_seconds():
    parsed = parse_request(["tuning", "--wait", "300"])

    assert parsed == ExplainerRequest((TUNING,), timedelta(seconds=300), False)


def test_parse_request_offers_the_three_waits_and_needs_one(capsys):
    for argv in (["tuning"], ["tuning", "--wait", "240"]):
        with pytest.raises(SystemExit) as refused:
            parse_request(argv)
        assert refused.value.code == 2
    assert "180, 300, 600" in capsys.readouterr().err


def test_parse_request_of_an_eval_day_reads_the_grant():
    assert parse_request(["2021-03-23-day", "--wait", "180"]).eval_days_granted is False
    granted = parse_request(["2021-03-23-day", "--wait", "180", "--eval-days-granted-by-owner"])
    assert granted.eval_days_granted is True


# The result.


def test_compute_result_fits_the_constant_on_the_train_days_and_scores_the_tuning_incidents(s3):
    result = compute_result(s3, request(TUNING))

    fitted = result.explainer
    assert (fitted.component, fitted.reason) == ("Tomcat01", "high CPU usage")
    assert (fitted.fitted_on, fitted.incidents) == (TRAIN_DAYS, 4)
    m = result.score.metrics
    assert (m["root_cause.incidents"], m["root_cause.all_top1"]) == (2, 1)
    assert (m["root_cause.component_top1"], m["root_cause.time_top1"]) == (1, 2)
    triggers = [
        trigger.trigger_id for scenario in result.scenarios for trigger, _ in scenario.explained
    ]
    assert triggers == ["2021-03-09-day/01", "2021-03-09-day/02"]
    assert result.in_sample_days == ()


def test_compute_result_on_a_train_day_says_it_is_in_sample(s3):
    result = compute_result(s3, request(TRAIN))

    assert result.in_sample_days == (D06,)
    assert result.score.metrics["root_cause.reason_top1"] == 1


def test_compute_result_of_an_eval_scenario_refuses_before_reading(tmp_path):
    empty = S3Client.for_directory(tmp_path / "nothing")

    with pytest.raises(EvalDaysNotGrantedError, match="2021-03-23-day"):
        compute_result(empty, request(TUNING, EVAL))


def test_compute_result_when_the_labels_give_another_count_refuses(s3):
    wrong = Scenario(TUNING.name, TUNING.kind, D09, at(9, 0), at(10, 0), 3, False)

    with pytest.raises(ExpectedIncidentsError):
        compute_result(s3, request(wrong))


def test_compute_result_of_a_label_off_the_closed_lists_refuses(s3):
    write_labels(s3, D09, [label(at(9, 0, 30), "Tomcat09", "high CPU usage")])
    one = Scenario(TUNING.name, TUNING.kind, D09, at(9, 0), at(10, 0), 1, False)

    with pytest.raises(UnknownLabelError, match="Tomcat09"):
        compute_result(s3, request(one))


# The table.


def test_render_table_opens_with_the_roles_the_stage_and_the_wait(s3):
    lines = render_table(compute_result(s3, request(TUNING, wait=600))).split("\n")

    assert lines[0] == "Day role: tuning. Stage: trigger supplied at t0, wait 600 s"
    assert lines[1] == (
        f"Explainer {NAME}: Tomcat01, high CPU usage at the trigger time; fitted on 4 "
        "incident(s) of 2021-03-04, 2021-03-05, 2021-03-06, 2021-03-07; reads no telemetry"
    )
    assert lines[2] == (
        "TIME GIVEN BY THE TRIGGER: at the supplied-trigger stage the trigger is t0, so the "
        "time element is not a measure of the explainer, and all three is component and "
        "reason together"
    )
    assert lines[3] == "1 scenario(s): 2021-03-09-day; 2 incident(s)"


def test_render_table_gives_each_element_at_top_one_and_top_three_with_counts(s3):
    table = render_table(compute_result(s3, request(TUNING)))

    elements = table.split("\n\n")[1].split("\n")  # the block after the header lines
    rows = {line.split()[0]: line for line in elements}
    m = compute_result(s3, request(TUNING)).score.metrics
    low, high = m["root_cause.component_top1_ci_low"], m["root_cause.component_top1_ci_high"]
    assert rows["component"].split()[1:5] == ["1/2", "0.500", f"[{low:.3f},", f"{high:.3f}]"]
    assert rows["time"].split()[1:3] == ["2/2", "1.000"]
    assert "all three" in table
    # Component and reason together, the last line of the block.
    assert [line.split()[0] for line in elements[1:6]] == [
        "component",
        "reason",
        "time",
        "all",
        "comp+reason",
    ]
    low = m["root_cause.component_reason_top1_ci_low"]
    high = m["root_cause.component_reason_top1_ci_high"]
    together = m["root_cause.component_reason_top1"]
    assert rows["comp+reason"].split()[1:5] == [
        f"{together:.0f}/2",
        f"{together / 2:.3f}",
        f"[{low:.3f},",
        f"{high:.3f}]",
    ]
    assert "candidates: 2 over 2 incident(s); invalid (off the closed lists): 0; " in table
    assert "incidents without a candidate: 0" in table


def test_render_table_breaks_down_per_reason_and_per_component_as_counts(s3):
    lines = render_table(compute_result(s3, request(TUNING))).split("\n")

    reason = next(line for line in lines if line.startswith("network packet loss"))
    component = next(line for line in lines if line.startswith("Tomcat01"))
    # incidents, then component, reason, time, all three, and component and reason together,
    # each at top-1 and top-3.
    assert reason.split()[3:] == ["1", "0", "0", "0", "0", "1", "1", "0", "0", "0", "0"]
    assert component.split()[1:] == ["1", "1", "1", "1", "1", "1", "1", "1", "1", "1", "1"]
    head = next(line for line in lines if line.startswith("reason ") and "incidents" in line)
    assert head.split()[-4:] == ["all@1", "all@3", "c+r@1", "c+r@3"]


def test_render_table_of_a_train_day_warns_it_is_in_sample(s3):
    lines = render_table(compute_result(s3, request(TRAIN))).split("\n")

    assert lines[0].startswith("Day role: train. ")
    assert lines[3] == (
        "IN-SAMPLE: scored on days the explainer was fitted on (2021-03-06): not a measure of "
        "what it does on other days"
    )


def test_render_table_of_no_incident_says_the_shares_are_undefined(s3):
    empty = Scenario("2021-03-05-day", ScenarioKind.DAY, D05, at(5, 0), at(6, 0), 0, False)

    table = render_table(compute_result(s3, request(empty)))

    assert "0/0 undefined" in table


# What is logged.


@pytest.fixture
def mlflow(monkeypatch) -> FakeMlflow:
    fake = FakeMlflow()
    monkeypatch.setattr(cli, "mlflow", fake)
    monkeypatch.setattr(cli, "log_run_provenance", fake.log_provenance)
    return fake


def test_log_result_logs_one_run_with_the_roles_the_stage_the_explainer_and_the_metrics(s3, mlflow):
    result = compute_result(s3, request(TUNING, wait=300))

    assert log_result(result) == "result-run"

    assert (mlflow.experiment, mlflow.ended) == (RESULT_MLFLOW_EXPERIMENT, "FINISHED")
    assert mlflow.run_name == f"{NAME} on tuning, wait 300 s"
    assert mlflow.tags == {
        "day_roles": "tuning",
        "eval_days_scored": "false",
        "stage": "trigger supplied at t0",
        "explainer_name": NAME,
        "in_sample": "false",
        "detector_rules_in_view": "false",
        "time_given_by_trigger": "true",
        "time_element_note": TIME_ELEMENT_NOTE,
        # The margin days around 03-09, outside the dataset: read as no incident.
        MISSING_LABEL_DAYS_TAG: "2021-03-08,2021-03-10",
    }
    p = mlflow.params
    assert (p["wait_s"], p["stage"], p["scenarios"]) == (300, "trigger supplied at t0", TUNING.name)
    assert (p["explainer.component"], p["explainer.fitted_on_incidents"]) == ("Tomcat01", 4)
    assert (p["root_cause.candidates"], p["root_cause.time_tolerance_s"]) == (3, 60.0)
    assert p["scored_days"] == "2021-03-09"
    assert p["dataset_version"] == "bronze/Bank"
    assert mlflow.metrics == result.score.metrics


def test_log_result_logs_every_incident_with_its_trigger_the_breakdown_and_the_table(s3, mlflow):
    result = compute_result(s3, request(TUNING))

    log_result(result)

    incidents = mlflow.artifacts[INCIDENTS_ARTIFACT]["incidents"]
    assert [i["trigger_id"] for i in incidents] == ["2021-03-09-day/01", "2021-03-09-day/02"]
    assert incidents[0]["scenario"] == TUNING.name
    assert incidents[0]["read_until"] == "2021-03-08T16:33:00+00:00"
    assert incidents[1]["ranks"] == {
        "component": None,
        "reason": None,
        "time": 1,
        "all": None,
        "component_reason": None,
    }
    assert mlflow.artifacts[BREAKDOWN_ARTIFACT]["reason"]["high CPU usage"]["incidents"] == 1
    assert mlflow.artifacts[TABLE_ARTIFACT] == render_table(result)


def test_log_result_of_no_incident_tags_each_undefined_share(s3, mlflow):
    empty = Scenario("2021-03-05-day", ScenarioKind.DAY, D05, at(5, 0), at(6, 0), 0, False)

    log_result(compute_result(s3, request(empty)))

    assert mlflow.tags["undefined.root_cause.all_top1_share"] == "no incident is scored"
    assert mlflow.tags["in_sample"] == "true"


# The command.


@pytest.fixture
def opened(monkeypatch) -> dict[str, list]:
    made: dict[str, list] = {"mlflow": [], "s3": []}
    monkeypatch.setattr(cli, "mlflow", SimpleNamespace(set_tracking_uri=made["mlflow"].append))
    monkeypatch.setattr(cli.S3Client, "from_config", lambda c: made["s3"].append(c) or "s3")
    return made


def test_run_computes_on_the_opened_store_logs_and_prints_the_table(monkeypatch, opened):
    config = load_config(OWN)
    monkeypatch.setattr(cli, "compute_result", lambda s3, r, e: f"result on {s3} of {r.wait}")
    monkeypatch.setattr(cli, "log_result", lambda result: f"run-id of {result}")
    monkeypatch.setattr(cli, "render_table", lambda result: f"table of {result}")
    records: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: records.append(record.getMessage())  # type: ignore[method-assign]
    monkeypatch.setattr(cli.logger, "handlers", [handler])
    monkeypatch.setattr(cli.logger, "isEnabledFor", lambda level: True)

    assert cli.run(request(TUNING), config) == "run-id of result on s3 of 0:03:00"

    assert opened == {"mlflow": ["http://127.0.0.1:25000"], "s3": [config]}
    assert records == [
        "Result logged to MLflow run run-id of result on s3 of 0:03:00:\n"
        "table of result on s3 of 0:03:00"
    ]


def test_run_of_an_eval_scenario_granted_by_the_owner_computes_it(monkeypatch, opened):
    monkeypatch.setattr(cli, "compute_result", lambda s3, r, e: r.scenarios)
    monkeypatch.setattr(cli, "log_result", lambda result: "run-id")
    monkeypatch.setattr(cli, "render_table", lambda result: "table")

    assert cli.run(request(EVAL, granted=True), load_config(OWN)) == "run-id"


def test_run_of_an_eval_scenario_refuses_before_any_client_opens(opened):
    with pytest.raises(EvalDaysNotGrantedError):
        cli.run(request(EVAL), load_config(OWN))

    assert opened == {"mlflow": [], "s3": []}


def test_run_with_a_foreign_endpoint_refuses_before_any_client_opens(opened):
    config = load_config(OWN | {"SHELKYR_KAFKA_BOOTSTRAP_SERVERS": "127.0.0.1:9092"})

    with pytest.raises(ForeignEndpointError):
        cli.run(request(TUNING), config)

    assert opened == {"mlflow": [], "s3": []}


def test_the_refusals_of_the_result_are_expected_errors():
    assert {EvalDaysNotGrantedError, ExpectedIncidentsError, UnknownLabelError} <= set(
        EXPECTED_ERRORS
    )


def test_main_of_an_eval_scenario_without_the_grant_exits_1_with_one_line(monkeypatch):
    monkeypatch.setattr(cli, "get_config", lambda: load_config(OWN))
    records: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = records.append  # type: ignore[method-assign]
    monkeypatch.setattr(cli.logger, "handlers", [handler])
    monkeypatch.setattr(cli.logger, "isEnabledFor", lambda level: True)

    assert cli.main(["2021-03-23-day", "--wait", "180"]) == EXIT_FAILED == 1

    assert len(records) == 1
    assert records[0].exc_info is None
    assert (
        records[0]
        .getMessage()
        .startswith(
            "Explainer scoring refused by EvalDaysNotGrantedError: 2021-03-23-day: scenario(s) of "
            "an eval day."
        )
    )


def test_main_scores_the_parsed_request_with_the_process_configuration(monkeypatch):
    seen = []
    config = load_config(OWN)
    monkeypatch.setattr(cli, "get_config", lambda: config)
    monkeypatch.setattr(cli, "run", lambda r, cfg: seen.append((r, cfg)))

    assert cli.main(["tuning", "--wait", "600"]) == 0
    assert seen == [(request(TUNING, wait=600), config)]


def test_waits_offered_are_the_stage_waits():
    assert cli.wait_choices() == [int(wait.total_seconds()) for wait in WAITS]


def test_parse_request_of_an_unknown_scenario_exits_2_naming_it(capsys):
    with pytest.raises(SystemExit) as refused:
        parse_request(["2021-03-31-day", "--wait", "180"])

    assert refused.value.code == 2
    assert "No scenario '2021-03-31-day' in the catalogue" in capsys.readouterr().err


def test_compute_result_of_an_eval_scenario_granted_by_the_owner_scores_it(s3):
    write_labels(s3, EVAL.day, [label(at(23, 0, 30), "IG01", "high CPU usage")])

    result = compute_result(s3, request(EVAL, granted=True))

    assert result.score.metrics["root_cause.reason_top1"] == 1


def test_compute_result_gathers_the_missing_label_days_of_every_scenario(s3):
    write_labels(s3, date(2021, 3, 12), [])
    other = Scenario(
        "2021-03-12-day", ScenarioKind.DAY, date(2021, 3, 12), at(12, 0), at(13, 0), 0, False
    )

    result = compute_result(s3, request(TUNING, other))

    assert result.missing_label_days == tuple(date(2021, 3, day) for day in (8, 10, 11, 13))


def test_a_result_of_two_roles_lists_each_scenario_role_and_day(s3, mlflow):
    result = compute_result(s3, request(TRAIN, TUNING))

    log_result(result)

    p = mlflow.params
    assert (p["scenarios"], p["scenario_count"]) == ("2021-03-06-day,2021-03-09-day", 2)
    assert p["scored_days"] == "2021-03-06,2021-03-09"
    assert mlflow.tags["day_roles"] == "train,tuning"
    assert mlflow.run_name == f"{NAME} on train, tuning, wait 180 s"
    assert "2 scenario(s): 2021-03-06-day, 2021-03-09-day; 3 incident(s)" in render_table(result)
    trigger = mlflow.artifacts[INCIDENTS_ARTIFACT]["incidents"][0]
    assert trigger["trigger_time"] == "2021-03-05T16:30:00+00:00"


class Recorder(ConstantExplainer):
    """The constant explainer, recording the trigger times it is asked about."""

    seen: list = []

    def explain(self, trigger_time, read_until):  # type: ignore[override]
        self.seen.append(trigger_time)
        return super().explain(trigger_time, read_until)


def test_compute_result_explains_every_trigger_in_time_order_across_the_scenarios(s3, monkeypatch):
    # Listed later day first: one explainer instance must still never see a later t0 before an
    # earlier trigger.
    recorder = Recorder("Tomcat01", "high CPU usage", TRAIN_DAYS, 4)
    recorder.seen = []
    monkeypatch.setattr(cli, "fit_constant_explainer", lambda incidents, days: recorder)

    result = compute_result(s3, request(TUNING, TRAIN))

    assert recorder.seen == sorted(recorder.seen) == [at(6, 0, 30), at(9, 0, 30), at(9, 0, 50)]
    assert [s.scenario for s in result.scenarios] == [TUNING, TRAIN]
    assert [len(s.explained) for s in result.scenarios] == [2, 1]
    assert [r.incident.t0 for r in result.score.results] == recorder.seen


# The rules explainer.


def test_parse_request_of_the_rules_explainer_reads_its_variant_with_its_defaults():
    plain = parse_request(
        ["tuning", "--wait", "300", "--explainer", "rules-v1", "--calibration", "cal-v1"]
    )
    variant = parse_request(
        [
            "tuning",
            "--wait",
            "300",
            "--explainer",
            "rules-v1",
            "--calibration",
            "cal-v1",
            "--source",
            "families",
            "--design",
            "D2",
        ]
    )

    assert (plain.explainer, plain.source, plain.design, plain.calibration) == (
        "rules-v1",
        Source.RULES,
        Design.D1,
        "cal-v1",
    )
    assert (variant.source, variant.design) == (Source.FAMILIES, Design.D2)
    assert parse_request(["tuning", "--wait", "300"]).explainer == NAME


def test_parse_request_of_rules_v2_reads_it_with_the_variant_of_rules_v1():
    found = parse_request(
        ["tuning", "--wait", "300", "--explainer", "rules-v2", "--calibration", "cal-v1"]
    )

    assert (found.explainer, found.source, found.design, found.calibration) == (
        "rules-v2",
        Source.RULES,
        Design.D1,
        "cal-v1",
    )


@pytest.mark.parametrize(
    ("argv", "named"),
    [
        (["--source", "families"], "--source: options of rules-v1, rules-v2 and rules-v3 only"),
        (["--design", "D2", "--calibration", "cal-v1"], "--design, --calibration: options of"),
        (["--explainer", "rules-v1"], "--explainer rules-v1 needs --calibration VERSION"),
        (["--explainer", "rules-v2"], "--explainer rules-v2 needs --calibration VERSION"),
        (["--explainer", "rules-v1", "--calibration", "Bad Id"], "invalid check_version_id value"),
        (["--explainer", "other"], "invalid choice"),
        (["--explainer", "rules-v1", "--calibration", "c", "--source", "x"], "invalid choice"),
        (["--explainer", "rules-v1", "--calibration", "c", "--design", "D3"], "invalid choice"),
    ],
)
def test_parse_request_refuses_a_variant_of_the_constant_or_rules_without_calibration(
    argv, named, capsys
):
    with pytest.raises(SystemExit) as refused:
        parse_request(["tuning", "--wait", "300", *argv])

    assert refused.value.code == 2
    assert named in capsys.readouterr().err


class Versions:
    """A connection holding normal state versions: version id to (kind, days, rows)."""

    def __init__(self, versions: dict[str, tuple[str, list, list]]) -> None:
        self.versions = versions
        self.params: tuple = ()
        self.statement = ""

    def execute(self, statement: str, params: tuple = ()) -> "Versions":
        self.statement, self.params = statement, params
        return self

    def fetchone(self):
        kind, days, _rows = self.versions.get(self.params[0], (None, None, None))
        return None if kind is None else (kind, days)

    def fetchall(self):
        return self.versions[self.params[0]][2]


LEVEL_ROW = (
    "Tomcat01",
    "OSLinux-CPU_CPU_CPUCpuUtil",
    "rule_level.v1",
    {"rule": "cpu_high", "level": 80.0, "quantile": 0.999, "points": 100},
)


def controls_row() -> tuple:
    return (
        "Tomcat01",
        "cpu@300s",
        "family_controls.v1",
        {"family": "cpu", "wait_s": 300, "scores": [2.0, 1.0], "scoring": scoring_values()},
    )


def rules_request(**fields) -> ExplainerRequest:
    return ExplainerRequest(
        (TUNING,), timedelta(seconds=300), explainer="rules-v1", calibration="cal-v1", **fields
    )


def test_load_rules_explainer_reads_its_experiment_levels_and_calibration(s3):
    db = Versions(
        {
            "rule-levels-train-v4": ("rule_level", [D04, D05], [LEVEL_ROW]),
            "cal-v1": ("family_calibration", [D04, D06], [controls_row()]),
        }
    )

    loaded = cli.load_rules_explainer(db, s3, rules_request(design=Design.D2))

    assert loaded.detector.experiment == "rule-levels-v4"
    assert len(loaded.detector.experiment_id) == 16
    assert loaded.detector.levels.rows() == [("Tomcat01", "OSLinux-CPU_CPU_CPUCpuUtil", 80.0)]
    assert loaded.calibration.controls[("Tomcat01", "cpu", 300)].tolist() == [1.0, 2.0]
    assert (loaded.source, loaded.design) == (Source.RULES, Design.D2)
    assert loaded.fitted_on == (D04, D05, D06)
    assert loaded.s3 is s3
    assert loaded.params()["explainer.calibration_version"] == "cal-v1"


@pytest.mark.parametrize(("name", "version"), [("rules-v1", V1), ("rules-v2", V2)])
def test_load_rules_explainer_gives_the_version_named_and_the_detector_quiet_period(
    s3, name, version
):
    db = Versions(
        {
            "rule-levels-train-v4": ("rule_level", [D04], [LEVEL_ROW]),
            "cal-v1": ("family_calibration", [D04], [controls_row()]),
        }
    )

    loaded = cli.load_rules_explainer(db, s3, dataclasses.replace(rules_request(), explainer=name))

    assert loaded.version is version
    # `quiet_minutes` of experiments/rule-levels-v4.toml.
    assert loaded.detector.quiet == timedelta(minutes=15)


@pytest.mark.parametrize("fitted", ["rule-levels-train-v4", "cal-v1"])
def test_load_rules_explainer_of_a_normal_state_fitted_on_a_tuning_day_refuses(s3, fitted):
    versions = {
        "rule-levels-train-v4": ("rule_level", [D04], [LEVEL_ROW]),
        "cal-v1": ("family_calibration", [D04], [controls_row()]),
    }
    kind, _days, rows = versions[fitted]
    versions[fitted] = (kind, [D04, D09], rows)

    with pytest.raises(TrainDaysOnlyError, match="2021-03-09"):
        cli.load_rules_explainer(Versions(versions), s3, rules_request())


def test_load_rules_explainer_of_a_missing_calibration_refuses(s3):
    db = Versions({"rule-levels-train-v4": ("rule_level", [D04], [LEVEL_ROW])})

    with pytest.raises(UnknownVersionError, match="'cal-v1': no such version"):
        cli.load_rules_explainer(db, s3, rules_request())


def test_compute_result_with_an_explainer_scores_it_and_fits_no_constant(s3, monkeypatch):
    recorder = Recorder("Mysql01", "network packet loss", (D04,), 1)
    recorder.seen = []
    monkeypatch.setattr(cli, "fit_constant_explainer", Forbidden("the constant"))

    result = compute_result(s3, request(TUNING), recorder)  # type: ignore[arg-type]

    assert result.explainer is recorder
    assert result.score.metrics["root_cause.all_top1"] == 1  # 09 00:50, Mysql01 packet loss
    assert render_table(result).splitlines()[1] == recorder.describe()


@pytest.fixture
def connections(monkeypatch) -> list:
    """`psycopg.connect`'s arguments then the connection, per call."""
    made: list = []

    class Connection:
        read_only = False

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

    def connect(*args, **options):
        made.append((args, options))
        return Connection()

    monkeypatch.setattr(cli.psycopg, "connect", connect)
    return made


def test_run_of_the_rules_explainer_loads_it_on_a_read_only_connection(
    monkeypatch, opened, connections
):
    loaded = []
    monkeypatch.setattr(
        cli,
        "load_rules_explainer",
        lambda db, s3, r: loaded.append((db.read_only, s3, r)) or "rules",
    )
    monkeypatch.setattr(cli, "compute_result", lambda s3, r, e: f"result of {e}")
    monkeypatch.setattr(cli, "log_result", lambda result: f"run-id of {result}")
    monkeypatch.setattr(cli, "render_table", lambda result: "table")
    config = load_config(OWN)

    assert cli.run(rules_request(), config) == "run-id of result of rules"
    assert loaded == [(True, "s3", rules_request())]
    assert connections == [((INVENTED_URL,), {"autocommit": True})]


def test_run_of_rules_v2_loads_it_like_rules_v1(monkeypatch, opened, connections):
    monkeypatch.setattr(cli, "load_rules_explainer", lambda db, s3, r: f"loaded {r.explainer}")
    monkeypatch.setattr(cli, "compute_result", lambda s3, r, e: f"result of {e}")
    monkeypatch.setattr(cli, "log_result", lambda result: f"run-id of {result}")
    monkeypatch.setattr(cli, "render_table", lambda result: "table")
    request = dataclasses.replace(rules_request(), explainer="rules-v2")

    assert cli.run(request, load_config(OWN)) == "run-id of result of loaded rules-v2"
    assert len(connections) == 1


def test_run_of_the_constant_opens_no_database(monkeypatch, opened, connections):
    monkeypatch.setattr(cli, "compute_result", lambda s3, r, e: f"result of {e}")
    monkeypatch.setattr(cli, "log_result", lambda result: f"run-id of {result}")
    monkeypatch.setattr(cli, "render_table", lambda result: "table")

    assert cli.run(request(TUNING), load_config(OWN)) == "run-id of result of None"
    assert connections == []


def test_log_result_names_the_run_and_tags_by_the_explainer_title(s3, mlflow):
    recorder = Recorder("Mysql01", "network packet loss", (D04,), 1)
    recorder.seen = []
    result = compute_result(s3, request(TUNING), recorder)  # type: ignore[arg-type]
    object.__setattr__(recorder, "name", "rules-v1")

    log_result(result)

    assert mlflow.run_name == "rules-v1 on tuning, wait 180 s"
    assert mlflow.tags["explainer_name"] == "rules-v1"


def test_the_refusals_of_the_rules_explainer_are_expected_errors():
    assert {UnknownVersionError, CalibrationMismatchError, TrainDaysOnlyError} <= set(
        EXPECTED_ERRORS
    )


RULES_IN_VIEW_LINE = (
    "RULES IN VIEW: the detector's rules were designed with these days in view (2021-03-09): "
    "a rules-source score on them flatters the variant, not a clean measure"
)


def rules_result(
    s3, scenario: Scenario, source: Source, name: str = "rules-v1"
) -> cli.ExplainerResult:
    """A result over `scenario`, its explainer the rules explainer `name` of `source`."""
    db = Versions(
        {
            "rule-levels-train-v4": ("rule_level", [D04], [LEVEL_ROW]),
            "cal-v1": ("family_calibration", [D04], [controls_row()]),
        }
    )
    asked = dataclasses.replace(rules_request(source=source), explainer=name)
    loaded = cli.load_rules_explainer(db, s3, asked)
    return dataclasses.replace(compute_result(s3, request(scenario)), explainer=loaded)


@pytest.mark.parametrize(
    ("variant", "in_view"),
    [
        ((TUNING, Source.RULES), True),
        ((TUNING, Source.FAMILIES), False),  # the families do not read the detector's rules
        ((TRAIN, Source.RULES), False),  # in sample, said by its own line
    ],
)
def test_a_rules_source_result_on_tuning_days_says_the_rules_were_designed_on_them(
    s3, mlflow, variant, in_view
):
    result = rules_result(s3, *variant)

    log_result(result)

    assert (RULES_IN_VIEW_LINE in render_table(result).split("\n")) is in_view
    assert mlflow.tags["detector_rules_in_view"] == str(in_view).lower()


CHOSEN_LINE = (
    "CHOSEN ON THE TUNING DAYS: rules-v2 was chosen with these days in view (2021-03-09): its "
    "number on them is a chosen one, not a clean measure"
)
CHOSEN_TAGS = ("version_chosen_with_tuning_in_view", "tuning_number_chosen")


@pytest.mark.parametrize(
    "case",
    [
        ("rules-v2", TUNING, True, {CHOSEN_TAGS[0]: "true", CHOSEN_TAGS[1]: "true"}),
        ("rules-v2", TRAIN, False, {CHOSEN_TAGS[0]: "true", CHOSEN_TAGS[1]: "false"}),
        ("rules-v1", TUNING, False, {}),  # rules-v1's output and tags are unchanged
    ],
)
def test_a_result_of_a_version_chosen_on_the_tuning_days_says_its_tuning_number_is_chosen(
    s3, mlflow, case
):
    name, scenario, line, tags = case
    result = rules_result(s3, scenario, Source.RULES, name)

    log_result(result)

    lines = render_table(result).split("\n")
    assert (CHOSEN_LINE in lines) is line
    assert line or not any(text.startswith("CHOSEN ON") for text in lines)
    assert {key: value for key, value in mlflow.tags.items() if key in CHOSEN_TAGS} == tags


def test_a_constant_result_on_tuning_days_has_no_rules_in_view(s3, mlflow):
    result = compute_result(s3, request(TUNING))

    log_result(result)

    assert mlflow.tags["detector_rules_in_view"] == "false"
    assert not any(line.startswith("RULES IN VIEW") for line in render_table(result).split("\n"))


# A version that estimates the onset: the time of its candidates is not the trigger's.


def test_render_table_of_a_version_estimating_the_onset_says_the_time_is_its_estimate(s3):
    lines = render_table(compute_result(s3, request(TUNING), onset_explainer())).split("\n")

    assert lines[2] == (
        "TIME FROM THE ONSET ESTIMATE: a candidate's time is the explainer's estimate of the "
        "onset, at or before the trigger time (t0 at the supplied stage, the detection time end "
        "to end): the time element measures that estimate"
    )
    assert lines[2] == f"TIME FROM THE ONSET ESTIMATE: {cli.ONSET_NOTE}"


def test_render_table_of_rules_v2_keeps_the_time_given_by_the_trigger(s3):
    lines = render_table(compute_result(s3, request(TUNING), onset_explainer(V2))).split("\n")

    assert lines[2] == f"TIME GIVEN BY THE TRIGGER: {TIME_ELEMENT_NOTE}"


def test_log_result_of_a_version_estimating_the_onset_tags_the_candidate_time(s3, mlflow):
    log_result(compute_result(s3, request(TUNING), onset_explainer()))

    assert mlflow.tags["candidate_time"] == "onset estimate"
    assert mlflow.tags["time_element_note"] == cli.ONSET_NOTE
    assert mlflow.tags["time_given_by_trigger"] == "true"  # the trigger is still t0


def test_log_result_of_rules_v2_adds_no_candidate_time_tag(s3, mlflow):
    log_result(compute_result(s3, request(TUNING), onset_explainer(V2)))

    assert "candidate_time" not in mlflow.tags
    assert mlflow.tags["time_element_note"] == TIME_ELEMENT_NOTE


# The LLM explainer.

LLM_ARGS = ["--wait", "300", "--explainer", "llm-v1", "--calibration", "cal-v1"]


def llm_request(*scenarios: Scenario, **fields) -> ExplainerRequest:
    return ExplainerRequest(
        scenarios or (TRAIN,),
        timedelta(seconds=300),
        explainer="llm-v1",
        calibration="cal-v1",
        **fields,
    )


def test_parse_request_of_the_llm_explainer_reads_its_mode_and_its_repeats():
    plain = parse_request(["train", *LLM_ARGS, "--mode", "alone"])
    full = parse_request(
        ["train", *LLM_ARGS, "--mode", "reviewer", "--repeats", "2", "--swap-components"]
    )

    assert plain == llm_request(mode=Mode.ALONE, repeats=3, swap_components=False)
    assert full == llm_request(mode=Mode.REVIEWER, repeats=2, swap_components=True)
    most = parse_request(["train", *LLM_ARGS, "--mode", "alone", "--repeats", "5"])
    assert most.repeats == 5


@pytest.mark.parametrize(
    ("argv", "named"),
    [
        (LLM_ARGS, "--explainer llm-v1 needs --mode MODE and --calibration VERSION"),
        ([*LLM_ARGS[:-2], "--mode", "alone"], "needs --mode MODE and --calibration VERSION"),
        ([*LLM_ARGS, "--mode", "other"], "invalid choice"),
        ([*LLM_ARGS, "--mode", "alone", "--repeats", "0"], "invalid choice"),
        ([*LLM_ARGS, "--mode", "alone", "--repeats", "6"], "invalid choice"),
        (
            [*LLM_ARGS, "--mode", "alone", "--source", "rules", "--design", "D1"],
            "--source, --design: options of rules-v1, rules-v2 and rules-v3 only",
        ),
        (
            ["--wait", "300", "--mode", "alone", "--repeats", "1", "--swap-components"],
            "--mode, --repeats, --swap-components: options of llm-v1, llm-v2 only",
        ),
        (
            ["--wait", "300", "--explainer", "rules-v3", "--calibration", "c", "--repeats", "2"],
            "--repeats: options of llm-v1, llm-v2 only",
        ),
    ],
)
def test_parse_request_refuses_options_of_another_explainer_or_an_llm_without_its_own(
    argv, named, capsys
):
    with pytest.raises(SystemExit) as refused:
        parse_request(["train", *argv])

    assert refused.value.code == 2
    assert named in capsys.readouterr().err


@pytest.mark.parametrize("scenario", ["tuning", "2021-03-23-day"])
def test_parse_request_refuses_swapped_names_on_a_day_that_is_not_a_train_day(scenario, capsys):
    argv = [scenario, *LLM_ARGS, "--mode", "alone", "--swap-components"]

    with pytest.raises(SystemExit) as refused:
        parse_request([*argv, "--eval-days-granted-by-owner"])

    assert refused.value.code == 2
    assert "--swap-components on a day that is not a train day" in capsys.readouterr().err


def versions() -> Versions:
    return Versions(
        {
            "rule-levels-train-v4": ("rule_level", [D04, D05], [LEVEL_ROW]),
            "cal-v1": ("family_calibration", [D04, D06], [controls_row()]),
        }
    )


def test_load_llm_explainer_alone_loads_no_rule_of_the_detector(s3, monkeypatch):
    monkeypatch.setattr(cli, "load_rules_explainer", Forbidden("the rules explainer"))
    with fake_server() as server:
        loaded = cli.load_llm_explainer(versions(), s3, llm_request(), server.url)

    assert (loaded.title, loaded.rules, loaded.swap) == ("llm-v1 alone", None, False)
    assert loaded.server.model == MODEL
    assert loaded.client == ChatClient(server.url, MODEL)
    assert loaded.fitted_on == (D04, D06)
    assert (loaded.repeat, loaded.s3) == (1, s3)


def test_load_llm_explainer_reviewer_reads_rules_v3_on_the_same_calibration(s3):
    asked = llm_request(mode=Mode.REVIEWER, swap_components=True)
    with fake_server() as server:
        loaded = cli.load_llm_explainer(versions(), s3, asked, server.url)

    assert loaded.rules is not None and loaded.rules.version is V3
    assert loaded.rules.s3 is s3
    assert (loaded.rules.source, loaded.rules.design) == (Source.RULES, Design.D1)
    assert loaded.rules.calibration.version_id == loaded.calibration.version_id == "cal-v1"
    assert loaded.swap


def test_load_llm_explainer_checks_the_server_before_the_database(s3):
    with fake_server() as server:
        server.models = ["another-model"]
        with pytest.raises(LlmServerError, match="another-model"):
            cli.load_llm_explainer(Forbidden("a table"), s3, llm_request(), server.url)


def test_load_llm_explainer_of_a_calibration_fitted_on_a_tuning_day_refuses(s3):
    db = Versions({"cal-v1": ("family_calibration", [D04, D09], [controls_row()])})
    with fake_server() as server, pytest.raises(TrainDaysOnlyError, match="2021-03-09"):
        cli.load_llm_explainer(db, s3, llm_request(), server.url)


def llm_result_of(s3, scenario: Scenario, **fields) -> cli.ExplainerResult:
    return compute_result(s3, llm_request(scenario), fixed_llm(**fields))


@pytest.mark.parametrize(
    ("reviewer", "tags"),
    [
        (False, {}),
        (True, {CHOSEN_TAGS[0]: "true", CHOSEN_TAGS[1]: "true"}),
    ],
)
def test_a_tuning_number_is_chosen_for_the_reviewer_of_rules_v3_only(s3, mlflow, reviewer, tags):
    result = llm_result_of(s3, TUNING, reviewer=reviewer)

    log_result(result)

    lines = render_table(result).split("\n")
    chosen = CHOSEN_LINE.replace("rules-v2 was", "rules-v3, which this explainer reviews, was")
    assert (chosen in lines) is reviewer
    assert (RULES_IN_VIEW_LINE in lines) is reviewer
    assert mlflow.tags["detector_rules_in_view"] == str(reviewer).lower()
    assert {key: value for key, value in mlflow.tags.items() if key in CHOSEN_TAGS} == tags
    assert mlflow.tags["prompt_chosen_on"] == "train"


def test_a_repeat_is_logged_inside_the_run_of_the_whole_with_its_exchanges(s3, mlflow):
    log_result(llm_result_of(s3, TUNING))

    assert (mlflow.run_name, mlflow.nested) == (
        "llm-v1 alone on tuning, wait 300 s, repeat 1",
        True,
    )
    assert mlflow.params["explainer.llm.repeat"] == 1
    assert mlflow.metrics["llm.valid_answers"] == 2
    assert mlflow.metrics["root_cause.component_top1"] == 1
    assert len(mlflow.artifacts["llm/exchanges.json"]["exchanges"]) == 2
    assert "answers: 2 valid over 2 trigger(s)" in mlflow.artifacts[TABLE_ARTIFACT]
    assert "TIME FROM THE ONSET ESTIMATE" in mlflow.artifacts[TABLE_ARTIFACT]


def test_a_result_of_another_explainer_gains_nothing_of_the_models(s3, mlflow):
    log_result(compute_result(s3, request(TUNING)))

    logged = (mlflow.tags, mlflow.params, mlflow.metrics, mlflow.artifacts)
    names = [key for of in logged for key in of]
    assert not [key for key in names if "llm" in key or key in ("explainer_mode", "repeats")]
    assert not mlflow.nested
    assert "answers:" not in mlflow.artifacts[TABLE_ARTIFACT]


def test_the_calls_of_a_model_overlap_and_those_of_another_explainer_do_not():
    assert cli.workers_of(fixed_llm()) == WORKERS > 1
    assert cli.workers_of(onset_explainer()) == cli.workers_of(ConstantExplainer("a", "b", (), 1))
    assert cli.workers_of(onset_explainer()) == 1


def test_run_of_the_llm_explainer_scores_it_once_per_repeat(s3, mlflow, monkeypatch, connections):
    # Wrong at the second repeat: each is scored on its own.
    model = fixed_llm(lambda repeat, trigger: RIGHT if repeat == 1 else tuple(reversed(RIGHT)))
    loaded = []

    def load(db, store, asked, base_url) -> LlmExplainer:
        loaded.append((db.read_only, store, asked, base_url))
        return model

    outer = FakeMlflow()
    monkeypatch.setattr(mlflow, "set_tracking_uri", lambda uri: None, raising=False)
    monkeypatch.setattr(llm_result, "mlflow", outer)
    monkeypatch.setattr(llm_result, "log_run_provenance", outer.log_provenance)
    monkeypatch.setattr(cli.S3Client, "from_config", lambda config: s3)
    monkeypatch.setattr(cli, "load_llm_explainer", load)
    asked = llm_request(TUNING, repeats=2)

    cli.run(asked, load_config(OWN))

    assert loaded == [(True, s3, asked, "http://127.0.0.1:28000/v1")]
    assert mlflow.run_name == "llm-v1 alone on tuning, wait 300 s, repeat 2"
    assert outer.tags["mlflow.runName"] == "llm-v1 alone on tuning, wait 300 s, 2 repeat(s)"
    name = "root_cause.component_top1"
    assert (outer.metrics[f"range.{name}.min"], outer.metrics[f"range.{name}.max"]) == (0, 1)
    assert outer.metrics["repeats.same_first_component"] == 0
    assert "explainer.llm.repeat" not in outer.params  # of a repeat, not of the whole


def test_a_reviewed_or_unanswered_first_candidate_is_none_without_candidates(s3):
    result = compute_result(s3, llm_request(TUNING), fixed_llm(lambda repeat, trigger: None))

    assert set(cli._repeat(result).firsts.values()) == {None}
    assert result.score.metrics["root_cause.candidates"] == 0


def test_the_refusals_of_the_llm_explainer_are_expected_errors():
    assert {LlmServerError, EvidenceTooLargeError, DateInPromptError} <= set(EXPECTED_ERRORS)
    assert issubclass(PromptTooLongError, LlmServerError)


def test_the_calls_of_a_model_overlap_in_a_result(s3):
    together = threading.Barrier(2, timeout=10)  # broken unless every call is open at once

    def answer(repeat: int, trigger: datetime) -> tuple[tuple[str, str], ...]:
        together.wait()
        return RIGHT

    model = fixed_llm(answer)

    compute_result(s3, llm_request(TUNING), model)

    assert len(model.calls) == 2


HINTS_LINE = "HINTS WRITTEN WITH TUNING MISSES IN VIEW: llm-v1's general hints"
HINTS_TAG = "prompt_hints_tuning_misses_in_view"


@pytest.mark.parametrize("reviewer", [False, True])
def test_a_result_of_llm_v1_says_its_hints_were_written_with_tuning_misses_in_view(
    s3, mlflow, reviewer
):
    result = llm_result_of(s3, TUNING, reviewer=reviewer)

    log_result(result)

    assert mlflow.tags[HINTS_TAG] == "true"
    assert render_table(result).split("\n")[3].startswith(HINTS_LINE)  # among the first lines
    # A caveat of its own: alone, no version chosen on the tuning days.
    assert ("tuning_number_chosen" in mlflow.tags) is reviewer


def test_a_prompt_without_such_hints_or_another_explainer_does_not_say_so(s3):
    free = dataclasses.replace(LLM_V1, tuning_misses_in_view=False)
    for explainer in (dataclasses.replace(fixed_llm(), prompt=free), onset_explainer()):
        assert HINTS_TAG not in cli.caveat_tags(explainer, [D09])
        assert not any("HINTS" in line for line in cli.caveat_lines(explainer, [D09]))


@pytest.mark.parametrize(("scenario", "marked"), [(TRAIN, "false"), (EVAL, "true")])
def test_what_is_known_before_scoring_holds_the_roles_the_eval_marking_and_the_caveats(
    scenario, marked
):
    known = cli.known_before(llm_request(scenario), fixed_llm(reviewer=True), "a stage")

    assert (known.experiment, known.dataset_version) == (RESULT_MLFLOW_EXPERIMENT, DATASET_VERSION)
    assert known.tags["day_roles"] == scenario.role.value
    assert known.tags["eval_days_scored"] == marked
    assert known.tags[HINTS_TAG] == "true"
    assert known.tags["version_chosen_with_tuning_in_view"] == "true"
    assert (known.tags["stage"], known.params["stage"]) == ("a stage", "a stage")
    assert known.params["scenarios"] == scenario.name
    assert known.params["wait_s"] == 300
    assert known.params["explainer.name"] == "llm-v1"


def test_an_incident_without_a_usable_answer_is_marked_and_no_other_is(s3, mlflow):
    first = at(9, 0, 30)
    model = fixed_llm(lambda repeat, trigger: None if trigger == first else RIGHT)

    log_result(compute_result(s3, llm_request(TUNING), model))

    incidents = mlflow.artifacts[INCIDENTS_ARTIFACT]["incidents"]
    assert [record.get("answered") for record in incidents] == [False, None]
    assert incidents[0]["candidates"] == []


def test_llm_v2_is_loaded_by_its_name_with_the_caveats_of_a_prompt_chosen_on_train(s3):
    argv = ["train", "--wait", "300", "--explainer", "llm-v2", "--mode", "alone"]
    request = parse_request([*argv, "--calibration", "cal-v1"])
    with fake_server() as server:
        loaded = cli.load_llm_explainer(versions(), s3, request, server.url)

    known = cli.known_before(request, loaded, "a stage")
    assert loaded.prompt is LLM_V2
    assert known.tags["explainer_name"] == "llm-v2"
    assert known.tags["prompt_chosen_on"] == "train"
    assert known.tags[HINTS_TAG] == "true"
    assert known.tags["in_sample"] == "true"
    assert known.params["explainer.evidence.version"] == "evidence-v2"
    assert cli.caveat_lines(loaded, [D09])[0].startswith(HINTS_LINE.replace("llm-v1", "llm-v2"))
