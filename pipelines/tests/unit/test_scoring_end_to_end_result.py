"""The explainer's result end to end (`just score-end-to-end`): the detector's result as
`just aggregate` gives it, each detection explained from its time only, the two detection
rows, the root cause by incident, the table, what is logged, and the command's refusals. The
runs and detections come from a fake connection shaped like psycopg's, the labels from real
Parquet under `tmp_path`, MLflow from a fake."""

import dataclasses
import logging
import threading
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import pytest
from fixed_llm import RIGHT, fixed_llm
from mlflow_fake import FakeMlflow
from onset_explainer import onset_explainer
from replayer_bronze import at
from scoring_labels import label, write_labels

import scoring.end_to_end_result as cli
from config import load_config
from explainer.constant import NAME, ConstantExplainer
from explainer.rules import DETECTOR_EXPERIMENT, V2
from ml.normal_state import UnknownVersionError
from replayer.isolation import ForeignEndpointError
from scoring import experiment_result, explainer_result, llm_result
from scoring.catalogue import render
from scoring.day_roles import TRAIN_DAYS, EvalDaysNotGrantedError
from scoring.detection import Exclusion, ExclusionCategory, exclusions_version
from scoring.end_to_end import MixedExclusionsError
from scoring.end_to_end_result import (
    AFTER_DISMISSAL,
    BREAKDOWN_ARTIFACT,
    DETECTED,
    DETECTIONS_ARTIFACT,
    DETECTOR_ARTIFACT,
    EXIT_FAILED,
    EXPECTED_ERRORS,
    INCIDENTS_ARTIFACT,
    MATCHING_ARTIFACT,
    TABLE_ARTIFACT,
    compute_result,
    log_result,
    render_table,
)
from scoring.exclusions import exclusions_path
from scoring.experiment_result import MissingRunsError, MixedBuildsError
from scoring.explainer_result import RESULT_MLFLOW_EXPERIMENT, ExplainerRequest
from scoring.root_cause import Candidate
from scoring.scenarios import Scenario, ScenarioKind
from storage.s3_client import S3Client

D04, D05, D06, D07, D08, D09 = (date(2021, 3, day) for day in (4, 5, 6, 7, 8, 9))
# Invented windows on real days: a train day, a tuning day, an eval day.
TRAIN = Scenario("2021-03-06-day", ScenarioKind.DAY, D06, at(6, 0), at(6, 1), 1, False)
TUNING = Scenario("2021-03-09-day", ScenarioKind.DAY, D09, at(9, 0), at(9, 1), 2, False)
EVAL = Scenario(
    "2021-03-23-day", ScenarioKind.DAY, date(2021, 3, 23), at(23, 0), at(23, 1), 1, False
)
STARTED = datetime(2026, 12, 17, 23, tzinfo=UTC)
BUILD = {"service-anomaly-detector": "0.1.0+8b773bf4215d"}
# An exclusion on the tuning window, after both detection windows: 00:40 to 00:57.
EXCLUSION = Exclusion(at(9, 0, 41), at(9, 0, 42), "invented", ExclusionCategory.LOOSE)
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
    monkeypatch.setattr(explainer_result, "catalogue_path", lambda: path)
    return path


@pytest.fixture(autouse=True)
def exclusions(monkeypatch):
    """One exclusion, read by both scorings the same way."""
    listed = (EXCLUSION,)

    def read(path):
        assert path == exclusions_path(), path
        return listed

    monkeypatch.setattr(experiment_result, "read_exclusions", read)
    monkeypatch.setattr(cli, "read_exclusions", read)
    return listed


@pytest.fixture
def s3(tmp_path) -> S3Client:
    """Train days whose most frequent component is Tomcat01 and reason high CPU usage; a
    tuning window with two incidents."""
    s3 = S3Client.for_directory(tmp_path / "lake")
    write_labels(
        s3,
        D04,
        [
            label(at(4, 1), "Tomcat01", "high CPU usage"),
            label(at(4, 2), "Tomcat01", "high CPU usage"),
        ],
    )
    write_labels(s3, D05, [])
    write_labels(s3, D06, [label(at(6, 0, 30), "Redis01", "high memory usage")])
    write_labels(s3, D07, [])
    write_labels(
        s3,
        D09,
        [
            label(at(9, 0, 10), "Tomcat01", "high CPU usage"),
            label(at(9, 0, 20), "Mysql02", "network latency"),
        ],
    )
    return s3


def run_row(run_id: str, scenario: Scenario, status: str = "done", versions=None) -> tuple:
    return (run_id, scenario.start, scenario.end, status, STARTED, versions or BUILD)


@dataclass
class FakeCursor:
    rows: list[tuple]

    def fetchall(self) -> list[tuple]:
        return self.rows

    def fetchone(self) -> tuple | None:
        return self.rows[0] if self.rows else None


@dataclass
class FakeConnection:
    """Shaped like psycopg.Connection.execute: no `experiment` row, the `replay_run` rows and
    the `detection` rows of each run; records every statement."""

    runs: list[tuple] = field(default_factory=list)
    detections: dict[str, list[tuple]] = field(default_factory=dict)
    executed: list[tuple[str, tuple]] = field(default_factory=list)

    def execute(self, sql: str, params: tuple) -> FakeCursor:
        text = " ".join(sql.split())
        self.executed.append((text, params))
        if "FROM experiment" in text:
            return FakeCursor([])
        if "FROM replay_run" in text:
            return FakeCursor(self.runs)
        return FakeCursor(self.detections.get(params[0], []))


def detection(sequence: int, moment: datetime, component: str | None) -> tuple:
    return (sequence, moment, "rule_levels", component)


# On the tuning window: Tomcat01 found at 00:11 on its own component, a duplicate at 00:12, a
# false positive at 00:59, an excluded detection at 00:42; Mysql02 found at 00:21 by Mysql02.
TUNING_ROWS = [
    detection(0, at(9, 0, 11), "Tomcat01"),
    detection(1, at(9, 0, 12), "Tomcat02"),
    detection(2, at(9, 0, 21), "Mysql02"),
    detection(3, at(9, 0, 42), "Redis02"),
    detection(4, at(9, 0, 59), "IG01"),
]


@pytest.fixture
def db() -> FakeConnection:
    return FakeConnection(
        runs=[run_row("tuning-run", TUNING), run_row("train-run", TRAIN)],
        detections={
            "tuning-run": list(TUNING_ROWS),
            "train-run": [detection(0, at(6, 0, 31), "Redis01")],
        },
    )


class Stub(ConstantExplainer):
    """The constant explainer naming Tomcat01, high CPU usage, then Mysql02, network latency;
    it records the instants it is given and dismisses at the times of `dismiss`."""

    calls: list = []
    dismiss: tuple = ()

    def explain(self, trigger_time, read_until):  # type: ignore[override]
        self.calls.append((trigger_time, read_until))
        if trigger_time in self.dismiss:
            return ()
        return (
            Candidate("Tomcat01", "high CPU usage", trigger_time),
            Candidate("Mysql02", "network latency", trigger_time),
        )


def stub(*dismiss: datetime) -> Stub:
    made = Stub("Tomcat01", "high CPU usage", TRAIN_DAYS, 1)
    made.calls = []
    made.dismiss = dismiss
    return made


def request(*scenarios: Scenario, wait: int = 300, granted: bool = False) -> ExplainerRequest:
    return ExplainerRequest(scenarios, timedelta(seconds=wait), granted)


# The result.


def test_compute_result_takes_the_detector_result_of_aggregate_for_every_detection(db, s3):
    aggregated = experiment_result.compute_result(
        db, s3, experiment_result.ResultRequest(explainer_result.detector_experiment(), (TUNING,))
    )

    result = compute_result(db, s3, request(TUNING), stub())

    assert result.detector.experiment.name == DETECTOR_EXPERIMENT
    assert result.detector.pooled.metrics == aggregated.pooled.metrics
    m = result.detector.pooled.metrics
    assert (m["detection.incidents_detected"], m["detection.false_positives"]) == (2, 1)
    assert (m["detection.duplicates"], m["detection.excluded"]) == (1, 1)


def test_compute_result_with_nothing_dismissed_gives_two_equal_detection_rows(db, s3):
    result = compute_result(db, s3, request(TUNING), stub())

    assert result.dismissed == 0
    assert result.after_dismissal.metrics == result.detector.pooled.metrics


def test_compute_result_gives_the_explainer_each_detection_time_and_the_wait_only(db, s3):
    explainer = stub()

    result = compute_result(db, s3, request(TUNING, TRAIN, wait=180), explainer)

    # Every row of both runs, in time order across them, whatever the order of the list.
    times = [at(6, 0, 31), *(row[1] for row in TUNING_ROWS)]
    assert explainer.calls == [(moment, moment + timedelta(seconds=180)) for moment in times]
    assert [e.trigger.trigger_id for e in result.detections][:2] == [
        "2021-03-06-day/000000",
        "2021-03-09-day/000000",
    ]


def test_compute_result_scores_each_incident_on_its_matched_detection(db, s3):
    result = compute_result(db, s3, request(TUNING), stub())

    tomcat, mysql = result.incidents
    assert tomcat.outcome.match is not None and tomcat.outcome.match.sequence == 0
    assert tomcat.result.candidates[0] == Candidate("Tomcat01", "high CPU usage", at(9, 0, 11))
    # Mysql02's detection names Tomcat01 first, then Mysql02, at 00:21: right on the time.
    assert mysql.result.ranks["component"] == 2
    m = result.score.metrics
    # Both detections come one minute after t0, within the tolerance: right on the time.
    assert (m["root_cause.all_top1"], m["root_cause.all_top3"]) == (1, 2)
    assert (m["root_cause.component_top1"], m["root_cause.component_top3"]) == (1, 2)
    assert m["root_cause.time_top1"] == 2


def test_compute_result_with_dismissals_removes_them_before_the_second_row(db, s3):
    # Dismiss the false positive and Tomcat01's match: its duplicate at 00:12 takes over.
    explainer = stub(at(9, 0, 59), at(9, 0, 11))

    result = compute_result(db, s3, request(TUNING), explainer)

    assert result.dismissed == 2
    before, after = result.detector.pooled.metrics, result.after_dismissal.metrics
    assert (before["detection.false_positives"], after["detection.false_positives"]) == (1, 0)
    assert after["detection.duplicates"] == 0
    assert after["detection.incidents_detected"] == 2
    assert after["detection.incidents_found_on_own_component"] == 1
    tomcat = result.incidents[0]
    assert tomcat.outcome.match is not None and tomcat.outcome.match.sequence == 1
    assert tomcat.result.candidates[0].time == at(9, 0, 12)


def test_compute_result_of_a_dismissed_lone_match_leaves_its_incident_without_candidate(db, s3):
    result = compute_result(db, s3, request(TUNING), stub(at(9, 0, 21)))

    mysql = result.incidents[1]
    assert mysql.outcome.match is None
    assert mysql.result.candidates == ()
    assert result.after_dismissal.metrics["detection.incidents_detected"] == 1
    assert result.detected_score.metrics["root_cause.incidents"] == 1


def test_compute_result_without_an_explainer_scores_the_constant_of_the_train_days(db, s3):
    result = compute_result(db, s3, request(TUNING))

    assert isinstance(result.explainer, ConstantExplainer)
    assert (result.explainer.fitted_on, result.explainer.incidents) == (TRAIN_DAYS, 3)
    assert result.score.metrics["root_cause.component_top1"] == 1


def test_compute_result_of_an_eval_scenario_refuses_before_reading(tmp_path):
    empty = FakeConnection()
    explainer = stub()

    with pytest.raises(EvalDaysNotGrantedError, match="2021-03-23-day"):
        compute_result(empty, S3Client.for_directory(tmp_path / "none"), request(EVAL), explainer)

    assert empty.executed == []
    assert explainer.calls == []


def test_compute_result_of_a_scenario_without_a_done_run_refuses_and_explains_nothing(db, s3):
    db.runs = [run_row("tuning-run", TUNING, status="failed"), run_row("train-run", TRAIN)]
    explainer = stub()

    with pytest.raises(MissingRunsError, match="2021-03-09-day"):
        compute_result(db, s3, request(TUNING, TRAIN), explainer)

    assert explainer.calls == []


def test_compute_result_of_runs_of_two_builds_refuses(db, s3):
    db.runs[1] = run_row("train-run", TRAIN, versions={"service-anomaly-detector": "other"})

    with pytest.raises(MixedBuildsError):
        compute_result(db, s3, request(TUNING, TRAIN), stub())


def test_compute_result_reads_only(db, s3):
    compute_result(db, s3, request(TUNING), stub())

    assert all(text.startswith("SELECT ") for text, _ in db.executed)


# The table.


def test_render_table_opens_with_the_roles_the_stage_the_detector_and_the_time_note(db, s3):
    result = compute_result(db, s3, request(TUNING), stub())

    lines = render_table(result).split("\n")

    assert lines[0] == (
        "Day role: tuning. Stage: end to end, on the detector's detections of rule-levels-v4, "
        "wait 300 s"
    )
    assert lines[1] == result.explainer.describe()
    assert lines[2].startswith("TIME FROM THE DETECTION: a candidate's time is the detection")
    detector = result.detector.experiment
    assert lines[3] == (
        f"Detector rule-levels-v4 ({detector.experiment_id}), 1 scenario(s): "
        "2021-03-09-day tuning-run"
    )
    assert lines[4] == "5 detection(s) explained, 0 dismissed"


def block_after(lines: list[str], heading: str, length: int) -> list[str]:
    assert heading in lines, heading
    start = lines.index(heading) + 1
    return lines[start : start + length]


def test_render_table_gives_each_detection_row_as_aggregate_renders_its_metrics(db, s3):
    result = compute_result(db, s3, request(TUNING), stub(at(9, 0, 59)))
    every = experiment_result.metric_lines(result.detector.pooled)
    removed = experiment_result.metric_lines(result.after_dismissal)

    lines = render_table(result).split("\n")

    assert block_after(lines, cli.EVERY_DETECTION_HEADING, len(every)) == every
    assert block_after(lines, cli.AFTER_DISMISSAL_HEADING, len(removed)) == removed
    # Rule 6: the delay as median and p90, false positives per hour of normal period.
    for block in (every, removed):
        assert [line.split()[0] for line in block if line.startswith(("delay", "false"))] == [
            "delay",
            "delay",
            "false",
        ]
    # The false positive at 00:59, dismissed on the second row.
    assert any(line.startswith("false positives / hour") and " 1 over " in line for line in every)
    assert any(line.startswith("false positives / hour       0.000  0 over ") for line in removed)


QUIET = Scenario("2021-03-05-day", ScenarioKind.DAY, D05, at(5, 0), at(5, 1), 0, False)


def test_render_table_gives_the_false_positives_of_the_day_without_incident_apart(db, s3):
    db.runs.append(run_row("quiet-run", QUIET))
    db.detections["quiet-run"] = [
        detection(0, at(5, 0, 20), "IG01"),
        detection(1, at(5, 0, 40), "IG02"),
    ]

    result = compute_result(db, s3, request(TUNING, QUIET), stub(at(5, 0, 40)))
    lines = render_table(result).split("\n")

    assert block_after(
        lines, "False positives of the scenarios without incident: 2021-03-05-day", 3
    ) == [
        f"{'detection row':<24} {'value':>9}  counts",
        "every detection              2.000  2 over 1.00 h of normal period, 1.00 h replayed, "
        "0.00 h excluded",
        "dismissed removed            1.000  1 over 1.00 h of normal period, 1.00 h replayed, "
        "0.00 h excluded",
    ]
    # The pooled rows keep them: 1 on the tuning window, 2 on the quiet one.
    every = block_after(lines, cli.EVERY_DETECTION_HEADING, 20)
    assert any(line.startswith("false positives / hour") and " 3 over " in line for line in every)


def test_render_table_without_a_day_without_incident_has_no_such_block(db, s3):
    lines = render_table(compute_result(db, s3, request(TUNING), stub())).split("\n")

    assert not any("without incident" in line for line in lines)


def test_render_table_gives_the_root_cause_over_every_incident_then_the_detected_ones(db, s3):
    result = compute_result(db, s3, request(TUNING), stub(at(9, 0, 21)))

    table = render_table(result)

    assert "Root cause over every incident (2): an undetected one has no candidate" in table
    assert "Root cause over the detected incidents (1)" in table
    assert "incidents without a candidate: 1" in table
    component = next(line for line in table.split("\n") if line.startswith("component "))
    assert component.split()[1] == "1/2"
    reason_rows = [line for line in table.split("\n") if line.startswith("network latency ")]
    assert reason_rows[0].split()[2] == "1"  # one incident, from the breakdown per reason


def test_render_table_of_a_train_day_says_the_explainer_is_in_sample(db, s3):
    lines = render_table(compute_result(db, s3, request(TRAIN), stub())).split("\n")

    assert lines[0].startswith("Day role: train. ")
    assert lines[3].startswith("IN-SAMPLE: scored on days the explainer was fitted on")


# What is logged.


@pytest.fixture
def mlflow(monkeypatch) -> FakeMlflow:
    fake = FakeMlflow()
    monkeypatch.setattr(cli, "mlflow", fake)
    monkeypatch.setattr(cli, "log_run_provenance", fake.log_provenance)
    return fake


def test_log_result_logs_one_run_with_the_stage_the_detector_and_both_rows(db, s3, mlflow):
    result = compute_result(db, s3, request(TUNING), stub(at(9, 0, 59)))

    assert log_result(result) == "result-run"

    assert (mlflow.experiment, mlflow.ended) == (RESULT_MLFLOW_EXPERIMENT, "FINISHED")
    assert mlflow.run_name == f"{NAME} end to end on tuning, wait 300 s"
    detector = result.detector.experiment
    assert {k: v for k, v in mlflow.tags.items() if not k.startswith("undefined.")} == {
        "day_roles": "tuning",
        "eval_days_scored": "false",
        "stage": "end to end, on the detector's detections",
        "explainer_name": NAME,
        "in_sample": "false",
        "detector_rules_in_view": "false",
        "detector_experiment_name": "rule-levels-v4",
        "detector_experiment_id": detector.experiment_id,
        "time_given_by_trigger": "false",
        "scoring.label_days_missing": "2021-03-08",
    }
    p = mlflow.params
    assert (p["wait_s"], p["scenarios"], p["scored_days"]) == (300, TUNING.name, "2021-03-09")
    assert (p["detector.replay_run_ids"], p["detector.experiment_id"]) == (
        "tuning-run",
        detector.experiment_id,
    )
    assert p["detector.service_versions"] == "service-anomaly-detector=0.1.0+8b773bf4215d"
    assert (p["root_cause.time_tolerance_s"], p["scoring.nab_a_fp"]) == (60.0, 1.0)
    assert p["explainer.component"] == "Tomcat01"
    assert (p["stage"], p["scenario_count"]) == ("end to end, on the detector's detections", 1)
    assert p["detector.experiment_name"] == "rule-levels-v4"
    assert p["scoring.exclusions_sha256"] == exclusions_version((EXCLUSION,))
    assert p["dataset_version"] == "bronze/Bank"
    m = mlflow.metrics
    assert (m["detection.false_positives"], m[AFTER_DISMISSAL + "detection.false_positives"]) == (
        1,
        0,
    )
    assert m["root_cause.incidents"] == m[DETECTED + "root_cause.incidents"] == 2
    assert (m["end_to_end.detections_explained"], m["end_to_end.detections_dismissed"]) == (5, 1)
    assert mlflow.artifacts[DETECTOR_ARTIFACT] == detector.config_json


def test_log_result_logs_every_detection_with_its_verdicts_and_candidates(db, s3, mlflow):
    log_result(compute_result(db, s3, request(TUNING), stub(at(9, 0, 59))))

    detections = mlflow.artifacts[DETECTIONS_ARTIFACT]["detections"]
    assert [(d["sequence"], d["verdict"], d["verdict_after_dismissal"]) for d in detections] == [
        (0, "match", "match"),
        (1, "duplicate", "duplicate"),
        (2, "match", "match"),
        (3, "excluded", "excluded"),
        (4, "false_positive", None),
    ]
    first, last = detections[0], detections[-1]
    assert (first["scenario"], first["replay_run_id"], first["component"]) == (
        TUNING.name,
        "tuning-run",
        "Tomcat01",
    )
    assert (first["detected_at"], first["read_until"]) == (
        "2021-03-08T16:11:00+00:00",
        "2021-03-08T16:16:00+00:00",
    )
    assert first["trigger_id"] == "2021-03-09-day/000000"
    assert first["candidates"][1] == {
        "rank": 2,
        "component": "Mysql02",
        "reason": "network latency",
        "time": "2021-03-08T16:11:00+00:00",
        "valid": True,
    }
    assert (first["dismissed"], last["dismissed"], last["candidates"]) == (False, True, [])


def test_log_result_logs_every_incident_the_matching_of_both_rows_and_the_breakdowns(
    db, s3, mlflow
):
    result = compute_result(db, s3, request(TUNING), stub(at(9, 0, 21)))

    log_result(result)

    incidents = mlflow.artifacts[INCIDENTS_ARTIFACT]["incidents"]
    assert [(i["component"], i["matched_sequence"]) for i in incidents] == [
        ("Tomcat01", 0),
        ("Mysql02", None),
    ]
    assert (incidents[0]["matched_component"], incidents[0]["delay_s"]) == ("Tomcat01", 60.0)
    assert (incidents[1]["matched_component"], incidents[1]["delay_s"]) == (None, None)
    assert incidents[1]["scenario"] == TUNING.name
    assert incidents[1]["ranks"] == {
        "component": None,
        "reason": None,
        "time": None,
        "all": None,
        "component_reason": None,
    }
    (matching,) = mlflow.artifacts[MATCHING_ARTIFACT]["runs"]
    assert (matching["scenario"], matching["replay_run_id"]) == (TUNING.name, "tuning-run")
    assert len(matching["every_detection"]["detections"]) == 5
    assert len(matching["after_dismissal"]["detections"]) == 4
    breakdown = mlflow.artifacts[BREAKDOWN_ARTIFACT]
    assert breakdown["root_cause"]["reason"]["network latency"]["incidents"] == 1
    assert breakdown["root_cause_detected"]["reason"] == {
        "high CPU usage": breakdown["root_cause"]["reason"]["high CPU usage"]
    }
    assert breakdown["detection"]["component"]["Mysql02"]["detected"] == 1
    assert breakdown["detection_after_dismissal"]["component"]["Mysql02"]["detected"] == 0
    assert mlflow.artifacts[TABLE_ARTIFACT] == render_table(result)


def test_log_result_tags_each_undefined_metric_under_its_name(db, s3, mlflow):
    # Every detection dismissed: no incident is detected after the dismissals.
    result = compute_result(db, s3, request(TUNING), stub(*(row[1] for row in TUNING_ROWS)))

    log_result(result)

    assert mlflow.tags[f"undefined.{DETECTED}root_cause.all_top1_share"] == "no incident is scored"
    assert f"undefined.{AFTER_DISMISSAL}detection.delay_median_s" in mlflow.tags
    assert "undefined.detection.delay_median_s" not in mlflow.tags


# The command.


@pytest.fixture
def opened(monkeypatch) -> dict[str, list]:
    made: dict[str, list] = {"mlflow": [], "s3": [], "db": []}
    monkeypatch.setattr(cli, "mlflow", SimpleNamespace(set_tracking_uri=made["mlflow"].append))
    monkeypatch.setattr(cli.S3Client, "from_config", lambda c: made["s3"].append(c) or "s3")

    class Connection:
        read_only = False

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

    def connect(*args, **options):
        made["db"].append((args, options))
        return Connection()

    monkeypatch.setattr(cli.psycopg, "connect", connect)
    return made


def rules_request() -> ExplainerRequest:
    return ExplainerRequest(
        (TUNING,), timedelta(seconds=300), explainer="rules-v2", calibration="cal-v2"
    )


def test_run_of_a_rules_explainer_loads_it_and_scores_on_a_read_only_connection(
    monkeypatch, opened
):
    seen = []
    monkeypatch.setattr(
        cli,
        "load_rules_explainer",
        lambda db, s3, r: seen.append((db.read_only, s3, r)) or "rules",
    )
    monkeypatch.setattr(
        cli,
        "compute_result",
        lambda db, s3, r, e: seen.append((db.read_only, s3, r)) or f"result of {e} on {s3}",
    )
    monkeypatch.setattr(cli, "log_result", lambda result: f"run-id of {result}")
    monkeypatch.setattr(cli, "render_table", lambda result: "table")
    records: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: records.append(record.getMessage())  # type: ignore[method-assign]
    monkeypatch.setattr(cli.logger, "handlers", [handler])
    monkeypatch.setattr(cli.logger, "isEnabledFor", lambda level: True)

    config = load_config(OWN)
    assert cli.run(rules_request(), config) == "run-id of result of rules on s3"

    assert seen == [(True, "s3", rules_request())] * 2
    assert opened["s3"] == [config]
    assert opened["db"] == [((INVENTED_URL,), {"autocommit": True})]
    assert opened["mlflow"] == ["http://127.0.0.1:25000"]
    assert records == ["Result logged to MLflow run run-id of result of rules on s3:\ntable"]


def test_run_of_the_constant_loads_no_rules_explainer(monkeypatch, opened):
    monkeypatch.setattr(cli, "load_rules_explainer", lambda db, s3, r: pytest.fail("loaded"))
    monkeypatch.setattr(cli, "compute_result", lambda db, s3, r, e: f"result of {e}")
    monkeypatch.setattr(cli, "log_result", lambda result: f"run-id of {result}")
    monkeypatch.setattr(cli, "render_table", lambda result: "table")

    assert cli.run(request(TUNING), load_config(OWN)) == "run-id of result of None"


def test_run_of_an_eval_scenario_refuses_before_any_client_opens(opened):
    with pytest.raises(EvalDaysNotGrantedError):
        cli.run(request(EVAL), load_config(OWN))

    assert opened == {"mlflow": [], "s3": [], "db": []}


def test_run_with_a_foreign_endpoint_refuses_before_any_client_opens(opened):
    config = load_config(OWN | {"SHELKYR_KAFKA_BOOTSTRAP_SERVERS": "127.0.0.1:9092"})

    with pytest.raises(ForeignEndpointError):
        cli.run(request(TUNING), config)

    assert opened == {"mlflow": [], "s3": [], "db": []}


def test_the_refusals_of_both_commands_are_expected_errors():
    assert {
        EvalDaysNotGrantedError,
        MissingRunsError,
        MixedBuildsError,
        UnknownVersionError,
        MixedExclusionsError,
    } <= set(EXPECTED_ERRORS)
    assert len(EXPECTED_ERRORS) == len(set(EXPECTED_ERRORS))


def test_main_of_an_eval_scenario_without_the_grant_exits_1_with_one_line(monkeypatch):
    monkeypatch.setattr(cli, "get_config", lambda: load_config(OWN))
    records: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = records.append  # type: ignore[method-assign]
    monkeypatch.setattr(cli.logger, "handlers", [handler])
    monkeypatch.setattr(cli.logger, "isEnabledFor", lambda level: True)

    assert cli.main(["2021-03-23-day", "--wait", "300"]) == EXIT_FAILED == 1

    assert len(records) == 1
    assert records[0].exc_info is None
    assert (
        records[0]
        .getMessage()
        .startswith("End-to-end scoring refused by EvalDaysNotGrantedError: 2021-03-23-day")
    )


def test_main_of_exclusions_changed_between_the_two_rows_exits_1_with_one_line(monkeypatch):
    monkeypatch.setattr(cli, "get_config", lambda: load_config(OWN))
    records: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = records.append  # type: ignore[method-assign]
    monkeypatch.setattr(cli.logger, "handlers", [handler])
    monkeypatch.setattr(cli.logger, "isEnabledFor", lambda level: True)

    def changed(request, config):
        raise MixedExclusionsError("exclusions v1 then v2")

    monkeypatch.setattr(cli, "run", changed)

    assert cli.main(["tuning", "--wait", "300"]) == EXIT_FAILED

    assert len(records) == 1
    assert records[0].exc_info is None
    assert records[0].getMessage() == (
        "End-to-end scoring refused by MixedExclusionsError: exclusions v1 then v2"
    )


def test_main_scores_the_request_parsed_as_score_explainer_does(monkeypatch):
    seen = []
    config = load_config(OWN)
    monkeypatch.setattr(cli, "get_config", lambda: config)
    monkeypatch.setattr(cli, "run", lambda r, cfg: seen.append((r, cfg)))
    argv = ["tuning", "--wait", "300", "--explainer", "rules-v2", "--calibration", "cal-v2"]

    assert cli.main(argv) == 0
    assert seen == [(rules_request(), config)]


def test_main_with_bad_arguments_exits_2_under_its_own_name(capsys):
    with pytest.raises(SystemExit) as refused:
        cli.main(["tuning"])

    assert refused.value.code == 2
    assert capsys.readouterr().err.startswith("usage: scoring.end_to_end_result ")


def test_a_result_over_two_roles_lists_each_scenario(db, s3, mlflow):
    result = compute_result(db, s3, request(TRAIN, TUNING), stub())

    log_result(result)

    assert mlflow.tags["day_roles"] == "train,tuning"
    assert mlflow.params["scenarios"] == "2021-03-06-day,2021-03-09-day"
    assert mlflow.params["detector.replay_run_ids"] == "train-run,tuning-run"
    assert mlflow.params["scored_days"] == "2021-03-06,2021-03-09"
    assert render_table(result).split("\n")[0].startswith("DAY ROLES POOLED: train, tuning")
    assert dataclasses.replace(result).incidents[0].scenario == TRAIN.name
    assert mlflow.run_name == f"{NAME} end to end on train, tuning, wait 300 s"
    assert (
        render_table(result)
        .split("\n")[4]
        .endswith(": 2021-03-06-day train-run, 2021-03-09-day tuning-run")
    )


# The owner's grant, a pool without incident, the caveats over several days.


def test_compute_result_of_an_eval_scenario_granted_by_the_owner_scores_it(db, s3, mlflow):
    write_labels(s3, EVAL.day, [label(at(23, 0, 30), "IG01", "high CPU usage")])
    db.runs.append(run_row("eval-run", EVAL))
    db.detections["eval-run"] = [detection(0, at(23, 0, 31), "IG01")]

    result = compute_result(db, s3, request(TUNING, EVAL, granted=True), stub())
    log_result(result)

    assert result.detector.pooled.metrics["detection.incidents_detected"] == 3
    assert mlflow.tags["eval_days_scored"] == "true"
    # The margin days of both windows outside the dataset, read as no incident.
    assert mlflow.tags["scoring.label_days_missing"] == "2021-03-08,2021-03-22"


def test_run_of_an_eval_scenario_granted_by_the_owner_computes_it(monkeypatch, opened):
    monkeypatch.setattr(cli, "compute_result", lambda db, s3, r, e: r.scenarios)
    monkeypatch.setattr(cli, "log_result", lambda result: f"run-id of {result[0].name}")
    monkeypatch.setattr(cli, "render_table", lambda result: "table")

    assert cli.run(request(EVAL, granted=True), load_config(OWN)) == "run-id of 2021-03-23-day"


def test_render_table_of_no_incident_says_the_score_is_undefined(db, s3):
    db.runs = [run_row("empty-run", QUIET)]

    lines = render_table(compute_result(db, s3, request(QUIET), stub())).split("\n")

    every = block_after(lines, cli.EVERY_DETECTION_HEADING, 3)
    assert every[1].split()[:3] == ["NAB", "score", "undefined"]


def test_the_caveat_lines_name_every_day_they_cover():
    explainer = stub()

    (line,) = explainer_result.caveat_lines(explainer, [D04, D05])

    assert "(2021-03-04, 2021-03-05)" in line


def test_render_table_of_a_version_estimating_the_onset_says_the_time_is_its_estimate(db, s3):
    v3 = render_table(compute_result(db, s3, request(TUNING), onset_explainer())).split("\n")
    v2 = render_table(compute_result(db, s3, request(TUNING), onset_explainer(V2))).split("\n")

    assert v3[2] == f"TIME FROM THE ONSET ESTIMATE: {explainer_result.ONSET_NOTE}"
    assert v2[2] == f"TIME FROM THE DETECTION: {cli.TIME_NOTE}"


def test_log_result_of_a_version_estimating_the_onset_tags_the_candidate_time(db, s3, mlflow):
    log_result(compute_result(db, s3, request(TUNING), onset_explainer()))

    assert mlflow.tags["candidate_time"] == "onset estimate"
    assert mlflow.tags["time_given_by_trigger"] == "false"


# The LLM explainer.


def llm_request(**fields) -> ExplainerRequest:
    return ExplainerRequest(
        (TUNING,),
        timedelta(seconds=300),
        explainer="llm-v1",
        calibration="cal-v1",
        **fields,
    )


def test_a_model_without_a_usable_answer_dismisses_nothing(db, s3, mlflow):
    # No usable answer on Mysql02's own detection and on the false positive.
    unusable = (at(9, 0, 21), at(9, 0, 59))
    model = fixed_llm(lambda repeat, trigger: None if trigger in unusable else RIGHT)

    result = compute_result(db, s3, llm_request(), model)
    log_result(result)

    m = mlflow.metrics
    assert m["end_to_end.detections_dismissed"] == 0
    assert result.after_dismissal.metrics == result.detector.pooled.metrics
    assert (m["llm.unanswered"], m["llm.triggers"]) == (2, 5)
    records = mlflow.artifacts[DETECTIONS_ARTIFACT]["detections"]
    assert [r["answered"] for r in records if "answered" in r] == [False, False]
    assert [r["dismissed"] for r in records] == [False] * 5
    incidents = mlflow.artifacts[INCIDENTS_ARTIFACT]["incidents"]
    assert [record.get("answered") for record in incidents] == [None, False]
    # The incident keeps its detection, without a candidate: wrong, never dropped.
    assert m[f"{DETECTED}root_cause.incidents"] == 2
    assert m[f"{DETECTED}root_cause.component_top3"] == 1


def test_the_repeat_of_a_model_is_logged_inside_the_run_of_the_whole(db, s3, mlflow):
    log_result(compute_result(db, s3, llm_request(), fixed_llm(reviewer=True)))

    assert mlflow.run_name == "llm-v1 reviewer end to end on tuning, wait 300 s, repeat 1"
    assert mlflow.nested
    assert mlflow.params["explainer.llm.repeat"] == 1
    assert mlflow.tags["explainer_mode"] == "reviewer"
    assert mlflow.tags["tuning_number_chosen"] == "true"  # of rules-v3, reviewed
    assert len(mlflow.artifacts["llm/exchanges.json"]["exchanges"]) == 5
    assert "answers: 5 valid over 5 trigger(s)" in mlflow.artifacts[TABLE_ARTIFACT]


def test_a_result_of_another_explainer_says_nothing_of_answers(db, s3, mlflow):
    log_result(compute_result(db, s3, request(TUNING), stub()))

    assert not mlflow.nested
    assert not any("llm" in key for of in (mlflow.metrics, mlflow.params) for key in of)
    records = mlflow.artifacts[DETECTIONS_ARTIFACT]["detections"]
    assert not any("answered" in record for record in records)
    assert "answers:" not in mlflow.artifacts[TABLE_ARTIFACT]


def test_run_of_the_llm_explainer_scores_it_once_per_repeat(monkeypatch, opened, db, s3):
    inner, outer, loaded = FakeMlflow(), FakeMlflow(), []
    monkeypatch.setattr(inner, "set_tracking_uri", lambda uri: None, raising=False)
    monkeypatch.setattr(cli, "mlflow", inner)
    monkeypatch.setattr(cli, "log_run_provenance", inner.log_provenance)
    monkeypatch.setattr(llm_result, "mlflow", outer)
    monkeypatch.setattr(llm_result, "log_run_provenance", outer.log_provenance)
    compute = cli.compute_result

    def score(connection, store, asked, explainer):
        assert (connection.read_only, store) == (True, "s3")
        return compute(db, s3, asked, explainer)

    monkeypatch.setattr(cli, "compute_result", score)

    def load(connection, store, asked, base_url):
        loaded.append((connection.read_only, store, asked, base_url))
        return fixed_llm()

    monkeypatch.setattr(cli, "load_llm_explainer", load)
    asked = llm_request(repeats=2)

    assert cli.run(asked, load_config(OWN)) == "result-run"

    assert loaded == [(True, "s3", asked, "http://127.0.0.1:28000/v1")]
    assert inner.run_name == "llm-v1 alone end to end on tuning, wait 300 s, repeat 2"
    assert outer.tags["stage"] == "end to end, on the detector's detections"
    assert outer.tags["day_roles"] == "tuning"
    assert outer.metrics["repeats.count"] == 2
    assert outer.metrics["repeats.triggers"] == 5  # every detection, not only the incidents'
    assert outer.metrics["repeats.same_first_component_reason"] == 5


def test_the_calls_of_a_model_overlap_in_a_result(db, s3):
    together = threading.Barrier(5, timeout=10)  # broken unless every call is open at once

    def answer(repeat: int, trigger: datetime) -> tuple[tuple[str, str], ...]:
        together.wait()
        return RIGHT

    model = fixed_llm(answer)

    compute_result(db, s3, llm_request(), model)

    assert len(model.calls) == 5
