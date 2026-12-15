"""Step 6 of a replay: the detections of one replay run read from Postgres (a fake connection
shaped like psycopg's), the labels from real Parquet under `tmp_path`, the score logged to a
fake of the `mlflow` calls it makes."""

from dataclasses import dataclass, field
from datetime import datetime
from types import SimpleNamespace

import pytest
from replayer_bronze import at, capture
from scoring_labels import D11, D12, label, write_labels

from replayer.window import ReplayWindow
from scoring import replay_run
from scoring.detection import (
    CutWindowError,
    Detection,
    Incident,
    Verdict,
    exclusions_version,
    scoring_params,
)
from scoring.exclusions import ExclusionFileError, exclusions_path, read_exclusions
from scoring.replay_run import (
    MATCHING_ARTIFACT,
    DetectionCountError,
    ExpectedIncidentsError,
    ScoringRunMismatchError,
    check_replay_window,
    log_score,
    read_detections,
    read_scenario_incidents,
    score_replay_run,
)
from storage.paths import RAW_BANK_TELEMETRY
from storage.s3_client import MissingPartitionError, S3Client

RUN_ID = "a" * 32
WINDOW = ReplayWindow(at(12, 10), at(12, 13))


@dataclass
class FakeCursor:
    rows: list[tuple]

    def fetchall(self) -> list[tuple]:
        return self.rows


@dataclass
class FakeConnection:
    """Shaped like psycopg.Connection.execute; returns the `detection` rows it holds."""

    rows: list[tuple] = field(default_factory=list)
    executed: list[tuple[str, tuple]] = field(default_factory=list)

    def execute(self, sql: str, params: tuple) -> FakeCursor:
        self.executed.append((" ".join(sql.split()), params))
        return FakeCursor(self.rows)


@dataclass
class FakeMlflow:
    """The calls of the `mlflow` module the scoring makes."""

    active: str | None = RUN_ID
    params: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    tags: dict = field(default_factory=dict)
    dicts: dict = field(default_factory=dict)

    def active_run(self) -> SimpleNamespace | None:
        if self.active is None:
            return None
        return SimpleNamespace(info=SimpleNamespace(run_id=self.active))

    def log_params(self, params: dict) -> None:
        self.params |= params

    def log_metrics(self, metrics: dict) -> None:
        self.metrics |= metrics

    def set_tags(self, tags: dict) -> None:
        self.tags |= tags

    def log_dict(self, dictionary: dict, path: str) -> None:
        self.dicts[path] = dictionary


@pytest.fixture
def mlflow(monkeypatch) -> FakeMlflow:
    fake = FakeMlflow()
    monkeypatch.setattr(replay_run, "mlflow", fake)
    return fake


@pytest.fixture
def s3(tmp_path) -> S3Client:
    s3 = S3Client.for_directory(tmp_path / "lake")
    write_labels(
        s3,
        D12,
        [
            label(at(12, 10, 12), "Tomcat01", "high CPU usage"),
            label(at(12, 10, 24), "Mysql02", "network latency"),
        ],
    )
    return s3


def row(sequence: int, detected_at: datetime, component: str | None = "Tomcat01") -> tuple:
    """A `detection` row as the scoring's query returns it."""
    return (sequence, detected_at, "skeleton", component)


def test_read_detections_selects_one_run_by_a_bound_parameter_ordered_by_sequence():
    db = FakeConnection(rows=[row(0, at(12, 10, 13)), row(1, at(12, 10, 25), None)])

    detections = read_detections(db, RUN_ID)

    assert db.executed == [
        (
            "SELECT sequence, detected_at, stage, component FROM detection "
            "WHERE replay_run_id = %s ORDER BY sequence",
            (RUN_ID,),
        )
    ]
    assert detections == [
        Detection(0, at(12, 10, 13), "skeleton", "Tomcat01"),
        Detection(1, at(12, 10, 25), "skeleton", None),
    ]


def test_score_replay_run_scores_the_run_detections_against_the_labels(s3, mlflow):
    db = FakeConnection(rows=[row(0, at(12, 10, 13)), row(1, at(12, 10, 17)), row(2, at(12, 12))])

    score = score_replay_run(db, s3, RUN_ID, WINDOW, 2, 3)

    assert [v.verdict for v in score.verdicts] == [
        Verdict.MATCH,
        Verdict.DUPLICATE,
        Verdict.FALSE_POSITIVE,
    ]
    assert [o.incident.component for o in score.outcomes] == ["Tomcat01", "Mysql02"]
    assert db.executed[0][1] == (RUN_ID,)


def test_score_replay_run_logs_params_days_metrics_and_the_matching(s3, mlflow, monkeypatch):
    records = capture(monkeypatch, replay_run.logger)
    db = FakeConnection(rows=[row(0, at(12, 10, 13)), row(1, at(12, 10, 17)), row(2, at(12, 12))])

    score = score_replay_run(db, s3, RUN_ID, WINDOW, 2, 3)

    committed = exclusions_version(read_exclusions(exclusions_path()))
    assert mlflow.params == scoring_params(committed) | {"replayed_days": "2021-03-12"}
    assert mlflow.metrics == score.metrics
    assert mlflow.tags == {}
    record = mlflow.dicts[MATCHING_ARTIFACT]
    assert [d["verdict"] for d in record["detections"]] == ["match", "duplicate", "false_positive"]
    assert [i["detected"] for i in record["incidents"]] == [True, False]
    assert (
        f"Replay run {RUN_ID} scored: 1/2 incident(s) detected, 3 detection(s): 1 match(es), "
        "1 duplicate(s), 1 false positive(s), 0 excluded"
    ) in records


def test_score_replay_run_matches_each_row_to_the_incident_on_its_component(s3, mlflow):
    # 10:25 lies in the windows of Tomcat01 (10:11 to 10:27) and Mysql02 (10:23 to 10:39).
    db = FakeConnection(rows=[row(0, at(12, 10, 25), "Mysql02")])

    score = score_replay_run(db, s3, RUN_ID, WINDOW, 2, 1)

    assert [(o.incident.component, o.match is not None) for o in score.outcomes] == [
        ("Tomcat01", False),
        ("Mysql02", True),
    ]
    assert mlflow.metrics["detection.incidents_found_on_own_component"] == 1
    (logged,) = mlflow.dicts[MATCHING_ARTIFACT]["detections"]
    assert (logged["component"], logged["incident"]["component"]) == ("Mysql02", "Mysql02")


def test_score_replay_run_excludes_a_detection_inside_a_committed_exclusion(s3, mlflow):
    # 03-12 11:40 lies in the committed exclusion 2021-03-12-1137 (11:36 to 11:57, UTC+8).
    rows = [row(0, at(12, 10, 13)), row(1, at(12, 11, 40)), row(2, at(12, 12))]

    score = score_replay_run(FakeConnection(rows=rows), s3, RUN_ID, WINDOW, 2, 3)

    assert [v.verdict for v in score.verdicts] == [
        Verdict.MATCH,
        Verdict.EXCLUDED,
        Verdict.FALSE_POSITIVE,
    ]
    assert [o.exclusion.name for o in score.exclusions] == ["2021-03-12-1137"]
    assert score.metrics["detection.exclusions_loose_detected"] == 1


def test_score_replay_run_with_no_detection_tags_the_undefined_metrics(s3, mlflow):
    score_replay_run(FakeConnection(), s3, RUN_ID, WINDOW, 2, 0)

    assert mlflow.metrics["detection.detections"] == 0
    assert mlflow.metrics["detection.rate"] == 0.0
    assert mlflow.tags == {
        "undefined.detection.delay_median_s": "no incident is detected",
        "undefined.detection.delay_p90_s": "no incident is detected",
    }


def test_score_replay_run_without_incident_logs_the_nab_parts_and_tags_the_score(s3, mlflow):
    # After both windows (10:11 to 10:39): no incident of the run, so its one false positive
    # has no window before it and costs the whole weight.
    window = ReplayWindow(at(12, 10, 40), at(12, 11))

    score_replay_run(FakeConnection(rows=[row(0, at(12, 10, 59))]), s3, RUN_ID, window, 0, 1)

    no_incident = "no incident has its t0 in the replayed window"
    assert mlflow.tags.get("undefined.detection.nab_score") == no_incident
    assert mlflow.tags.get("undefined.detection.nab_score_incident_ci_low") == no_incident
    assert "detection.nab_score" not in mlflow.metrics
    assert mlflow.metrics["detection.nab_false_positive_cost_unweighted"] == 1.0


@pytest.mark.parametrize("active", [None, "b" * 32])
def test_score_replay_run_outside_the_run_own_mlflow_run_raises_before_reading(s3, mlflow, active):
    mlflow.active = active
    db = FakeConnection()

    with pytest.raises(ScoringRunMismatchError, match=f"active MLflow run {active}\\. Expected"):
        score_replay_run(db, s3, RUN_ID, WINDOW, 2, 0)

    assert db.executed == []
    assert mlflow.params == mlflow.metrics == mlflow.dicts == {}


def test_score_replay_run_without_the_labels_of_a_replayed_day_raises_and_logs_nothing(
    tmp_path, mlflow
):
    empty = S3Client.for_directory(tmp_path / "empty")

    with pytest.raises(MissingPartitionError):
        score_replay_run(FakeConnection(), empty, RUN_ID, WINDOW, 2, 0)

    assert mlflow.metrics == mlflow.dicts == {}


def test_log_score_names_every_day_the_window_overlaps(s3, mlflow):
    window = ReplayWindow(at(12, 23), at(13, 1))
    write_labels(s3, D12.replace(day=13), [])
    score = score_replay_run(FakeConnection(), s3, RUN_ID, window, 0, 0)
    mlflow.params.clear()

    log_score(score, [])

    assert mlflow.params["replayed_days"] == "2021-03-12,2021-03-13"


def test_score_replay_run_with_a_margin_day_of_labels_missing_tags_the_run(s3, mlflow):
    # D12 is written, D11 is not: an incident at 23:50 on D11 would be read as none.
    score_replay_run(FakeConnection(), s3, RUN_ID, ReplayWindow(at(12, 0), at(12, 1)), 0, 0)

    assert mlflow.tags["scoring.label_days_missing"] == str(D11)


def test_score_replay_run_with_every_label_day_present_does_not_tag_missing_days(s3, mlflow):
    score_replay_run(FakeConnection(), s3, RUN_ID, WINDOW, 2, 0)

    assert "scoring.label_days_missing" not in mlflow.tags


def test_log_score_tags_every_missing_label_day(s3, mlflow):
    window = ReplayWindow(at(12, 0, 5), at(12, 23, 59, 30))  # reaches the 11th and the 13th
    score_replay_run(FakeConnection(), s3, RUN_ID, window, 2, 0)

    assert mlflow.tags["scoring.label_days_missing"] == f"{D11},{D11.replace(day=13)}"


def test_score_replay_run_of_a_scenario_finding_its_count_logs_the_score(s3, mlflow):
    score_replay_run(FakeConnection(), s3, RUN_ID, WINDOW, 2, 0)

    assert mlflow.metrics["detection.incidents"] == 2


@pytest.mark.parametrize("expected", [1, 3])
def test_score_replay_run_of_a_scenario_finding_another_count_fails_logging_nothing(
    s3, mlflow, expected
):
    with pytest.raises(ExpectedIncidentsError, match=f"^2 incident.*expects {expected}"):
        score_replay_run(FakeConnection(), s3, RUN_ID, WINDOW, expected, 0)

    assert mlflow.metrics == mlflow.params == mlflow.dicts == {}


def test_score_replay_run_of_a_cut_window_raises_logging_nothing(s3, mlflow):
    with pytest.raises(CutWindowError, match="the incident at 2021-03-12 02:12:00"):
        score_replay_run(
            FakeConnection(), s3, RUN_ID, ReplayWindow(at(12, 10, 20), at(12, 11)), 1, 0
        )

    assert mlflow.metrics == mlflow.dicts == {}


def test_check_replay_window_cutting_an_incident_raises_naming_it(s3):
    with pytest.raises(CutWindowError, match="its end .* the incident at 2021-03-12 02:12:00"):
        check_replay_window(s3, ReplayWindow(at(12, 10), at(12, 10, 20)), 1)


def test_check_replay_window_cutting_an_incident_of_the_day_before_raises(s3):
    write_labels(s3, D11, [label(at(11, 23, 50), "Redis01", "high memory usage")])

    with pytest.raises(CutWindowError, match="its start .* 2021-03-11 15:50:00"):
        check_replay_window(s3, ReplayWindow(at(12, 0), at(12, 1)), 0)


def test_check_replay_window_holding_every_detection_window_whole_passes(s3):
    check_replay_window(s3, WINDOW, 2)
    check_replay_window(s3, ReplayWindow(at(12, 10, 40), at(12, 11)), 0)


def test_check_replay_window_of_a_scenario_with_its_count_passes(s3):
    check_replay_window(s3, WINDOW, 2)


def test_check_replay_window_with_an_invalid_exclusion_file_raises_naming_it(
    s3, tmp_path, monkeypatch
):
    bad = tmp_path / "bank-exclusions.toml"
    bad.write_text('[[exclusion]]\nname = "x"\n', encoding="utf-8")
    monkeypatch.setattr(replay_run, "exclusions_path", lambda: bad)

    with pytest.raises(ExclusionFileError, match="missing"):
        check_replay_window(s3, WINDOW, 2)


def test_read_scenario_incidents_returns_the_incidents_of_the_window_earliest_first(s3):
    write_labels(
        s3,
        D12,
        [
            label(at(12, 14), "Redis01", "high memory usage"),  # after the window
            label(at(12, 10, 24), "Mysql02", "network latency"),
            label(at(12, 10, 12), "Tomcat01", "high CPU usage"),
        ],
    )

    incidents = read_scenario_incidents(s3, WINDOW, 2)

    assert incidents == [
        Incident(at(12, 10, 12), "Tomcat01", "high CPU usage"),
        Incident(at(12, 10, 24), "Mysql02", "network latency"),
    ]


def test_read_scenario_incidents_of_a_scenario_with_another_count_raises(s3):
    with pytest.raises(ExpectedIncidentsError, match="^2 incident.*expects 3"):
        read_scenario_incidents(s3, WINDOW, 3)


@pytest.mark.parametrize("expected", [1, 3])
def test_check_replay_window_of_a_scenario_with_another_count_raises(s3, expected):
    with pytest.raises(ExpectedIncidentsError, match=f"^2 incident.*expects {expected}"):
        check_replay_window(s3, WINDOW, expected)


def test_check_replay_window_with_a_dataset_margin_day_unlabelled_raises_naming_it(s3, tmp_path):
    # The 11th is a dataset day (a telemetry directory) without a labels partition.
    for name in ("2021_03_11", "2021_03_12"):
        (tmp_path / "lake" / RAW_BANK_TELEMETRY / name).mkdir(parents=True)

    with pytest.raises(
        MissingPartitionError, match=r"no partition for \['2021-03-11'\], a dataset"
    ):
        check_replay_window(s3, ReplayWindow(at(12, 0), at(12, 1)), 0)


def test_check_replay_window_with_a_margin_day_outside_the_dataset_unlabelled_passes(s3, tmp_path):
    # Only the 12th is a dataset day: the 11th has no telemetry, so no incident.
    (tmp_path / "lake" / RAW_BANK_TELEMETRY / "2021_03_12").mkdir(parents=True)

    check_replay_window(s3, ReplayWindow(at(12, 0), at(12, 1)), 0)


def test_score_replay_run_with_rows_other_than_reported_fails_logging_nothing(s3, mlflow):
    # A second writer added a row, or the service reported rows not yet committed.
    db = FakeConnection(rows=[row(0, at(12, 10, 13)), row(1, at(12, 10, 17))])

    with pytest.raises(DetectionCountError) as refused:
        score_replay_run(db, s3, RUN_ID, WINDOW, 2, 1)

    assert str(refused.value) == (
        f"2 detection row(s) for replay run {RUN_ID}, its services reported 1 committed. "
        "Expected the same rows: another writer on this run, or rows not committed when the "
        "run was reported done"
    )
    assert mlflow.params == mlflow.metrics == mlflow.dicts == {}
