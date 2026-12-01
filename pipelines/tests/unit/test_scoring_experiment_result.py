"""An experiment's result (`.claude/decisions/evaluation.md`, 2026-12-01): which run counts
for a scenario, the refusals, the re-score and the pool, and what is logged. The runs and
their detections come from a fake connection shaped like psycopg's, the labels from real
Parquet under `tmp_path`, MLflow from a fake of the calls the module makes."""

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest
from replayer_bronze import REPO, at
from scoring_labels import D12, D13, label, write_labels

from replayer.experiment import Experiment, load_experiment
from replayer.run_registry import ExperimentConflictError
from replayer.window import ReplayWindow
from scoring import experiment_result
from scoring.detection import CutWindowError, Detection, pool_scores, score_detections
from scoring.experiment_result import (
    BREAKDOWN_ARTIFACT,
    EXCLUDED_EXPERIMENTS,
    RESULT_MLFLOW_EXPERIMENT,
    RUNS_ARTIFACT,
    TABLE_ARTIFACT,
    ExcludedExperimentError,
    MissingRunsError,
    ResultRequest,
    StoredRun,
    compute_result,
    log_result,
    read_runs,
    render_table,
    select_runs,
)
from scoring.replay_run import ExpectedIncidentsError
from scoring.scenarios import Scenario, ScenarioKind
from storage.paths import RAW_BANK_TELEMETRY
from storage.s3_client import MissingPartitionError, S3Client

# Two scenarios of unequal size on 2021-03-12 (UTC+8): a quiet one with one incident, a busy
# one with three.
QUIET = Scenario(
    "2021-03-12-01", ScenarioKind.INCIDENT, D12, at(12, 0, 30), at(12, 1, 20), 1, False
)
BUSY = Scenario("2021-03-12-02", ScenarioKind.INCIDENT, D12, at(12, 10), at(12, 13), 3, False)
INCIDENTS = [
    label(at(12, 1), "IG01", "high CPU usage"),
    label(at(12, 10, 12), "Tomcat01", "high CPU usage"),
    label(at(12, 10, 24), "Mysql02", "network latency"),
    label(at(12, 12, 12), "Redis01", "high memory usage"),
]
STARTED = datetime(2026, 12, 1, 9, tzinfo=UTC)


def run_row(run_id: str, scenario: Scenario, status: str = "done", minutes: int = 0) -> tuple:
    """A `replay_run` row as the selection's query returns it."""
    return (run_id, scenario.start, scenario.end, status, STARTED + timedelta(minutes=minutes))


def detection_row(sequence: int, detected_at: datetime) -> tuple:
    return (sequence, detected_at, "fixed_rate", None)


@dataclass
class FakeCursor:
    rows: list[tuple]

    def fetchall(self) -> list[tuple]:
        return self.rows

    def fetchone(self) -> tuple | None:
        return self.rows[0] if self.rows else None


@dataclass
class FakeConnection:
    """Shaped like psycopg.Connection.execute: the `experiment` row, the `replay_run` rows
    and the `detection` rows of each run it holds."""

    experiment: tuple | None = None
    runs: list[tuple] = field(default_factory=list)
    detections: dict[str, list[tuple]] = field(default_factory=dict)
    executed: list[tuple[str, tuple]] = field(default_factory=list)

    def execute(self, sql: str, params: tuple) -> FakeCursor:
        text = " ".join(sql.split())
        self.executed.append((text, params))
        if "FROM experiment" in text:
            return FakeCursor([] if self.experiment is None else [self.experiment])
        if "FROM replay_run" in text:
            return FakeCursor(self.runs)
        return FakeCursor(self.detections.get(params[0], []))

    def tables_read(self) -> list[str]:
        return [text.split(" FROM ")[1].split()[0] for text, _ in self.executed]


@pytest.fixture
def experiment(tmp_path) -> Experiment:
    path = tmp_path / "fixed-rate-test.toml"
    path.write_text('[detector]\nalgorithm = "fixed_rate"\nperiod_s = 900\n', encoding="utf-8")
    return load_experiment(path)


@pytest.fixture
def s3(tmp_path) -> S3Client:
    s3 = S3Client.for_directory(tmp_path / "lake")
    write_labels(s3, D12, INCIDENTS)
    return s3


def unbalanced_db(experiment: Experiment) -> FakeConnection:
    """The quiet run finds its incident; the busy run finds one of three and fires twice
    outside every detection window."""
    return FakeConnection(
        experiment=(experiment.name, experiment.config),
        runs=[run_row("quiet", QUIET), run_row("busy", BUSY)],
        detections={
            "quiet": [detection_row(0, at(12, 1, 2))],
            "busy": [
                detection_row(0, at(12, 10, 13)),
                detection_row(1, at(12, 11, 30)),
                detection_row(2, at(12, 12, 40)),
            ],
        },
    )


# Which run counts.


def test_select_runs_takes_the_latest_done_run_of_each_scenario(experiment):
    runs = read_runs(
        FakeConnection(
            runs=[
                run_row("old", QUIET, minutes=0),
                run_row("latest", QUIET, minutes=10),
                run_row("between", QUIET, minutes=5),
                run_row("busy", BUSY),
            ]
        ),
        experiment.experiment_id,
    )

    assert select_runs(experiment, runs, [BUSY, QUIET]) == ["busy", "latest"]


@pytest.mark.parametrize("status", ["started", "published", "scoring", "failed"])
def test_select_runs_ignores_a_newer_run_that_is_not_done(experiment, status):
    rows = [run_row("done", QUIET, minutes=0), run_row("newer", QUIET, status, minutes=30)]
    runs = read_runs(FakeConnection(runs=rows), experiment.experiment_id)

    assert select_runs(experiment, runs, [QUIET]) == ["done"]


def test_select_runs_ignores_a_done_run_on_another_window(experiment):
    # A run scored on a window given by hand before scenarios existed, starting with QUIET.
    other = StoredRun("by-hand", ReplayWindow(QUIET.start, at(12, 2)), "done", STARTED)

    with pytest.raises(MissingRunsError, match="2021-03-12-01"):
        select_runs(experiment, [other], [QUIET])


def test_select_runs_without_a_done_run_on_a_scenario_refuses_naming_each_missing(experiment):
    failed = run_row("failed", BUSY, "failed")
    runs = read_runs(FakeConnection(runs=[run_row("quiet", QUIET), failed]), "id")
    third = Scenario("2021-03-12-03", ScenarioKind.INCIDENT, D12, at(12, 15), at(12, 16), 0, False)

    with pytest.raises(MissingRunsError) as refused:
        select_runs(experiment, runs, [QUIET, BUSY, third])

    assert str(refused.value) == (
        f"Experiment fixed-rate-test ({experiment.experiment_id}) has no done run on 2 of 3 "
        "scenario(s): 2021-03-12-02, 2021-03-12-03. Expected a done run on every scenario of "
        "the list: replay them first (just replay-scenarios)"
    )


def test_read_runs_selects_the_experiment_runs_by_a_bound_parameter(experiment):
    db = FakeConnection(runs=[run_row("quiet", QUIET, "failed")])

    runs = read_runs(db, experiment.experiment_id)

    assert db.executed == [
        (
            "SELECT replay_run_id, window_start, window_end, status, started_at FROM replay_run "
            "WHERE experiment_id = %s",
            (experiment.experiment_id,),
        )
    ]
    assert runs == [StoredRun("quiet", QUIET.window, "failed", STARTED)]


# The result.


def test_compute_result_pools_the_incidents_never_the_mean_of_the_run_rates(experiment, s3):
    result = compute_result(unbalanced_db(experiment), s3, ResultRequest(experiment, (QUIET, BUSY)))

    rates = [run.score.metrics["detection.rate"] for run in result.runs]
    assert rates == [1.0, pytest.approx(1 / 3)]
    assert result.pooled.metrics["detection.incidents"] == 4
    assert result.pooled.metrics["detection.incidents_detected"] == 2
    assert result.pooled.metrics["detection.rate"] == 0.5
    assert result.pooled.metrics["detection.rate"] != pytest.approx(np.mean(rates))


def test_compute_result_rescores_each_chosen_run_from_its_detection_rows(experiment, s3):
    db = unbalanced_db(experiment)
    db.runs.append(run_row("busy-failed-later", BUSY, "failed", minutes=60))

    result = compute_result(db, s3, ResultRequest(experiment, (QUIET, BUSY)))

    runs_read = [params for text, params in db.executed if "FROM replay_run" in text]
    assert runs_read == [(experiment.experiment_id,)]
    detections_read = [params for text, params in db.executed if "FROM detection" in text]
    assert detections_read == [("quiet",), ("busy",)]
    assert [(run.scenario, run.replay_run_id) for run in result.runs] == [
        (QUIET, "quiet"),
        (BUSY, "busy"),
    ]
    busy = result.runs[1].score
    expected = score_detections(
        [o.incident for o in busy.outcomes],
        [Detection(*row) for row in db.detections["busy"]],
        BUSY.window,
    )
    assert busy == expected
    assert result.pooled == pool_scores([run.score for run in result.runs])


def test_compute_result_with_a_missing_scenario_refuses_before_reading_rows_or_labels(
    experiment, tmp_path
):
    db = unbalanced_db(experiment)
    db.runs = [run_row("quiet", QUIET)]
    no_labels = S3Client.for_directory(tmp_path / "empty")  # a read would raise another error

    with pytest.raises(MissingRunsError, match="no done run on 1 of 2 scenario.*2021-03-12-02"):
        compute_result(db, no_labels, ResultRequest(experiment, (QUIET, BUSY)))

    assert db.tables_read() == ["experiment", "replay_run"]


def test_compute_result_of_an_experiment_stored_with_another_configuration_refuses(experiment, s3):
    db = unbalanced_db(experiment)
    db.experiment = (experiment.name, {"name": experiment.name, "detector": {"period_s": 60}})

    with pytest.raises(ExperimentConflictError):
        compute_result(db, s3, ResultRequest(experiment, (QUIET, BUSY)))

    assert db.tables_read() == ["experiment"]


def test_compute_result_when_the_labels_give_another_count_refuses(experiment, s3):
    fewer = Scenario(BUSY.name, BUSY.kind, BUSY.day, BUSY.start, BUSY.end, 2, False)
    db = unbalanced_db(experiment)

    with pytest.raises(ExpectedIncidentsError, match="^3 incident.*expects 2"):
        compute_result(db, s3, ResultRequest(experiment, (QUIET, fewer)))


def test_compute_result_when_a_scenario_now_cuts_a_detection_window_refuses(experiment, s3):
    cut = Scenario(
        "2021-03-12-09", ScenarioKind.INCIDENT, D12, at(12, 10), at(12, 10, 20), 1, False
    )
    db = unbalanced_db(experiment)
    db.runs.append(run_row("cut", cut))

    with pytest.raises(CutWindowError):
        compute_result(db, s3, ResultRequest(experiment, (cut,)))


def test_compute_result_with_a_dataset_margin_day_unlabelled_refuses(experiment, s3, tmp_path):
    # Starts at 00:05: its detection windows reach the 11th, a dataset day without labels.
    early = Scenario(
        "2021-03-12-00", ScenarioKind.INCIDENT, D12, at(12, 0, 5), at(12, 0, 30), 0, False
    )
    for name in ("2021_03_11", "2021_03_12"):
        (tmp_path / "lake" / RAW_BANK_TELEMETRY / name).mkdir(parents=True)
    db = unbalanced_db(experiment)
    db.runs.append(run_row("early", early))

    with pytest.raises(MissingPartitionError, match=r"no partition for \['2021-03-11'\]"):
        compute_result(db, s3, ResultRequest(experiment, (early,)))


# Kept out of report tables.


@pytest.fixture
def leaky() -> Experiment:
    return load_experiment(REPO / "experiments" / "fixed-rate-30min-from-start.toml")


def test_every_excluded_experiment_is_a_file_of_the_experiments_directory():
    files = {path.stem for path in (REPO / "experiments").glob("*.toml")}

    assert "fixed-rate-30min-from-start" in EXCLUDED_EXPERIMENTS
    assert set(EXCLUDED_EXPERIMENTS) <= files


def test_compute_result_of_an_excluded_experiment_refuses_before_any_read(leaky, s3):
    db = FakeConnection()

    with pytest.raises(ExcludedExperimentError) as refused:
        compute_result(db, s3, ResultRequest(leaky, (QUIET,)))

    assert str(refused.value).startswith(
        "Experiment fixed-rate-30min-from-start is kept out of report tables: it exploits a "
        "known leak on purpose"
    )
    assert "--allow-excluded" in str(refused.value)
    assert db.executed == []


def test_compute_result_of_an_excluded_experiment_asked_for_says_so(leaky, s3):
    db = FakeConnection(
        experiment=(leaky.name, leaky.config),
        runs=[run_row("quiet", QUIET)],
        detections={"quiet": [detection_row(0, at(12, 1))]},
    )

    result = compute_result(db, s3, ResultRequest(leaky, (QUIET,), allow_excluded=True))

    assert result.excluded == EXCLUDED_EXPERIMENTS["fixed-rate-30min-from-start"]
    assert render_table(result).startswith(
        "KEPT OUT OF REPORT TABLES, aggregated on request: it exploits a known leak"
    )


def test_compute_result_of_an_experiment_not_excluded_says_nothing(experiment, s3):
    result = compute_result(unbalanced_db(experiment), s3, ResultRequest(experiment, (QUIET,)))

    assert result.excluded is None
    assert render_table(result).startswith("Experiment fixed-rate-test (")


# What is logged.


class FakeRun:
    def __init__(self, mlflow: "FakeMlflow") -> None:
        self.mlflow = mlflow
        self.info = SimpleNamespace(run_id="result-run")

    def __enter__(self) -> "FakeRun":
        return self

    def __exit__(self, kind: type | None, *_: object) -> None:
        self.mlflow.ended = "FAILED" if kind else "FINISHED"


@dataclass
class FakeMlflow:
    """The calls of the `mlflow` module the result makes."""

    experiment: str | None = None
    run_name: str | None = None
    tags: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    artifacts: dict = field(default_factory=dict)
    ended: str | None = None

    def set_experiment(self, name: str) -> None:
        self.experiment = name

    def start_run(self, run_name: str, tags: dict) -> FakeRun:
        self.run_name, self.tags = run_name, dict(tags)
        return FakeRun(self)

    def log_params(self, params: dict) -> None:
        self.params |= params

    def log_metrics(self, metrics: dict) -> None:
        self.metrics |= metrics

    def set_tags(self, tags: dict) -> None:
        self.tags |= tags

    def log_text(self, text: str, path: str) -> None:
        self.artifacts[path] = text

    def log_dict(self, dictionary: dict, path: str) -> None:
        self.artifacts[path] = dictionary

    def log_provenance(self, dataset_version: str) -> dict:
        """Stands for ml.reproducibility.log_run_provenance, which logs through mlflow."""
        self.params["dataset_version"] = dataset_version
        return {"dataset_version": dataset_version}


@pytest.fixture
def mlflow(monkeypatch) -> FakeMlflow:
    fake = FakeMlflow()
    monkeypatch.setattr(experiment_result, "mlflow", fake)
    monkeypatch.setattr(experiment_result, "log_run_provenance", fake.log_provenance)
    return fake


def test_log_result_logs_one_run_naming_the_experiment_scenarios_and_runs(experiment, s3, mlflow):
    result = compute_result(unbalanced_db(experiment), s3, ResultRequest(experiment, (BUSY, QUIET)))

    assert log_result(result) == "result-run"

    assert (mlflow.experiment, mlflow.ended) == (RESULT_MLFLOW_EXPERIMENT, "FINISHED")
    assert mlflow.run_name == "fixed-rate-test over 2 scenario(s)"
    assert mlflow.tags == {
        "experiment_id": experiment.experiment_id,
        "experiment_name": "fixed-rate-test",
        "report_excluded": "false",
    }
    assert mlflow.params["experiment_id"] == experiment.experiment_id
    assert mlflow.params["experiment_name"] == "fixed-rate-test"
    assert mlflow.params["scenarios"] == "2021-03-12-02,2021-03-12-01"
    assert mlflow.params["scenario_count"] == 2
    assert mlflow.params["replay_run_ids"] == "busy,quiet"
    assert mlflow.params["replayed_days"] == "2021-03-12"
    assert mlflow.params["scoring.bootstrap_seed"] == 42
    assert mlflow.params["dataset_version"] == "bronze/Bank"
    assert mlflow.metrics == result.pooled.metrics
    assert mlflow.metrics["detection.rate"] == 0.5


def test_log_result_logs_the_breakdown_the_runs_and_the_table(experiment, s3, mlflow):
    result = compute_result(unbalanced_db(experiment), s3, ResultRequest(experiment, (QUIET, BUSY)))

    log_result(result)

    breakdown = mlflow.artifacts.get(BREAKDOWN_ARTIFACT, {})
    assert set(breakdown) == {"reason", "component"}
    assert breakdown["reason"]["high CPU usage"] == {"incidents": 2, "detected": 2, "missed": 0}
    assert breakdown["component"]["Redis01"] == {"incidents": 1, "detected": 0, "missed": 1}
    runs = mlflow.artifacts[RUNS_ARTIFACT]["runs"]
    assert [
        (r["scenario"], r["scenario_kind"], r["scenario_day"], r["replay_run_id"]) for r in runs
    ] == [
        ("2021-03-12-01", "incident", "2021-03-12", "quiet"),
        ("2021-03-12-02", "incident", "2021-03-12", "busy"),
    ]
    assert runs[1]["counts"] == {
        "incidents": 3,
        "incidents_detected": 1,
        "detections": 3,
        "duplicates": 0,
        "false_positives": 2,
    }
    assert [d["verdict"] for d in runs[1]["matching"]["detections"]] == [
        "match",
        "false_positive",
        "false_positive",
    ]
    assert mlflow.artifacts[TABLE_ARTIFACT] == render_table(result)
    assert mlflow.artifacts["experiment.json"] == experiment.config_json


def test_log_result_of_an_excluded_experiment_tags_it_with_the_reason(leaky, s3, mlflow):
    db = FakeConnection(experiment=(leaky.name, leaky.config), runs=[run_row("quiet", QUIET)])
    result = compute_result(db, s3, ResultRequest(leaky, (QUIET,), allow_excluded=True))

    log_result(result)

    assert mlflow.tags.get("report_excluded") == "true"
    assert mlflow.tags.get("report_excluded_reason") == EXCLUDED_EXPERIMENTS[leaky.name]


def test_log_result_with_nothing_detected_tags_the_undefined_delays(experiment, s3, mlflow):
    db = unbalanced_db(experiment)
    db.detections = {}
    result = compute_result(db, s3, ResultRequest(experiment, (QUIET, BUSY)))

    log_result(result)

    assert mlflow.metrics["detection.rate"] == 0.0
    assert mlflow.tags.get("undefined.detection.delay_median_s") == "no incident is detected"
    assert "detection.delay_median_s" not in mlflow.metrics
    assert "scoring.label_days_missing" not in mlflow.tags


def test_log_result_tags_the_margin_days_without_labels(experiment, s3, mlflow):
    # Starts at 00:05: its detection windows reach the 11th, which has no labels.
    early = Scenario(
        "2021-03-12-00", ScenarioKind.INCIDENT, D12, at(12, 0, 5), at(12, 0, 30), 0, False
    )
    db = unbalanced_db(experiment)
    db.runs.append(run_row("early", early))

    log_result(compute_result(db, s3, ResultRequest(experiment, (early, QUIET))))

    assert mlflow.tags.get("scoring.label_days_missing") == "2021-03-11"


def test_render_table_shows_each_metric_with_its_counts_and_interval(experiment, s3):
    result = compute_result(unbalanced_db(experiment), s3, ResultRequest(experiment, (QUIET, BUSY)))
    metrics = result.pooled.metrics

    table = render_table(result)

    low, high = metrics["detection.rate_ci_low"], metrics["detection.rate_ci_high"]
    assert f"detection rate               0.500  2/4, 95% CI [{low:.3f}, {high:.3f}]" in table
    assert "delay median (s)              90.0  over 2 detected incident(s)" in table
    assert (
        "detections                       4  2 match(es), 0 duplicate(s), 2 false positive(s)"
        in (table)
    )
    fph = metrics["detection.false_positives_per_hour"]
    normal = metrics["detection.normal_period_hours"]
    assert (
        f"false positives / hour       {fph:.3f}  2 over {normal:.2f} h of normal period" in table
    )
    assert "network latency                  1         0         1" in table
    assert f"2021-03-12-02    {'busy':<33} {3:>9} {1:>9} {3:>10} {2:>10}" in table


def test_render_table_of_no_incident_says_why_the_rate_is_undefined(experiment, s3):
    empty = Scenario("2021-03-12-05", ScenarioKind.INCIDENT, D12, at(12, 14), at(12, 15), 0, False)
    db = FakeConnection(experiment=(experiment.name, experiment.config), runs=[run_row("e", empty)])

    table = render_table(compute_result(db, s3, ResultRequest(experiment, (empty,))))

    assert (
        "detection rate           undefined  0/0 (no incident has its t0 in the replayed window)"
        in table
    )
    assert "delay p90 (s)            undefined  over 0 detected incident(s)" in table


def test_log_result_names_every_replayed_day(experiment, s3, mlflow):
    write_labels(s3, D13, [])
    next_day = Scenario("2021-03-13-day", ScenarioKind.DAY, D13, at(13, 1), at(13, 2), 0, False)
    db = unbalanced_db(experiment)
    db.runs.append(run_row("next", next_day))

    log_result(compute_result(db, s3, ResultRequest(experiment, (QUIET, next_day))))

    assert mlflow.params.get("replayed_days") == "2021-03-12,2021-03-13"


def test_log_result_tags_every_margin_day_without_labels(experiment, s3, mlflow):
    # Reaches the 11th before its start and the 13th after its end: neither has labels.
    whole = Scenario(
        "2021-03-12-day", ScenarioKind.DAY, D12, at(12, 0, 5), at(12, 23, 59, 30), 4, False
    )
    db = unbalanced_db(experiment)
    db.runs.append(run_row("whole", whole))

    log_result(compute_result(db, s3, ResultRequest(experiment, (whole,))))

    assert mlflow.tags.get("scoring.label_days_missing") == "2021-03-11,2021-03-13"


def test_render_table_prints_the_whole_result_as_a_reader_sees_it(experiment, s3):
    result = compute_result(unbalanced_db(experiment), s3, ResultRequest(experiment, (QUIET, BUSY)))
    m = result.pooled.metrics
    low, high = m["detection.rate_ci_low"], m["detection.rate_ci_high"]
    fph, normal = m["detection.false_positives_per_hour"], m["detection.normal_period_hours"]

    assert render_table(result).split("\n") == [
        f"Experiment fixed-rate-test ({experiment.experiment_id}), 2 scenario(s): "
        "2021-03-12-01, 2021-03-12-02",
        "",
        "metric                       value  counts",
        f"detection rate               0.500  2/4, 95% CI [{low:.3f}, {high:.3f}]",
        "delay median (s)              90.0  over 2 detected incident(s)",
        "delay p90 (s)                114.0  over 2 detected incident(s)",  # 60 s and 120 s
        "detections                       4  2 match(es), 0 duplicate(s), 2 false positive(s)",
        f"false positives / hour       {fph:.3f}  2 over {normal:.2f} h of normal period, "
        f"{m['detection.replayed_hours']:.2f} h replayed",
        "",
        "reason                   incidents  detected    missed",
        "high CPU usage                   2         2         0",
        "high memory usage                1         0         1",
        "network latency                  1         0         1",
        "",
        "component                incidents  detected    missed",
        "IG01                             1         1         0",
        "Mysql02                          1         0         1",
        "Redis01                          1         0         1",
        "Tomcat01                         1         1         0",
        "",
        "scenario         replay run id                     "
        "incidents  detected detections false pos.",
        f"2021-03-12-01    {'quiet':<33}         1         1          1          0",
        f"2021-03-12-02    {'busy':<33}         3         1          3          2",
    ]
