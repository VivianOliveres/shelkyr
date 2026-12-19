"""An experiment's result (`.claude/decisions/evaluation.md`, 2026-12-01): which run counts
for a scenario, the refusals, the re-score and the pool, and what is logged. The runs and
their detections come from a fake connection shaped like psycopg's, the labels from real
Parquet under `tmp_path`, MLflow from a fake of the calls the module makes."""

from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest
from mlflow_fake import FakeMlflow
from replayer_bronze import REPO, at
from scoring_labels import D12, label, write_labels

from replayer.experiment import Experiment, load_experiment
from replayer.run_registry import ExperimentConflictError
from replayer.window import ReplayWindow
from scoring import experiment_result
from scoring.day_roles import EVAL_DAYS_FLAG, EvalDaysNotGrantedError
from scoring.detection import (
    CutWindowError,
    Detection,
    exclusions_version,
    pool_scores,
    score_detections,
)
from scoring.exclusions import exclusions_path, read_exclusions
from scoring.experiment_result import (
    BREAKDOWN_ARTIFACT,
    EXCLUDED_EXPERIMENTS,
    RESULT_MLFLOW_EXPERIMENT,
    RUNS_ARTIFACT,
    TABLE_ARTIFACT,
    ExcludedExperimentError,
    MissingRunsError,
    MixedBuildsError,
    ResultRequest,
    StoredRun,
    compute_result,
    log_result,
    read_runs,
    render_table,
    runs_record,
    select_runs,
    versions_text,
)
from scoring.replay_run import ExpectedIncidentsError
from scoring.scenarios import Scenario, ScenarioKind
from storage.paths import RAW_BANK_TELEMETRY
from storage.s3_client import MissingPartitionError, S3Client

NO_EXCLUSIONS = ()  # no unlabelled failure is excluded in these tests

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
D04, D10, D23, D24 = date(2021, 3, 4), date(2021, 3, 10), date(2021, 3, 23), date(2021, 3, 24)
STARTED = datetime(2026, 12, 1, 9, tzinfo=UTC)
BUILD = {"service-anomaly-detector": "0.1.0+95db749353dc"}


def run_row(  # noqa: PLR0913 - a row's columns, each with the default of a usual run
    run_id: str,
    scenario: Scenario,
    status: str = "done",
    minutes: int = 0,
    versions: dict[str, str] | None = None,
) -> tuple:
    """A `replay_run` row as the selection's query returns it; made by BUILD by default."""
    started = STARTED + timedelta(minutes=minutes)
    return (
        run_id,
        scenario.start,
        scenario.end,
        status,
        started,
        BUILD if versions is None else versions,
    )


def detection_row(sequence: int, detected_at: datetime, component: str | None = None) -> tuple:
    """A `detection` row as the scoring's query returns it; a fixed-rate one, naming no
    component, by default."""
    stage = "fixed_rate" if component is None else "robust_z"
    return (sequence, detected_at, stage, component)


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
    other = StoredRun("by-hand", ReplayWindow(QUIET.start, at(12, 2)), "done", STARTED, BUILD)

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
            "SELECT replay_run_id, window_start, window_end, status, started_at, "
            "service_versions FROM replay_run WHERE experiment_id = %s",
            (experiment.experiment_id,),
        )
    ]
    assert runs == [StoredRun("quiet", QUIET.window, "failed", STARTED, BUILD)]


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
        read_exclusions(exclusions_path()),
    )
    assert busy == expected
    assert result.pooled == pool_scores([run.score for run in result.runs])


def named_db(experiment: Experiment) -> FakeConnection:
    """The quiet run finds IG01 by its own detection; in the busy run, 10:25 lies in the
    windows of Tomcat01 (10:11 to 10:27) and Mysql02 (10:23 to 10:39) and names Mysql02."""
    db = unbalanced_db(experiment)
    db.detections = {
        "quiet": [detection_row(0, at(12, 1, 2), "IG01")],
        "busy": [detection_row(0, at(12, 10, 25), "Mysql02")],
    }
    return db


def test_compute_result_rescores_reading_the_component_each_row_names(experiment, s3):
    result = compute_result(named_db(experiment), s3, ResultRequest(experiment, (QUIET, BUSY)))

    busy = result.runs[1].score
    assert [(o.incident.component, o.match is not None) for o in busy.outcomes] == [
        ("Tomcat01", False),
        ("Mysql02", True),
        ("Redis01", False),
    ]
    assert busy.metrics["detection.incidents_found_on_own_component"] == 1
    assert result.pooled.metrics["detection.incidents_found_on_own_component"] == 2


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
    assert (
        render_table(result)
        .split("\n")[1]
        .startswith("KEPT OUT OF REPORT TABLES, aggregated on request: it exploits a known leak")
    )


def test_compute_result_of_an_experiment_not_excluded_says_nothing(experiment, s3):
    result = compute_result(unbalanced_db(experiment), s3, ResultRequest(experiment, (QUIET,)))

    assert result.excluded is None
    assert render_table(result).startswith("Day role: tuning\nExperiment fixed-rate-test (")


# One build.

OTHER_BUILD = {"service-anomaly-detector": "0.1.0+3860998724e0"}


def mixed_db(experiment: Experiment) -> FakeConnection:
    """The unbalanced runs, the busy one made by another build."""
    db = unbalanced_db(experiment)
    db.runs = [run_row("quiet", QUIET), run_row("busy", BUSY, versions=OTHER_BUILD)]
    return db


def test_compute_result_of_runs_of_two_builds_refuses_naming_each_before_any_read(
    experiment, tmp_path
):
    db = mixed_db(experiment)
    no_labels = S3Client.for_directory(tmp_path / "empty")  # a read would raise another error

    with pytest.raises(MixedBuildsError) as refused:
        compute_result(db, no_labels, ResultRequest(experiment, (QUIET, BUSY)))

    assert str(refused.value).startswith(
        f"Experiment fixed-rate-test ({experiment.experiment_id}): its runs were made by 2 "
        "builds: service-anomaly-detector=0.1.0+3860998724e0 on 2021-03-12-02; "
        "service-anomaly-detector=0.1.0+95db749353dc on 2021-03-12-01. Expected one build"
    )
    assert "FROM detection" not in " ".join(text for text, _ in db.executed)


def test_compute_result_of_a_run_without_versions_beside_one_with_refuses(experiment, s3):
    db = unbalanced_db(experiment)
    db.runs = [run_row("quiet", QUIET, versions={}), run_row("busy", BUSY)]

    with pytest.raises(MixedBuildsError, match="no service version on 2021-03-12-01"):
        compute_result(db, s3, ResultRequest(experiment, (QUIET, BUSY)))


def test_compute_result_of_runs_of_two_builds_asked_for_pools_them_and_says_so(
    experiment, s3, mlflow
):
    request = ResultRequest(experiment, (QUIET, BUSY), allow_mixed_builds=True)

    result = compute_result(mixed_db(experiment), s3, request)
    log_result(result)

    assert result.mixed_builds is True
    assert [run.service_versions for run in result.runs] == [BUILD, OTHER_BUILD]
    assert render_table(result).split("\n")[1] == (
        "MIXED BUILDS, pooled on request: the runs were made by several builds"
    )
    assert mlflow.tags["mixed_builds"] == "true"
    runs = mlflow.artifacts[RUNS_ARTIFACT]["runs"]
    assert [run.get("service_versions") for run in runs] == [BUILD, OTHER_BUILD]


def test_compute_result_of_one_build_says_nothing_of_builds(experiment, s3):
    result = compute_result(unbalanced_db(experiment), s3, ResultRequest(experiment, (QUIET, BUSY)))

    assert result.mixed_builds is False
    assert "MIXED BUILDS" not in render_table(result)


def test_versions_text_lists_each_service_by_name():
    versions = {"service-explainer": "0.2.0+b", "service-anomaly-detector": "0.1.0+a"}

    assert versions_text(versions) == ("service-anomaly-detector=0.1.0+a,service-explainer=0.2.0+b")
    assert versions_text({}) == "no service version"


# What is logged.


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
        "mixed_builds": "false",
        "day_roles": "tuning",
        "eval_days_scored": "false",
    }
    assert mlflow.params["experiment_id"] == experiment.experiment_id
    assert mlflow.params["experiment_name"] == "fixed-rate-test"
    assert mlflow.params["scenarios"] == "2021-03-12-02,2021-03-12-01"
    assert mlflow.params["scenario_count"] == 2
    assert mlflow.params["replay_run_ids"] == "busy,quiet"
    assert mlflow.params["replayed_days"] == "2021-03-12"
    assert mlflow.params["scoring.bootstrap_seed"] == 42
    committed = exclusions_version(read_exclusions(exclusions_path()))
    assert mlflow.params["scoring.exclusions_sha256"] == committed
    assert mlflow.params["dataset_version"] == "bronze/Bank"
    assert mlflow.metrics == result.pooled.metrics
    assert mlflow.metrics["detection.rate"] == 0.5


def test_log_result_logs_the_breakdown_the_runs_and_the_table(experiment, s3, mlflow):
    result = compute_result(unbalanced_db(experiment), s3, ResultRequest(experiment, (QUIET, BUSY)))

    log_result(result)

    breakdown = mlflow.artifacts.get(BREAKDOWN_ARTIFACT, {})
    assert set(breakdown) == {"reason", "component", "exclusion_category"}
    # BUSY reaches the committed 2021-03-12-1137 (loose); no detection lies in it.
    assert breakdown["exclusion_category"] == {
        "strict": {"episodes": 0, "detected": 0, "detections": 0},
        "loose": {"episodes": 1, "detected": 0, "detections": 0},
    }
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
        "excluded": 0,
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
        "detections                       4  2 match(es), 0 duplicate(s), 2 false positive(s), "
        "0 excluded" in (table)
    )
    fph = metrics["detection.false_positives_per_hour"]
    normal = metrics["detection.normal_period_hours"]
    assert (
        f"false positives / hour       {fph:.3f}  2 over {normal:.2f} h of normal period" in table
    )
    assert "network latency                  1         0         1" in table
    assert (
        f"2021-03-12-02    {'busy':<33}      0.37 {3:>9} {1:>9} {3:>10} {2:>10} {0:>8}  "
        "service-anomaly-detector=0.1.0+95db749353dc"
    ) in table


def test_render_table_counts_the_incidents_found_on_their_own_component(experiment, s3, mlflow):
    result = compute_result(named_db(experiment), s3, ResultRequest(experiment, (QUIET, BUSY)))

    log_result(result)

    assert (
        "found on own component         2/4  incidents whose matched detection names their "
        "component"
    ) in render_table(result)
    assert mlflow.metrics["detection.incidents_found_on_own_component"] == 2


def test_render_table_of_detections_naming_no_component_says_so(experiment, s3):
    result = compute_result(unbalanced_db(experiment), s3, ResultRequest(experiment, (QUIET, BUSY)))

    assert "found on own component         0/4  no detection names a component" in render_table(
        result
    )


def test_render_table_of_no_incident_says_why_the_rate_is_undefined(experiment, s3):
    empty = Scenario("2021-03-12-05", ScenarioKind.INCIDENT, D12, at(12, 14), at(12, 15), 0, False)
    db = FakeConnection(experiment=(experiment.name, experiment.config), runs=[run_row("e", empty)])

    table = render_table(compute_result(db, s3, ResultRequest(experiment, (empty,))))

    assert (
        "detection rate           undefined  0/0 (no incident has its t0 in the replayed window)"
        in table
    )
    assert (
        "NAB score                undefined  S 0.00 = credit 0.00 - 1.0 x false positive cost "
        "0.00 - 1.0 x missed 0 (no incident has its t0 in the replayed window)"
    ) in table
    assert "NAB score interval" not in table
    assert f"2021-03-12-05    {'e':<33} undefined" in table
    assert "delay p90 (s)            undefined  over 0 detected incident(s)" in table


def test_log_result_names_every_replayed_day(experiment, s3, mlflow):
    write_labels(s3, D10, [])
    other_day = Scenario(
        "2021-03-10-01", ScenarioKind.INCIDENT, D10, at(10, 1), at(10, 2), 0, False
    )
    db = unbalanced_db(experiment)
    db.runs.append(run_row("other", other_day))

    log_result(compute_result(db, s3, ResultRequest(experiment, (QUIET, other_day))))

    assert mlflow.params.get("replayed_days") == "2021-03-10,2021-03-12"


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
    nab_low = m["detection.nab_score_incident_ci_low"]
    nab_high = m["detection.nab_score_incident_ci_high"]

    # NAB by hand: IG01 found at y = -13/16 and A at y = -14/16, credit tanh(65/32) / tanh(2.5)
    # + tanh(2.1875) / tanh(2.5); false positives 51 minutes after B's window (y > 3: 1) and
    # 13 minutes after Redis01's (tanh(65/32)); B and Redis01 missed. Per run: QUIET
    # 100 * (c1 + 1) / 2, BUSY 100 * (c2 - F - 2 + 3) / 6 (w = 1).
    assert render_table(result).split("\n") == [
        "Day role: tuning",
        f"Experiment fixed-rate-test ({experiment.experiment_id}), 2 scenario(s): "
        "2021-03-12-01, 2021-03-12-02",
        "",
        "metric                       value  counts",
        "NAB score                    25.02  S -2.00 = credit 1.97 - 1.0 x false positive cost "
        "1.97 - 1.0 x missed 2",
        f"NAB score interval                  95% CI [{nab_low:.2f}, {nab_high:.2f}] over the "
        "incidents only: the false positive cost is held fixed",
        f"detection rate               0.500  2/4, 95% CI [{low:.3f}, {high:.3f}]",
        "found on own component         0/4  no detection names a component",
        "delay median (s)              90.0  over 2 detected incident(s)",
        "delay p90 (s)                114.0  over 2 detected incident(s)",  # 60 s and 120 s
        "detections                       4  2 match(es), 0 duplicate(s), 2 false positive(s), "
        "0 excluded",
        f"false positives / hour       {fph:.3f}  2 over {normal:.2f} h of normal period, "
        f"{m['detection.replayed_hours']:.2f} h replayed, 0.35 h excluded",
        "excluded detections              0  inside an unlabelled failure, outside every "
        "detection window: neither match nor false positive",
        "unlabelled strict              0/0  episodes with an excluded detection, out of those "
        "the scenarios reach",
        "unlabelled loose               0/1  episodes with an excluded detection, out of those "
        "the scenarios reach",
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
        "unlabelled failure        episodes  detected  excluded",
        "strict                           0         0         0",
        "loose                            1         0         0",
        "",
        "scenario         replay run id                     NAB score "
        "incidents  detected detections false pos. excluded  service versions",
        f"2021-03-12-01    {'quiet':<33}     98.96         1         1          1          0"
        "        0  service-anomaly-detector=0.1.0+95db749353dc",
        f"2021-03-12-02    {'busy':<33}      0.37         3         1          3          2"
        "        0  service-anomaly-detector=0.1.0+95db749353dc",
    ]


# Day roles.


def empty_scenario(name: str, day: date) -> Scenario:
    """A one-minute incident scenario without incident, at 01:00 of `day` (UTC+8)."""
    return Scenario(name, ScenarioKind.INCIDENT, day, at(day.day, 1), at(day.day, 1, 1), 0, False)


EVAL_SCENARIO = empty_scenario("2021-03-23-01", D23)
OTHER_EVAL_SCENARIO = empty_scenario("2021-03-24-01", D24)
TRAIN_SCENARIO = empty_scenario("2021-03-04-01", D04)


def test_compute_result_of_an_eval_scenario_not_granted_refuses_before_any_read(experiment, s3):
    db = FakeConnection(experiment=(experiment.name, experiment.config))

    with pytest.raises(EvalDaysNotGrantedError) as refused:
        compute_result(db, s3, ResultRequest(experiment, (QUIET, EVAL_SCENARIO)))

    assert str(refused.value).startswith("2021-03-23-01: scenario(s) of an eval day.")
    assert EVAL_DAYS_FLAG in str(refused.value)
    assert db.executed == []


def test_compute_result_of_an_eval_scenario_granted_says_so_first(experiment, s3, mlflow):
    write_labels(s3, D23, [])
    write_labels(s3, D24, [])
    db = FakeConnection(
        experiment=(experiment.name, experiment.config),
        runs=[run_row("eval", EVAL_SCENARIO), run_row("other", OTHER_EVAL_SCENARIO)],
    )
    scenarios = (EVAL_SCENARIO, OTHER_EVAL_SCENARIO)
    request = ResultRequest(experiment, scenarios, eval_days_granted=True)

    result = compute_result(db, s3, request)
    log_result(result)

    assert render_table(result).split("\n")[0] == (
        "EVAL DAYS SCORED, granted by the owner: 2021-03-23-01, 2021-03-24-01. Day roles "
        "pooled: eval"
    )
    assert (mlflow.tags["eval_days_scored"], mlflow.tags["day_roles"]) == ("true", "eval")
    assert mlflow.artifacts[RUNS_ARTIFACT]["runs"][0]["scenario_role"] == "eval"


def test_compute_result_pooling_two_roles_names_them_first(experiment, s3, mlflow):
    write_labels(s3, D04, [])
    db = unbalanced_db(experiment)
    db.runs.append(run_row("train", TRAIN_SCENARIO))

    result = compute_result(db, s3, ResultRequest(experiment, (QUIET, TRAIN_SCENARIO)))
    log_result(result)

    assert render_table(result).split("\n")[0] == (
        "DAY ROLES POOLED: train, tuning: not the number of one role"
    )
    assert (mlflow.tags["eval_days_scored"], mlflow.tags["day_roles"]) == ("false", "train,tuning")


def test_render_table_of_a_window_without_normal_period_says_the_rate_is_undefined(experiment, s3):
    # 02:00 to 02:30 on 03-09 lies inside the committed exclusion of the 03-09 morning.
    write_labels(s3, date(2021, 3, 9), [])
    inside = Scenario(
        "2021-03-09-01", ScenarioKind.INCIDENT, date(2021, 3, 9), at(9, 2), at(9, 2, 30), 0, False
    )
    db = FakeConnection(
        experiment=(experiment.name, experiment.config),
        runs=[run_row("inside", inside)],
        detections={"inside": [detection_row(0, at(9, 2, 10))]},
    )

    result = compute_result(db, s3, ResultRequest(experiment, (inside,)))
    table = render_table(result)

    assert "detection.false_positives_per_hour" in result.pooled.undefined
    assert (
        "false positives / hour   undefined  0 over 0.00 h of normal period, 0.50 h replayed, "
        "0.50 h excluded"
    ) in table
    assert "unlabelled loose               1/1" in table
    assert (
        "detections                       1  0 match(es), 0 duplicate(s), 0 false positive(s), "
        "1 excluded"
    ) in table
    assert runs_record(result)[0]["counts"]["excluded"] == 1


# The day without incident (rule 6).

D05 = date(2021, 3, 5)
NO_INCIDENT = Scenario("2021-03-05-day", ScenarioKind.DAY, D05, at(5, 0), at(5, 1), 0, False)


def test_render_table_gives_the_false_positives_of_the_scenarios_without_incident_apart(
    experiment, s3
):
    write_labels(s3, D05, [])
    db = unbalanced_db(experiment)
    db.runs.append(run_row("no-incident", NO_INCIDENT))
    db.detections["no-incident"] = [detection_row(0, at(5, 0, 20)), detection_row(1, at(5, 0, 40))]
    result = compute_result(db, s3, ResultRequest(experiment, (QUIET, BUSY, NO_INCIDENT)))

    lines = render_table(result).split("\n")

    heading = "False positives of the scenarios without incident: 2021-03-05-day"
    assert heading in lines
    start = lines.index(heading)
    assert lines[start - 1] == ""
    assert lines[start + 1 : start + 3] == [
        "metric                       value  counts",
        "false positives / hour       2.000  2 over 1.00 h of normal period, 1.00 h replayed, "
        "0.00 h excluded",
    ]
    assert lines[start + 3 : start + 5] == [
        "",
        "reason                   incidents  detected    missed",
    ]
    # The pooled row keeps them: 2 in the busy run, 2 on the day without incident.
    pooled = next(line for line in lines[:start] if line.startswith("false positives / hour"))
    assert " 4 over " in pooled


def test_render_table_names_every_scenario_without_incident_in_its_heading(experiment, s3):
    write_labels(s3, D05, [])
    later = Scenario("2021-03-05-02", ScenarioKind.DAY, D05, at(5, 2), at(5, 3), 0, False)
    db = unbalanced_db(experiment)
    db.runs += [run_row("no-incident", NO_INCIDENT), run_row("later", later)]
    request = ResultRequest(experiment, (QUIET, BUSY, NO_INCIDENT, later))

    lines = render_table(compute_result(db, s3, request)).split("\n")

    assert (
        "False positives of the scenarios without incident: 2021-03-05-day, 2021-03-05-02"
    ) in lines


def test_render_table_without_a_scenario_without_incident_has_no_such_block(experiment, s3):
    result = compute_result(unbalanced_db(experiment), s3, ResultRequest(experiment, (QUIET,)))

    assert not any("without incident" in line for line in render_table(result).split("\n"))
