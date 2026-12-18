"""The fit of the explainer's family calibration on train days (`steps.fit_family_calibration`):
the control times, the refusals before anything is read, and a dry run on bronze Parquet and
labels under `tmp_path`. What Postgres does with the rows is held by
`tests/integration/test_steps_fit_family_calibration.py`; the scores by
`test_explainer_calibration.py`."""

from datetime import date, datetime, timedelta
from types import SimpleNamespace

import polars as pl
import pytest
from mlflow_fake import FakeMlflow
from normal_state_db import Answers, Connection, Forbidden
from replayer_bronze import D04, at, capture, container, write_bronze
from scoring_labels import label, write_labels

from config import get_config
from explainer.calibration import CONTROL_MARGIN, CONTROL_SPACING, REFERENCE_SPAN
from explainer.families import COUNTERS_SCHEMA
from ml.abnormal_windows import AbnormalWindow
from ml.normal_state import NormalStateVersion
from scoring.detection import Exclusion, ExclusionCategory, Incident
from steps import fit_family_calibration
from steps.fit_family_calibration import (
    blocked_windows,
    control_times,
    fit_counts,
    fit_params,
    main,
)
from storage.s3_client import S3Client

D05 = date(2021, 3, 5)
ABNORMAL = """
[[window]]
id = "a-fault"
component = "IG02"
start = 2021-03-04T12:00:00+08:00
end = 2021-03-04T12:10:00+08:00
reason = "invented"
"""
NO_EXCLUSION = ""
EXCLUSION_OF_THE_DAY = """
[[exclusion]]
name = "a-failure"
category = "strict"
first_wrong = 2021-03-04T00:00:00+08:00
back_at_level = 2021-03-04T23:59:00+08:00
why = "invented"
"""


@pytest.fixture(autouse=True)
def lock_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("SHELKYR_PIPELINE_LOCK_DIR", str(tmp_path / "locks"))
    get_config.cache_clear()
    yield
    get_config.cache_clear()


def test_control_times_start_an_hour_in_without_a_day_before_and_at_midnight_with_one():
    first_04 = control_times(D04, [])[0]
    first_05 = control_times(D05, [])[0]

    assert first_04 == at(4, 0) + REFERENCE_SPAN  # 03-03 is not a day of the dataset
    assert first_05 == at(5, 0)


def test_control_times_step_by_the_spacing_and_end_sixteen_minutes_before_the_day_end():
    times = control_times(D05, [])

    assert {b - a for a, b in zip(times, times[1:], strict=False)} == {CONTROL_SPACING}
    assert times[-1] == at(5, 23, 40)  # 23:45 + 16 min is past 24:00
    assert len(times) == 24 * 12 - 3  # 00:00 to 23:40


def test_control_times_keep_out_of_a_blocked_window_bounds_excluded_from_the_control():
    # A control's window is [t - 1 min, t + 15 min]: blocked [12:16, 12:43] removes 12:05
    # (its window ends 12:20) to 12:40 (starts 12:39), keeps 12:00 (ends 12:15) and 12:45
    # (starts 12:44).
    blocked = [(at(5, 12, 16), at(5, 12, 43))]

    times = control_times(D05, blocked)

    assert at(5, 12, 0) in times and at(5, 12, 45) in times
    assert not {at(5, 12, m) for m in range(5, 41, 5)} & set(times)


def test_control_times_meet_a_blocked_window_at_one_instant_and_drop_the_control():
    touching_end = [(at(5, 12, 15), at(5, 12, 15))]  # the end of 12:00's window
    touching_start = [(at(5, 11, 59), at(5, 11, 59))]  # the start of 12:00's window

    assert at(5, 12, 0) not in control_times(D05, touching_end)
    assert at(5, 12, 0) not in control_times(D05, touching_start)


def test_blocked_windows_widen_incidents_and_abnormal_windows_by_the_margin_not_exclusions():
    incident = Incident(at(4, 12), "Tomcat01", "high CPU usage")
    exclusion = Exclusion(at(4, 14), at(4, 14, 30), "a-failure", ExclusionCategory.STRICT)
    abnormal = AbnormalWindow(at(4, 16), at(4, 16, 10), "IG02", "a-fault", "invented")

    found = blocked_windows([incident], [exclusion], [abnormal])

    assert found == [
        (incident.window_start - CONTROL_MARGIN, incident.window_end + CONTROL_MARGIN),
        (exclusion.window_start, exclusion.window_end),
        (at(4, 16) - CONTROL_MARGIN, at(4, 16, 10) + CONTROL_MARGIN),
    ]


@pytest.fixture
def nothing_opened(monkeypatch):
    monkeypatch.setattr(
        fit_family_calibration.S3Client, "from_config", Forbidden("the object store")
    )
    monkeypatch.setattr(fit_family_calibration.psycopg, "connect", Forbidden("the database"))


def args(start: str, end: str, version_id: str = "v1") -> list[str]:
    return ["--start-date", start, "--end-date", end, "--version-id", version_id]


def test_main_with_a_tuning_or_eval_day_exits_1_before_opening_anything(
    nothing_opened, monkeypatch
):
    records = capture(monkeypatch, fit_family_calibration.logger)

    assert main(args("2021-03-07", "2021-03-09")) == 1
    assert main(args("2021-03-23", "2021-03-23")) == 1

    refusal = " ".join(records)
    assert "2021-03-09 (tuning)" in refusal and "2021-03-23 (eval)" in refusal


def test_main_with_an_existing_version_exits_1_before_reading_bronze(monkeypatch):
    monkeypatch.setattr(
        fit_family_calibration.S3Client, "from_config", Forbidden("the object store")
    )
    monkeypatch.setattr(fit_family_calibration, "require_shelkyr_endpoints", lambda config: None)
    db = Answers(("family_calibration",))
    monkeypatch.setattr(fit_family_calibration.psycopg, "connect", lambda *a, **k: Connection(db))
    records = capture(monkeypatch, fit_family_calibration.logger)

    assert main(args("2021-03-04", "2021-03-07", "taken")) == 1
    assert "'taken' already exists" in " ".join(records)


@pytest.mark.parametrize(
    "argv",
    [
        ["--start-date", "2021-03-04", "--end-date", "2021-03-04"],
        ["--start-date", "2021-03-04", "--end-date", "2021-03-04", "--version-id", "Bad Id"],
    ],
)
def test_main_without_a_valid_version_id_stops_before_opening_anything(nothing_opened, argv):
    with pytest.raises(SystemExit) as stopped:
        main(argv)

    assert stopped.value.code == 2


def test_main_without_both_dates_or_with_the_end_first_stops(nothing_opened):
    with pytest.raises(SystemExit, match="--start-date and --end-date"):
        main(["--start-date", "2021-03-04", "--version-id", "v1"])
    with pytest.raises(SystemExit, match="before"):
        main(args("2021-03-05", "2021-03-04"))


def files(tmp_path, monkeypatch, abnormal: str = ABNORMAL) -> None:
    exclusions = tmp_path / "exclusions.toml"
    exclusions.write_text(NO_EXCLUSION, encoding="utf-8")
    monkeypatch.setattr(fit_family_calibration, "exclusions_path", lambda: exclusions)
    windows = tmp_path / "abnormal.toml"
    windows.write_text(abnormal, encoding="utf-8")
    monkeypatch.setattr(fit_family_calibration, "abnormal_windows_path", lambda: windows)


def cpu_rows(start: datetime, minutes: int) -> list[dict]:
    """Tomcat01's CPU each minute from `start`, a value cycling 0 to 6."""
    return [
        {
            **container(start + timedelta(minutes=m), "OSLinux-CPU_CPU_CPUCpuUtil"),
            "value": float(m % 7),
        }
        for m in range(minutes)
    ]


def test_main_dry_run_fits_and_logs_the_counts_but_writes_nothing(tmp_path, monkeypatch):
    s3 = S3Client.for_directory(tmp_path / "store")
    write_bronze(s3, "metric_container", D04, cpu_rows(at(4, 0), 180))
    write_bronze(s3, "trace_span", D04, [])
    write_bronze(s3, "log_service", D04, [])
    # An incident at 02:00: its window and margin block the controls from 01:15 on.
    write_labels(s3, D04, [label(at(4, 2), "Tomcat01", "high CPU usage")])
    files(tmp_path, monkeypatch)
    monkeypatch.setattr(fit_family_calibration.S3Client, "from_config", lambda config: s3)
    monkeypatch.setattr(fit_family_calibration, "require_shelkyr_endpoints", lambda config: None)
    db = Answers(None)
    monkeypatch.setattr(fit_family_calibration.psycopg, "connect", lambda *a, **k: Connection(db))
    records = capture(monkeypatch, fit_family_calibration.logger)

    assert main([*args("2021-03-04", "2021-03-04"), "--dry-run"]) == 0

    assert [params for _, params in db.statements] == [("v1",)]
    # From 01:00 to 23:40, 273 times; the incident's window widened by the margin,
    # [01:29, 02:45], removes 01:15 to 02:45 (19); IG02's abnormal window widened,
    # [11:30, 12:40], removes 11:15 to 12:40 (18).
    assert any("'controls': 236" in r and "'counters': 0" in r for r in records)


def test_main_with_no_control_time_exits_1_and_writes_nothing(tmp_path, monkeypatch):
    s3 = S3Client.for_directory(tmp_path / "store")
    for signal in ("metric_container", "trace_span", "log_service"):
        write_bronze(s3, signal, D04, [])
    write_labels(s3, D04, [])
    files(tmp_path, monkeypatch)
    whole_day = tmp_path / "exclusions.toml"
    whole_day.write_text(EXCLUSION_OF_THE_DAY, encoding="utf-8")
    monkeypatch.setattr(fit_family_calibration.S3Client, "from_config", lambda config: s3)
    monkeypatch.setattr(fit_family_calibration, "require_shelkyr_endpoints", lambda config: None)
    db = Answers(None)
    monkeypatch.setattr(fit_family_calibration.psycopg, "connect", lambda *a, **k: Connection(db))
    records = capture(monkeypatch, fit_family_calibration.logger)

    assert main([*args("2021-03-04", "2021-03-04"), "--dry-run"]) == 1
    assert "EmptySourceError" in " ".join(records)


def test_main_with_an_invalid_abnormal_window_file_exits_1_before_reading_bronze(
    tmp_path, monkeypatch
):
    s3 = S3Client.for_directory(tmp_path / "store")  # empty: a read would miss a partition
    files(tmp_path, monkeypatch, ABNORMAL.replace("2021-03-04", "2021-03-09"))
    monkeypatch.setattr(fit_family_calibration.S3Client, "from_config", lambda config: s3)
    monkeypatch.setattr(fit_family_calibration, "require_shelkyr_endpoints", lambda config: None)
    monkeypatch.setattr(
        fit_family_calibration.psycopg, "connect", lambda *a, **k: Connection(Answers(None))
    )
    records = capture(monkeypatch, fit_family_calibration.logger)

    assert main([*args("2021-03-04", "2021-03-04"), "--dry-run"]) == 1

    refusal = " ".join(records)
    assert "AbnormalWindowFileError" in refusal and "MissingPartitionError" not in refusal


def test_fit_counts_count_controls_per_day_of_the_dataset_series_and_counters():
    controls = pl.DataFrame(
        {
            "component": ["MG01", "MG01", "MG01", "Tomcat01", "Tomcat01"],
            "family": ["cpu", "cpu", "cpu", "heap", "cpu"],
            "wait_s": [180, 300, 180, 180, 180],
            "score": [1.0, 2.0, 3.0, 4.0, 5.0],
            # 03-05 00:30 UTC+8 is 03-04 16:30 UTC: counted on 03-05.
            "time": [at(4, 12), at(4, 12), at(5, 0, 30), at(5, 0, 30), at(5, 0, 30)],
        }
    )
    counters = pl.DataFrame({"component": ["Mysql01"], "series": ["x"]})

    assert fit_counts(controls, counters) == {
        "controls": 2,
        "controls_2021-03-04": 1,
        "controls_2021-03-05": 1,
        "control_series": 4,
        "control_scores": 5,
        "counters": 1,
    }


def test_fit_params_record_the_hand_values_waits_and_files(tmp_path, monkeypatch):
    files(tmp_path, monkeypatch)

    params = fit_params("v1", [D04, D05])

    assert params["kind"] == "family_calibration"
    assert params["payload_kinds"] == "family_controls.v1,counter_series.v1"
    assert params["days"] == "2021-03-04,2021-03-05"
    assert params["waits_s"] == "180,300,600"
    assert params["hand.p_abnormal"] == 0.01
    assert params["hand.reference_span_s"] == 3600.0
    assert params["version_id"] == "v1"
    assert params["lookback_s"] == 7200.0
    assert (params["window_before_t0_s"], params["window_after_t0_s"]) == (60.0, 900.0)
    assert len(params["exclusions_sha256"]) == 64
    assert len(params["abnormal_windows_sha256"]) == 64


def ramp(start: datetime, minutes: int) -> list[dict]:
    """Tomcat01's CPU each minute from `start`, rising by one each minute."""
    return [
        {**container(start + timedelta(minutes=m), "OSLinux-CPU_CPU_CPUCpuUtil"), "value": float(m)}
        for m in range(minutes)
    ]


def test_control_scores_of_several_times_are_each_time_scored_alone(tmp_path):
    s3 = S3Client.for_directory(tmp_path / "store")
    write_bronze(s3, "metric_container", D04, ramp(at(4, 0), 360))
    write_bronze(s3, "trace_span", D04, [])
    write_bronze(s3, "log_service", D04, [])
    first, second = at(4, 2), at(4, 3, 30)  # further apart than the reference hour
    counters = pl.DataFrame(schema=COUNTERS_SCHEMA)

    together = fit_family_calibration.control_scores(s3, [first, second], counters)
    alone = pl.concat(
        fit_family_calibration.control_scores(s3, [moment], counters) for moment in (first, second)
    )

    cpu = (pl.col("component") == "Tomcat01") & (pl.col("family") == "cpu")
    assert together.columns == ["component", "family", "wait_s", "score", "time"]
    assert (
        together.filter(cpu).sort("time", "wait_s").rows()
        == alone.filter(cpu).sort("time", "wait_s").rows()
    )
    assert together.filter(cpu).select("wait_s", "time").rows() == [
        (wait, moment) for moment in (first, second) for wait in (180, 300, 600)
    ]


INVENTED_URL = "postgresql://u:invented@127.0.0.1:25432/shelkyr"


@pytest.fixture
def writing(tmp_path, monkeypatch) -> SimpleNamespace:
    """A train day in bronze, the MLflow double, a database double; what is opened and
    written recorded."""
    monkeypatch.setenv("SHELKYR_DATABASE_URL", INVENTED_URL)
    get_config.cache_clear()
    s3 = S3Client.for_directory(tmp_path / "store")
    write_bronze(s3, "metric_container", D04, cpu_rows(at(4, 0), 180))
    write_bronze(s3, "trace_span", D04, [])
    write_bronze(s3, "log_service", D04, [])
    write_labels(s3, D04, [])
    files(tmp_path, monkeypatch)
    made = SimpleNamespace(opened=[], written=[], mlflow=FakeMlflow(), db=Answers(None))
    made.mlflow.set_tracking_uri = made.opened.append
    monkeypatch.setattr(fit_family_calibration, "mlflow", made.mlflow)
    monkeypatch.setattr(
        fit_family_calibration,
        "log_run_provenance",
        lambda v: made.mlflow.log_provenance(v) | {"git_sha": "abc", "git_dirty": "true"},
    )
    monkeypatch.setattr(fit_family_calibration.S3Client, "from_config", lambda config: s3)
    monkeypatch.setattr(fit_family_calibration, "require_shelkyr_endpoints", lambda config: None)

    def connect(url, **options):
        made.opened.append((url, options))
        return Connection(made.db)

    monkeypatch.setattr(fit_family_calibration.psycopg, "connect", connect)
    monkeypatch.setattr(fit_family_calibration, "write_version", lambda *c: made.written.append(c))
    return made


def test_main_fits_and_writes_the_version_under_its_mlflow_run(writing):
    assert main(args("2021-03-04", "2021-03-04", "cal-v9")) == 0

    assert writing.opened == [
        (INVENTED_URL, {"autocommit": True}),
        get_config().mlflow_tracking_uri,
    ]
    fake = writing.mlflow
    assert (fake.experiment, fake.run_name, fake.ended) == ("normal-state", "cal-v9", "FINISHED")
    assert fake.tags == {"normal_state_version": "cal-v9"}
    assert fake.params["version_id"] == "cal-v9"
    assert fake.params["dataset_version"] == fit_family_calibration.DATASET_VERSION
    # 273 times from 01:00 to 23:40; IG02's abnormal window widened removes 18.
    assert fake.metrics["controls"] == 255.0
    controls = fake.artifacts[fit_family_calibration.CONTROLS_ARTIFACT]["controls"]
    assert len(controls) == 255 and controls == sorted(controls)
    [(connection, version, rows)] = writing.written
    assert connection is writing.db
    assert version == NormalStateVersion("cal-v9", "family_calibration", (D04,), "abc.dirty")
    assert {row[0] for row in rows} == {"cal-v9"}
    assert ("Tomcat01", "cpu@300s") in {(row[1], row[2]) for row in rows}


def test_fit_with_a_lookback_reaching_a_day_not_of_train_raises_before_reading(
    tmp_path, monkeypatch
):
    # Were 03-03 a tuning day, the first control of 03-04 (at midnight, a day before it in
    # the dataset) would read two hours of it: refused, before any bronze is read.
    from scoring.day_roles import DAY_ROLES, DayRole, TrainDaysOnlyError

    monkeypatch.setitem(DAY_ROLES, date(2021, 3, 3), DayRole.TUNING)
    s3 = S3Client.for_directory(tmp_path / "store")  # no bronze: a read would miss it
    write_labels(s3, D04, [])
    files(tmp_path, monkeypatch)

    with pytest.raises(TrainDaysOnlyError, match="2021-03-03"):
        fit_family_calibration.fit(s3, [D04])
