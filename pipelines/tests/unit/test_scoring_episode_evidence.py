"""The episode evidence command (`scoring.episode_evidence`): its refusal of a day outside the
dataset, and the files it writes from real Parquet under `tmp_path` (the final artifact)."""

import logging
from datetime import date, timedelta
from types import SimpleNamespace

import polars as pl
import pytest
from replayer_bronze import at
from scoring_episodes import D09, write_night
from scoring_labels import label, write_labels

from scoring.day_roles import DAY_ROLES
from scoring.episode_cases import MINUTE, minute_grid
from scoring.episode_evidence import (
    NOISY_SHARE,
    UnknownDayError,
    first_lead,
    main,
    require_dataset_days,
    run,
    table_minutes,
)
from storage.s3_client import S3Client

ONE = timedelta(minutes=1)


def test_require_dataset_days_refuses_a_day_outside_the_dataset_naming_it():
    with pytest.raises(UnknownDayError, match=r"\['2021-03-08'\]"):
        require_dataset_days([D09, date(2021, 3, 8)])


def test_require_dataset_days_takes_every_role_sorted_once():
    tuning, eval_day = date(2021, 3, 10), date(2021, 3, 23)

    assert require_dataset_days([eval_day, D09, tuning, D09]) == [D09, tuning, eval_day]


def test_main_with_a_day_outside_the_dataset_exits_1_before_reading(caplog):
    with caplog.at_level(logging.ERROR, logger="scoring.episode_evidence"):
        assert main(["2021-03-08"]) == 1

    assert "UnknownDayError" in caplog.text


def write_labels_of_every_day(s3: S3Client) -> None:
    """The labels partitions of the ten days, one incident 20 min before the 03-09 case."""
    for day in DAY_ROLES:
        rows = [label(at(8, 23, 40), "Tomcat01", "high CPU usage")] if day == D09 else []
        write_labels(s3, day, rows)


def test_run_writes_the_evidence_with_the_roles_on_its_first_line(tmp_path):
    s3 = S3Client.for_directory(tmp_path / "lake")
    write_night(s3)
    write_labels_of_every_day(s3)

    paths = run(s3, [D09], tmp_path / "out")

    assert sorted(path.name for path in paths) == [
        "cases.csv", "evidence.md", "incidents.csv", "minutes.csv", "silences.csv",
        "telemetry.csv",
    ]  # fmt: skip
    page = (tmp_path / "out" / "evidence.md").read_text(encoding="utf-8")
    assert page.splitlines()[0].startswith("Day roles: train, tuning and eval (2021-03-09).")
    assert "## 2021-03-08-2359: strict, 2021-03-09 (tuning)" in page
    cases = pl.read_csv(tmp_path / "out" / "cases.csv")
    assert cases.select("case", "role", "category", "proposal_start").rows() == [
        ("2021-03-08-2359", "tuning", "strict", "2021-03-08 23:58")
    ]
    incidents = pl.read_csv(tmp_path / "out" / "incidents.csv")
    assert incidents.select("t0", "window_ends_before_span_min").rows() == [
        ("2021-03-08 23:40", 4.0)
    ]


def spans(*rows: tuple[str, float | None, float | None]) -> SimpleNamespace:
    return SimpleNamespace(
        telemetry_spans=[
            {"series": name, "lead_min": lead, "reference_off_share": noise}
            for name, lead, noise in rows
        ]
    )


def test_first_lead_ignores_a_series_too_often_off_in_its_reference():
    case = spans(("noisy", 30.0, NOISY_SHARE + 0.05), ("threads", 6.0, NOISY_SHARE), ("x", 2.0, 0))

    assert first_lead(case) == "threads 6 min"
    assert first_lead(spans(("noisy", 30.0, 0.5), ("late", -2.0, 0.0))) == ""


def test_table_minutes_of_a_long_case_shows_its_onset_and_recovery_only():
    span = (at(9, 0), at(9, 10))
    grid = minute_grid((at(8, 23, 30), at(9, 10, 30)))
    kpi = SimpleNamespace(span=span, minutes=grid)
    case = SimpleNamespace(kpi=kpi, telemetry=grid.with_columns(spans=pl.lit(1.0)))

    shown = table_minutes(case)[MINUTE].to_list()

    assert shown[0] == at(8, 23, 45)
    assert shown[-1] == at(9, 10, 14)
    assert at(9, 0, 19) in shown
    assert at(9, 0, 20) not in shown
    assert at(9, 9, 40) in shown
    assert len(shown) == 35 + 35
