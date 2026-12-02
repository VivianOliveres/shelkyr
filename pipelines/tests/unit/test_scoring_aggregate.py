"""The aggregation command (`just aggregate`): its arguments, its exit codes, and what it
opens. The result itself is tested in `test_scoring_experiment_result.py`."""

import contextlib
import logging
import os
import subprocess
import sys
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from replayer_bronze import REPO, capture

import scoring.aggregate as cli
from config import load_config
from replayer.isolation import ForeignEndpointError
from scoring.aggregate import EXIT_FAILED, EXPECTED_ERRORS, parse_request
from scoring.catalogue import render
from scoring.day_roles import EVAL_DAYS_FLAG, EvalDaysNotGrantedError
from scoring.experiment_result import (
    ExcludedExperimentError,
    MissingRunsError,
    MixedBuildsError,
    ResultRequest,
)
from scoring.scenarios import Scenario, ScenarioKind

FIXED_RATE = str(REPO / "experiments" / "fixed-rate-15min.toml")
LEAKY = str(REPO / "experiments" / "fixed-rate-30min-from-start.toml")
DAY = datetime(2021, 3, 12).date()
FIRST = Scenario(
    "2021-03-12-01",
    ScenarioKind.INCIDENT,
    DAY,
    datetime(2021, 3, 12, 1, 42, tzinfo=UTC),
    datetime(2021, 3, 12, 2, 32, tzinfo=UTC),
    1,
    False,
)
SECOND = Scenario(
    "2021-03-12-02",
    ScenarioKind.INCIDENT,
    DAY,
    datetime(2021, 3, 12, 4, tzinfo=UTC),
    datetime(2021, 3, 12, 5, tzinfo=UTC),
    1,
    False,
)
WHOLE_DAY = Scenario(
    "2021-03-12-day",
    ScenarioKind.DAY,
    DAY,
    datetime(2021, 3, 11, 16, tzinfo=UTC),
    datetime(2021, 3, 12, 16, tzinfo=UTC),
    2,
    False,
)
OWN_URL = "postgresql://u:invented-pw@127.0.0.1:25432/shelkyr"
OWN = {
    "SHELKYR_DATABASE_URL": OWN_URL,
    "SHELKYR_S3_ACCESS_KEY_ID": "invented-id",
    "SHELKYR_S3_SECRET_ACCESS_KEY": "invented-secret",
}


@pytest.fixture(autouse=True)
def catalogue(tmp_path, monkeypatch):
    path = tmp_path / "bank.toml"
    path.write_text(render([WHOLE_DAY, FIRST, SECOND]), encoding="utf-8")
    monkeypatch.setattr(cli, "catalogue_path", lambda: path)
    return path


def test_parse_request_reads_the_experiment_and_the_scenarios_in_order():
    request = parse_request([FIXED_RATE, "2021-03-12-02", "2021-03-12-01"])

    assert request.experiment.name == "fixed-rate-15min"
    assert request.scenarios == (SECOND, FIRST)
    assert request.allow_excluded is False
    assert request.allow_mixed_builds is False


def test_parse_request_days_gives_the_day_scenarios():
    assert parse_request([FIXED_RATE, "days"]).scenarios == (WHOLE_DAY,)


def test_parse_request_with_allow_excluded_asks_for_it():
    assert parse_request([LEAKY, "2021-03-12-01", "--allow-excluded"]).allow_excluded is True


def test_parse_request_with_the_eval_grant_asks_for_it():
    assert parse_request([FIXED_RATE, "days", EVAL_DAYS_FLAG]).eval_days_granted is True
    assert parse_request([FIXED_RATE, "days"]).eval_days_granted is False


def test_parse_request_with_allow_mixed_builds_asks_for_it():
    request = parse_request([FIXED_RATE, "2021-03-12-01", "--allow-mixed-builds"])

    assert (request.allow_mixed_builds, request.allow_excluded) == (True, False)


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        ([FIXED_RATE], "the following arguments are required: SCENARIO"),
        ([FIXED_RATE, "2021-03-12-09"], "No scenario '2021-03-12-09' in the catalogue"),
        ([FIXED_RATE, "2021-03-12-01", "2021-03-12-01"], "['2021-03-12-01'] named twice"),
        (["missing.toml", "2021-03-12-01"], "Experiment file missing.toml does not exist"),
        (
            [FIXED_RATE, "days", "2021-03-12-02"],
            "2021-03-12-day [2021-03-11T16:00:00+00:00, 2021-03-12T16:00:00+00:00) and "
            "2021-03-12-02 [2021-03-12T04:00:00+00:00, 2021-03-12T05:00:00+00:00) overlap",
        ),
    ],
)
def test_parse_request_refused_exits_2_naming_the_problem(argv, message, capsys):
    with pytest.raises(SystemExit) as stopped:
        parse_request(argv)

    err = capsys.readouterr().err
    assert stopped.value.code == 2
    assert err.startswith("usage: scoring.aggregate ")
    assert message in err


def test_parse_request_help_shows_the_module_documentation(capsys):
    with pytest.raises(SystemExit):
        parse_request(["--help"])

    shown = capsys.readouterr().out
    assert "    just aggregate experiments/NAME.toml train\n" in shown
    assert "--allow-excluded" in shown
    assert "--eval-days-granted-by-owner" in shown


@pytest.fixture
def records(monkeypatch) -> list[logging.LogRecord]:
    """The records of the command's logger, with their exception info."""
    seen: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = seen.append  # type: ignore[method-assign]
    monkeypatch.setattr(cli.logger, "handlers", [*cli.logger.handlers, handler])
    monkeypatch.setattr(cli.logger, "isEnabledFor", lambda level: True)
    return seen


def test_the_refusals_of_the_result_are_expected_errors():
    refusals = {MissingRunsError, ExcludedExperimentError, MixedBuildsError, ForeignEndpointError}
    assert refusals <= set(EXPECTED_ERRORS)


@pytest.mark.parametrize("error_class", EXPECTED_ERRORS)
def test_main_on_an_expected_error_logs_one_line_without_a_traceback(
    monkeypatch, records, error_class
):
    def refused(request: object, config: object) -> None:
        raise error_class("invented reason. Expected a fix")

    monkeypatch.setattr(cli, "get_config", lambda: load_config(OWN))
    monkeypatch.setattr(cli, "aggregate", refused)

    assert cli.main([FIXED_RATE, "2021-03-12-01"]) == EXIT_FAILED == 1
    assert [(r.getMessage(), r.levelno, r.exc_info) for r in records] == [
        (
            f"Aggregation refused by {error_class.__name__}: invented reason. Expected a fix",
            logging.ERROR,
            None,
        )
    ]


def test_main_on_an_unexpected_error_lets_it_raise(monkeypatch, records):
    def bug(request: object, config: object) -> None:
        raise KeyError("x")

    monkeypatch.setattr(cli, "get_config", lambda: load_config(OWN))
    monkeypatch.setattr(cli, "aggregate", bug)

    with pytest.raises(KeyError):
        cli.main([FIXED_RATE, "2021-03-12-01"])
    assert records == []


def test_main_aggregates_the_parsed_request_with_the_process_configuration(monkeypatch):
    seen = []
    config = load_config(OWN)
    monkeypatch.setattr(cli, "get_config", lambda: config)
    monkeypatch.setattr(cli, "aggregate", lambda request, cfg: seen.append((request, cfg)))

    assert cli.main([FIXED_RATE, "2021-03-12-01"]) == 0
    assert seen == [(parse_request([FIXED_RATE, "2021-03-12-01"]), config)]


@pytest.fixture
def opened(monkeypatch) -> dict[str, list]:
    """The clients `open_clients` creates, replaced by recorders of their arguments."""
    made: dict[str, list] = {"mlflow": [], "db": [], "s3": []}

    def connect(url: str, **options: object) -> contextlib.AbstractContextManager[str]:
        made["db"].append((url, options))
        return contextlib.nullcontext("db")

    monkeypatch.setattr(cli, "mlflow", SimpleNamespace(set_tracking_uri=made["mlflow"].append))
    monkeypatch.setattr(cli, "psycopg", SimpleNamespace(connect=connect))
    monkeypatch.setattr(cli.S3Client, "from_config", lambda c: made["s3"].append(c) or "s3")
    return made


def test_aggregate_computes_on_the_opened_clients_logs_and_prints_the_table(monkeypatch, opened):
    config = load_config(OWN)
    computed = []
    monkeypatch.setattr(
        cli, "compute_result", lambda db, s3, request: computed.append((db, s3, request)) or "r"
    )
    monkeypatch.setattr(cli, "log_result", lambda result: f"run-of-{result}")
    monkeypatch.setattr(cli, "render_table", lambda result: f"table of {result}")
    logged = capture(monkeypatch, cli.logger)
    request = parse_request([FIXED_RATE, "2021-03-12-01"])

    assert cli.aggregate(request, config) == "run-of-r"

    assert computed == [("db", "s3", request)]
    assert opened == {
        "mlflow": ["http://127.0.0.1:25000"],
        "db": [(OWN_URL, {"autocommit": True})],
        "s3": [config],
    }
    assert logged == ["Result logged to MLflow run run-of-r:\ntable of r"]


def test_aggregate_of_an_excluded_experiment_refuses_before_any_client_opens(opened):
    request = ResultRequest(parse_request([LEAKY, "2021-03-12-01"]).experiment, (FIRST,))

    with pytest.raises(ExcludedExperimentError):
        cli.aggregate(request, load_config(OWN))

    assert opened == {"mlflow": [], "db": [], "s3": []}


def test_aggregate_with_a_foreign_endpoint_refuses_before_any_client_opens(opened):
    config = load_config(OWN | {"SHELKYR_KAFKA_BOOTSTRAP_SERVERS": "127.0.0.1:9092"})

    with pytest.raises(ForeignEndpointError):
        cli.aggregate(parse_request([FIXED_RATE, "2021-03-12-01"]), config)

    assert opened == {"mlflow": [], "db": [], "s3": []}


def test_aggregate_of_an_excluded_experiment_exits_1_with_one_line_and_no_traceback():
    """The real process, as the shell sees it: stderr and the exit code."""
    env = {
        "PATH": os.environ.get("PATH", ""),
        "SHELKYR_DATABASE_URL": "postgresql://u:invented-pw@db.example:5432/shelkyr",
        "MLFLOW_DISABLE_AGENT_HINT": "1",
    }
    done = subprocess.run(
        [sys.executable, "-m", "scoring.aggregate", LEAKY, "2021-03-04-02"],
        cwd=REPO / "pipelines" / "src",
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert done.returncode == 1
    assert "Traceback" not in done.stderr
    lines = done.stderr.strip().splitlines()
    assert len(lines) == 1
    assert "Aggregation refused by ExcludedExperimentError: Experiment " in lines[0]
    assert "invented-pw" not in done.stderr


def test_aggregate_of_an_excluded_experiment_asked_for_computes_it(monkeypatch, opened):
    computed = []
    monkeypatch.setattr(cli, "compute_result", lambda db, s3, r: computed.append(r) or "r")
    monkeypatch.setattr(cli, "log_result", lambda result: "run")
    monkeypatch.setattr(cli, "render_table", lambda result: "table")
    request = parse_request([LEAKY, "2021-03-12-01", "--allow-excluded"])

    assert cli.aggregate(request, load_config(OWN)) == "run"
    assert computed == [request]


EVAL_SCENARIO = Scenario(
    "2021-03-23-02",
    ScenarioKind.INCIDENT,
    datetime(2021, 3, 23).date(),
    datetime(2021, 3, 22, 22, 12, tzinfo=UTC),
    datetime(2021, 3, 22, 23, 2, tzinfo=UTC),
    1,
    False,
)


def test_aggregate_of_an_eval_scenario_refuses_before_any_client_opens(opened):
    experiment = parse_request([FIXED_RATE, "2021-03-12-01"]).experiment
    request = ResultRequest(experiment, (FIRST, EVAL_SCENARIO))

    with pytest.raises(EvalDaysNotGrantedError, match="^2021-03-23-02: scenario"):
        cli.aggregate(request, load_config(OWN))

    assert opened == {"mlflow": [], "db": [], "s3": []}


def test_aggregate_of_an_eval_scenario_granted_computes_it(monkeypatch, opened):
    computed = []
    monkeypatch.setattr(cli, "compute_result", lambda db, s3, r: computed.append(r) or "r")
    monkeypatch.setattr(cli, "log_result", lambda result: "run")
    monkeypatch.setattr(cli, "render_table", lambda result: "table")
    experiment = parse_request([FIXED_RATE, "2021-03-12-01"]).experiment
    request = ResultRequest(experiment, (EVAL_SCENARIO,), eval_days_granted=True)

    assert cli.aggregate(request, load_config(OWN)) == "run"
    assert computed == [request]


def test_aggregate_of_the_days_exits_1_with_one_line_naming_the_eval_scenarios():
    """The real process on the committed catalogue: `days` holds the eval days."""
    env = {
        "PATH": os.environ.get("PATH", ""),
        "SHELKYR_DATABASE_URL": "postgresql://u:invented-pw@db.example:5432/shelkyr",
        "MLFLOW_DISABLE_AGENT_HINT": "1",
    }
    done = subprocess.run(
        [sys.executable, "-m", "scoring.aggregate", FIXED_RATE, "days"],
        cwd=REPO / "pipelines" / "src",
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert done.returncode == 1
    assert "Traceback" not in done.stderr
    lines = done.stderr.strip().splitlines()
    assert len(lines) == 1
    assert (
        "Aggregation refused by EvalDaysNotGrantedError: 2021-03-23-day, 2021-03-24-day, "
        "2021-03-25-day: scenario(s) of an eval day. Scoring the eval days is the owner's decision"
    ) in lines[0]
    assert "invented-pw" not in done.stderr
