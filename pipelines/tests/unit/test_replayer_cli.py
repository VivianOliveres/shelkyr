import contextlib
import functools
import importlib
import inspect
import logging
import os
import pkgutil
import signal
import subprocess
import sys
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from replayer_bronze import REPO, capture

import replayer
import replayer.__main__ as cli
import scoring
import storage
from config import load_config
from replayer.__main__ import EXIT_FAILED, EXPECTED_ERRORS, parse_request
from replayer.contract import WireFormatError
from replayer.experiment import ExperimentFileError
from replayer.isolation import ForeignEndpointError
from replayer.replay import ReplayResult, ReplayTerminated, ScoredRunWithoutScenarioError, Stack
from replayer.run_registry import RunStatus
from replayer.wait import DETECTOR, WAIT_TIMEOUT_S, FetchError, Service
from scoring.catalogue import CatalogueError, render
from scoring.day_roles import (
    EVAL_DAYS_FLAG,
    DayRoleError,
    EvalDaysNotGrantedError,
    TrainDaysOnlyError,
)
from scoring.detection import (
    MixedExclusionsError,
    OverlappingExclusionsError,
    OverlappingWindowsError,
)
from scoring.episode_evidence import UnknownDayError
from scoring.experiment_result import ExcludedExperimentError, MissingRunsError, MixedBuildsError
from scoring.replay_run import ScoringRunMismatchError, check_replay_window, score_replay_run
from scoring.root_cause import TooManyCandidatesError, UnknownLabelError
from scoring.scenarios import Scenario, ScenarioError, ScenarioKind
from storage.datasets import DatasetContractError

# Has a [detector] section: its runs are scored.
SKELETON = str(REPO / "experiments" / "skeleton.toml")
WINDOW = ["--start", "2021-03-04T10:00:00+08:00", "--end", "2021-03-04T11:00:00+08:00"]


@pytest.fixture
def publish_only(tmp_path) -> str:
    """An experiment file with no service under test: a window given by hand is allowed."""
    path = tmp_path / "publish-only.toml"
    path.write_text("# No [detector] section.\n", encoding="utf-8")
    return str(path)


def test_parse_request_reads_the_experiment_and_the_window(publish_only):
    request = parse_request([publish_only, *WINDOW])

    assert request.experiment.name == "publish-only"
    assert request.window.start == datetime(2021, 3, 4, 2, tzinfo=UTC)
    assert request.window.end == datetime(2021, 3, 4, 3, tzinfo=UTC)
    assert request.speed is None
    assert request.wait_timeout_s == WAIT_TIMEOUT_S


def test_parse_request_with_a_wait_timeout_reads_the_seconds(publish_only):
    assert parse_request([publish_only, *WINDOW, "--wait-timeout", "90"]).wait_timeout_s == 90.0


@pytest.mark.parametrize("seconds", ["0", "-5", "soon", "nan", "inf"])
def test_parse_request_with_a_wait_timeout_not_positive_and_finite_exits_naming_it(seconds, capsys):
    with pytest.raises(SystemExit):
        parse_request([SKELETON, *WINDOW, "--wait-timeout", seconds])

    assert f"Wait timeout '{seconds}': expected a positive number of seconds" in (
        capsys.readouterr().err
    )


def test_parse_request_with_speed_reads_the_factor(publish_only):
    assert parse_request([publish_only, *WINDOW, "--speed", "60"]).speed == 60.0


@pytest.mark.parametrize("speed", ["0", "-2", "fast", "nan", "inf"])
def test_parse_request_with_a_speed_not_positive_and_finite_exits_naming_it(speed, capsys):
    with pytest.raises(SystemExit):
        parse_request([SKELETON, *WINDOW, "--speed", speed])

    assert f"Replay speed '{speed}'" in capsys.readouterr().err


def test_parse_request_with_a_naive_start_exits_with_the_fix(capsys):
    with pytest.raises(SystemExit):
        parse_request([SKELETON, "--start", "2021-03-04T10:00:00", *WINDOW[2:]])

    assert "no UTC offset" in capsys.readouterr().err


def test_parse_request_with_a_speed_below_one_slows_the_replay_down(publish_only):
    assert parse_request([publish_only, *WINDOW, "--speed", "0.5"]).speed == 0.5


def test_parse_request_without_start_exits_naming_the_program(capsys):
    with pytest.raises(SystemExit):
        parse_request([SKELETON, *WINDOW[2:]])

    err = capsys.readouterr().err
    assert "replayer: error: No window: expected --scenario NAME" in err
    assert err.startswith("usage: replayer ")


def test_parse_request_help_shows_the_module_documentation_as_written(capsys):
    with pytest.raises(SystemExit):
        parse_request(["--help"])

    shown = capsys.readouterr().out
    assert "    just replay experiments/NAME.toml \\\n" in shown
    assert "and its run is scored: it replays a scenario, and `--start`/`--end` are\n" in shown
    assert "--speed SPEED" in shown
    assert "--wait-timeout SECONDS" in shown
    assert "--scenario NAME" in shown
    assert "and score the run against the labelled incidents" in shown


def test_parse_request_with_a_bound_below_the_millisecond_exits_naming_it(capsys):
    with pytest.raises(SystemExit):
        parse_request([SKELETON, "--start", "2021-03-04T10:00:00.0005+08:00", *WINDOW[2:]])

    assert "finer than the millisecond" in capsys.readouterr().err


def test_parse_request_with_end_before_start_exits_naming_both(capsys):
    with pytest.raises(SystemExit):
        parse_request([SKELETON, "--start", WINDOW[3], "--end", WINDOW[1]])

    assert "not after its start" in capsys.readouterr().err


def test_parse_request_with_a_broken_experiment_file_exits_naming_it(tmp_path, capsys):
    path = tmp_path / "broken.toml"
    path.write_text("[detector\n")

    with pytest.raises(SystemExit):
        parse_request([str(path), *WINDOW])

    assert "broken.toml" in capsys.readouterr().err


OWN_URL = "postgresql://u:invented-pw@127.0.0.1:25432/shelkyr"
OWN = {
    "SHELKYR_DATABASE_URL": OWN_URL,
    "SHELKYR_S3_ACCESS_KEY_ID": "invented-id",
    "SHELKYR_S3_SECRET_ACCESS_KEY": "invented-secret",
}


@pytest.fixture
def clients(monkeypatch) -> dict[str, list]:
    """Every client `open_stack` creates, replaced by a recorder of its arguments."""
    made: dict[str, list] = {name: [] for name in ("mlflow", "admin", "registry", "db", "s3")}
    made["producer"] = []

    def connect(url: str, **options: object) -> contextlib.AbstractContextManager[str]:
        made["db"].append((url, options))
        return contextlib.nullcontext("db")

    monkeypatch.setattr(cli, "mlflow", SimpleNamespace(set_tracking_uri=made["mlflow"].append))
    monkeypatch.setattr(cli, "AdminClient", lambda conf: made["admin"].append(conf) or "admin")
    monkeypatch.setattr(
        cli, "SchemaRegistryClient", lambda conf: made["registry"].append(conf) or "registry"
    )
    monkeypatch.setattr(cli, "psycopg", SimpleNamespace(connect=connect))
    monkeypatch.setattr(
        cli.S3Client, "from_config", lambda config: made["s3"].append(config) or "s3"
    )
    monkeypatch.setattr(
        cli, "ReplayProducer", lambda servers: made["producer"].append(servers) or "producer"
    )
    return made


def test_open_stack_with_a_foreign_endpoint_raises_before_any_client_exists(clients):
    config = load_config(OWN | {"SHELKYR_KAFKA_BOOTSTRAP_SERVERS": "127.0.0.1:9092"})

    with pytest.raises(ForeignEndpointError), cli.open_stack(config):
        pass

    assert clients == {name: [] for name in clients}


def test_open_stack_opens_each_client_on_its_configured_endpoint(clients):
    config = load_config(OWN)

    with cli.open_stack(config) as stack:
        assert stack == Stack(
            s3="s3",
            admin="admin",
            registry="registry",
            producer="producer",
            db="db",
            detector=Service(DETECTOR, "http://127.0.0.1:28090"),
            check=stack.check,
            score=stack.score,
        )
        # The window check and the scoring, bound to this stack's database and object store.
        assert isinstance(stack.check, functools.partial)
        assert (stack.check.func, stack.check.args) == (check_replay_window, ("s3",))
        assert isinstance(stack.score, functools.partial)
        assert (stack.score.func, stack.score.args) == (score_replay_run, ("db", "s3"))

    assert clients == {
        "mlflow": ["http://127.0.0.1:25000"],
        "admin": [{"bootstrap.servers": "127.0.0.1:29092"}],
        "registry": [{"url": "http://127.0.0.1:28081"}],
        "db": [(OWN_URL, {"autocommit": True})],
        "s3": [config],
        "producer": ["127.0.0.1:29092"],
    }


def test_replay_runs_the_request_on_the_opened_stack(clients, monkeypatch, publish_only):
    seen = []
    result = ReplayResult("run-1", {}, 1.0, RunStatus.DONE, {DETECTOR: "v"}, None)
    monkeypatch.setattr(
        cli, "run_replay", lambda request, stack: seen.append((request, stack)) or result
    )
    request = parse_request([publish_only, *WINDOW])

    assert cli.replay(request, load_config(OWN)) is result
    ((seen_request, stack),) = seen
    detector = Service(DETECTOR, "http://127.0.0.1:28090")
    clients = Stack("s3", "admin", "registry", "producer", "db", detector, stack.check, stack.score)
    assert (seen_request, stack) == (request, clients)


def test_main_replays_the_parsed_request_with_the_process_configuration(monkeypatch, publish_only):
    seen = []
    config = load_config(OWN)
    monkeypatch.setattr(cli, "get_config", lambda: config)
    monkeypatch.setattr(
        cli,
        "replay",
        lambda request, cfg: (
            seen.append((request, cfg)) or ReplayResult("r", {}, 0, RunStatus.PUBLISHED, {}, None)
        ),
    )
    records = capture(monkeypatch, cli.logger)

    assert cli.main([publish_only, *WINDOW]) == 0
    ((request, used),) = seen
    assert (request, used) == (parse_request([publish_only, *WINDOW]), config)
    assert records == ["Replay run id: r, status published"]


def test_main_on_sigterm_exits_with_the_conventional_code(monkeypatch, publish_only):
    def terminated(request: object, config: object) -> None:
        raise ReplayTerminated("Signal 15 received: the replay stops")

    monkeypatch.setattr(cli, "get_config", lambda: load_config(OWN))
    monkeypatch.setattr(cli, "replay", terminated)
    records = capture(monkeypatch, cli.logger)

    assert cli.main([publish_only, *WINDOW]) == 128 + signal.SIGTERM
    assert records == ["Signal 15 received: the replay stops. The replay run is marked failed"]


SCENARIO = Scenario(
    "2021-03-12-01",
    ScenarioKind.INCIDENT,
    datetime(2021, 3, 12).date(),
    datetime(2021, 3, 12, 1, 42, tzinfo=UTC),
    datetime(2021, 3, 12, 2, 32, tzinfo=UTC),
    1,
    False,
)


@pytest.fixture
def catalogue(tmp_path, monkeypatch):
    path = tmp_path / "bank.toml"
    path.write_text(render([SCENARIO]), encoding="utf-8")
    monkeypatch.setattr(cli, "catalogue_path", lambda: path)
    return path


def test_parse_request_with_a_scenario_takes_its_window_from_the_catalogue(catalogue):
    request = parse_request([SKELETON, "--scenario", "2021-03-12-01"])

    assert request.scenario == SCENARIO
    assert request.window == SCENARIO.window


def test_parse_request_with_a_scenario_and_a_bound_exits_naming_both(catalogue, capsys):
    with pytest.raises(SystemExit):
        parse_request([SKELETON, "--scenario", "2021-03-12-01", WINDOW[0], WINDOW[1]])

    assert "--scenario 2021-03-12-01 gives the window: drop --start and --end" in (
        capsys.readouterr().err
    )


def test_parse_request_with_an_unknown_scenario_exits_naming_it(catalogue, capsys):
    with pytest.raises(SystemExit):
        parse_request([SKELETON, "--scenario", "2021-03-12-09"])

    assert "No scenario '2021-03-12-09'" in capsys.readouterr().err


@pytest.mark.parametrize("bounds", [[], WINDOW[:2], WINDOW[2:]])
def test_parse_request_without_a_scenario_or_both_bounds_exits(bounds, capsys):
    with pytest.raises(SystemExit):
        parse_request([SKELETON, *bounds])

    assert "No window: expected --scenario NAME, or both --start and --end" in (
        capsys.readouterr().err
    )


def test_parse_request_by_hand_has_no_scenario(publish_only):
    assert parse_request([publish_only, *WINDOW]).scenario is None


def test_parse_request_of_an_experiment_under_test_by_hand_exits_naming_its_section(capsys):
    with pytest.raises(SystemExit):
        parse_request([SKELETON, *WINDOW])

    err = capsys.readouterr().err
    assert err.startswith("usage: replayer ")
    assert (
        "replayer: error: Experiment skeleton has a [detector] section: its run is scored, and "
        "a scored run replays a scenario. Pass --scenario NAME instead of --start and --end"
    ) in err


def test_main_of_an_experiment_under_test_by_hand_exits_before_reading_the_configuration(
    monkeypatch,
):
    touched = []
    monkeypatch.setattr(cli, "get_config", lambda: touched.append("config"))
    monkeypatch.setattr(cli, "replay", lambda request, config: touched.append("replay"))

    with pytest.raises(SystemExit):
        cli.main([SKELETON, *WINDOW])

    assert touched == []


def test_parse_request_of_a_publish_only_experiment_with_a_scenario_takes_it(
    catalogue, publish_only
):
    request = parse_request([publish_only, "--scenario", "2021-03-12-01"])

    assert (request.scenario, request.window) == (SCENARIO, SCENARIO.window)


EVAL_SCENARIO = Scenario(
    "2021-03-23-02",
    ScenarioKind.INCIDENT,
    datetime(2021, 3, 23).date(),
    datetime(2021, 3, 22, 22, 12, tzinfo=UTC),
    datetime(2021, 3, 22, 23, 2, tzinfo=UTC),
    1,
    False,
)


@pytest.fixture
def with_eval(tmp_path, monkeypatch):
    path = tmp_path / "bank.toml"
    path.write_text(render([SCENARIO, EVAL_SCENARIO]), encoding="utf-8")
    monkeypatch.setattr(cli, "catalogue_path", lambda: path)
    return path


@pytest.mark.parametrize("experiment", ["scored", "publish-only"])
def test_parse_request_of_an_eval_scenario_without_the_grant_raises_naming_it(
    with_eval, publish_only, experiment
):
    path = SKELETON if experiment == "scored" else publish_only

    with pytest.raises(EvalDaysNotGrantedError, match="^2021-03-23-02: scenario"):
        parse_request([path, "--scenario", "2021-03-23-02"])


def test_parse_request_of_an_eval_scenario_granted_marks_the_scored_run(with_eval, publish_only):
    granted = [EVAL_DAYS_FLAG, "--scenario", "2021-03-23-02"]

    assert parse_request([SKELETON, *granted]).eval_days_scored is True
    # A publish-only run scores nothing.
    assert parse_request([publish_only, *granted]).eval_days_scored is False


def test_parse_request_of_a_train_scenario_granted_is_no_eval_run(with_eval):
    request = parse_request([SKELETON, EVAL_DAYS_FLAG, "--scenario", "2021-03-12-01"])

    assert request.eval_days_scored is False


def test_main_of_an_eval_scenario_exits_1_before_reading_the_configuration(
    monkeypatch, with_eval, records
):
    touched = []
    monkeypatch.setattr(cli, "get_config", lambda: touched.append("config"))
    monkeypatch.setattr(cli, "replay", lambda request, config: touched.append("replay"))

    assert cli.main([SKELETON, "--scenario", "2021-03-23-02"]) == EXIT_FAILED

    assert touched == []
    assert [(r.getMessage().split(":")[0], r.exc_info) for r in records] == [
        ("Replay stopped by EvalDaysNotGrantedError", None)
    ]


def test_replayer_of_an_eval_scenario_exits_1_with_one_line_and_no_traceback():
    """The real process on the committed catalogue, with no configuration at all."""
    env = {"PATH": os.environ.get("PATH", ""), "MLFLOW_DISABLE_AGENT_HINT": "1"}
    done = subprocess.run(
        [sys.executable, "-m", "replayer", SKELETON, "--scenario", "2021-03-23-day"],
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
    assert "Replay stopped by EvalDaysNotGrantedError: 2021-03-23-day: scenario(s)" in lines[0]
    assert "owner's decision" in lines[0]


@pytest.fixture
def records(monkeypatch) -> list[logging.LogRecord]:
    """The records of the CLI's logger, with their exception info."""
    seen: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = seen.append  # type: ignore[method-assign]
    monkeypatch.setattr(cli.logger, "handlers", [*cli.logger.handlers, handler])
    monkeypatch.setattr(cli.logger, "isEnabledFor", lambda level: True)
    return seen


def raising(error: BaseException):  # noqa: ANN201 - stands for cli.replay
    def replay(request: object, config: object) -> None:
        raise error

    return replay


@pytest.mark.parametrize("error_class", EXPECTED_ERRORS)
def test_main_on_an_expected_error_logs_its_message_without_a_traceback(
    monkeypatch, publish_only, records, error_class
):
    monkeypatch.setattr(cli, "get_config", lambda: load_config(OWN))
    monkeypatch.setattr(cli, "replay", raising(error_class("invented reason. Expected a fix")))

    assert cli.main([publish_only, *WINDOW]) == EXIT_FAILED == 1
    assert [(r.getMessage(), r.levelno, r.exc_info) for r in records] == [
        (
            f"Replay stopped by {error_class.__name__}: invented reason. Expected a fix",
            logging.ERROR,
            None,
        )
    ]


@pytest.mark.parametrize("error", [RuntimeError("bug"), KeyError("x"), ScoringRunMismatchError()])
def test_main_on_an_unexpected_error_lets_it_raise_with_its_traceback(
    monkeypatch, publish_only, records, error
):
    monkeypatch.setattr(cli, "get_config", lambda: load_config(OWN))
    monkeypatch.setattr(cli, "replay", raising(error))

    with pytest.raises(type(error)):
        cli.main([publish_only, *WINDOW])

    assert records == []


# Exception classes of the replay's packages that `main` leaves to their traceback, or that
# never reach it, with the reason.
NOT_EXPECTED: dict[type[BaseException], str] = {
    ReplayTerminated: "has its own exit code, EXIT_TERMINATED",
    ExperimentFileError: "raised while parsing: a usage error",
    CatalogueError: "raised while parsing: a usage error",
    ScoredRunWithoutScenarioError: "raised while parsing: a usage error",
    FetchError: "wrapped by the wait into ServiceNotReadyError or retried",
    WireFormatError: "raised by decode, which tests and tools use",
    ScenarioError: "raised while building the catalogue, not by a replay",
    DayRoleError: "raised while parsing (a scenario day without a role): a usage error",
    ScoringRunMismatchError: "an invariant of the code: a bug",
    DatasetContractError: "a dataset breaking its registry contract: a bug",
    OverlappingWindowsError: "raised by the aggregation of runs (scoring.aggregate), not a replay",
    MissingRunsError: "raised by the aggregation (scoring.aggregate.EXPECTED_ERRORS)",
    ExcludedExperimentError: "raised by the aggregation (scoring.aggregate.EXPECTED_ERRORS)",
    MixedBuildsError: "raised by the aggregation (scoring.aggregate.EXPECTED_ERRORS)",
    TrainDaysOnlyError: (
        "raised by the offline train-day commands (scoring.train_profile, "
        "steps.fit_series_spread: their EXPECTED_ERRORS)"
    ),
    UnknownDayError: "raised by the episode evidence (scoring.episode_evidence.EXPECTED_ERRORS)",
    OverlappingExclusionsError: "raised to the loader, which raises it as ExclusionFileError",
    MixedExclusionsError: "an invariant of the aggregation, which scores every run with one list",
    UnknownLabelError: "raised by the explainer scoring (scoring.explainer_result.EXPECTED_ERRORS)",
    TooManyCandidatesError: "an explainer breaking its contract: a bug",
}


def defined_exception_classes() -> set[type[BaseException]]:
    """Every exception class defined in a module of replayer, scoring and storage."""
    found = set()
    for package in (replayer, scoring, storage):
        for module_info in pkgutil.iter_modules(package.__path__, f"{package.__name__}."):
            module = importlib.import_module(module_info.name)
            found |= {
                member
                for _, member in inspect.getmembers(module, inspect.isclass)
                if issubclass(member, BaseException) and member.__module__ == module.__name__
            }
    return found


def test_every_exception_class_of_the_replay_is_expected_or_knowingly_left_out():
    assert not set(EXPECTED_ERRORS) & set(NOT_EXPECTED)
    assert defined_exception_classes() == set(EXPECTED_ERRORS) | set(NOT_EXPECTED)


def test_replayer_with_a_foreign_endpoint_exits_1_with_its_message_and_no_secret(publish_only):
    """The real process, as the shell sees it: stderr and the exit code."""
    env = {
        "PATH": os.environ.get("PATH", ""),
        "SHELKYR_DATABASE_URL": "postgresql://u:invented-pw@db.example:5432/shelkyr",
        "SHELKYR_KAFKA_BOOTSTRAP_SERVERS": "127.0.0.1:9092",
        "SHELKYR_S3_ACCESS_KEY_ID": "invented-id",
        "SHELKYR_S3_SECRET_ACCESS_KEY": "invented-secret",
        "MLFLOW_DISABLE_AGENT_HINT": "1",
    }
    done = subprocess.run(
        [sys.executable, "-m", "replayer", publish_only, *WINDOW],
        cwd=REPO / "pipelines" / "src",
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert done.returncode == 1
    assert "Traceback" not in done.stderr
    assert "Replay stopped by ForeignEndpointError: Refusing to replay" in done.stderr
    assert "SHELKYR_KAFKA_BOOTSTRAP_SERVERS: 127.0.0.1:9092 is not a loopback host" in done.stderr
    assert "SHELKYR_DATABASE_URL: libpq would use a host that is not loopback" in done.stderr
    assert "invented-pw" not in done.stderr
    assert "invented-secret" not in done.stderr
