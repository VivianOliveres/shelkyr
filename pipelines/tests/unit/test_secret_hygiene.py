import pytest

from devtools import secret_hygiene_lint as lint

PIPELINES_SRC = lint.SRC


def checks(source: str) -> list[str]:
    return [finding.check for finding in lint.scan_source(source, "planted.py")]


CLEAN = '''
"""A docstring that says logger.info(password) and # secret-hygiene: allow is not code."""
client = Client(api_key=config.api_key)
headers = {"Authorization": f"Bearer {settings.access_token}"}
dsn = f"postgresql://{user}:{password}@{host}/db"
if supplied_password == config.password:
    logger.info("Login accepted for %s", user)
parser.add_argument("--password", help="Database password (default: from DATABASE_URL)")
logger.info("Partition key %s, token count %d", key, token)
raise ValueError("S3_SECRET_ACCESS_KEY is not set")
'''


def test_scan_source_with_legitimate_uses_of_a_secret_reports_nothing():
    assert checks(CLEAN) == []


@pytest.mark.parametrize(
    "source",
    [
        'p.add_argument("--pw", help=f"Password (default: {CONFIG.db.password})")\n',
        'p.add_argument("--pw", help="Password (default: %s)" % config.password)\n',
        'p.add_argument("--k", help="Key: " + os.environ["SERVICE_API_KEY"])\n',
        'p.add_argument("--k", help="Key: {}".format(os.getenv("SERVICE_TOKEN")))\n',
    ],
)
def test_scan_source_with_secret_in_argparse_help_reports_argparse_help(source):
    assert checks(source) == ["argparse-help"]


@pytest.mark.parametrize(
    "source",
    [
        # pytest prints every value of a failed assertion: the URL when the key is missing.
        'assert config.database_url and config.s3_secret_access_key, "load the env file"\n',
        "assert os.environ.get('SHELKYR_DATABASE_URL')\n",
        "assert settings.api_key.startswith('sk-')\n",
        'assert ready, f"no access with {config.password}"\n',
        "assert ready, config.password\n",
    ],
)
def test_scan_source_with_secret_in_an_assert_reports_assert(source):
    assert set(checks(source)) == {"assert"}


def test_scan_source_with_an_assert_on_variable_names_only_reports_nothing():
    source = "missing = [n for n in NAMES if not os.environ.get(n)]\nassert not missing, missing\n"

    assert checks(source) == []


def test_scan_source_with_secret_default_echoed_by_help_reports_default_echo():
    source = 'p.add_argument("--pw", default=config.password, help="Password (%(default)s)")\n'

    assert checks(source) == ["argparse-default-echo"]


@pytest.mark.parametrize(
    "source",
    [
        'logger.info(f"Connecting with {config.secret_key}")\n',
        'logger.debug("key=%s", api_key)\n',
        'logging.warning("token: " + os.environ.get("SERVICE_TOKEN"))\n',
        'get_logger(__name__).error("bad credentials %s", row["password"])\n',
        "print(settings.client_secret)\n",
    ],
)
def test_scan_source_with_secret_in_log_line_reports_log(source):
    assert checks(source) == ["log"]


@pytest.mark.parametrize(
    "source",
    [
        'raise ValueError(f"Rejected password {password}")\n',
        'raise RuntimeError("Bad key", config.api_key)\n',
    ],
)
def test_scan_source_with_secret_in_exception_message_reports_raise(source):
    assert checks(source) == ["raise"]


def test_scan_source_with_reasoned_suppression_silences_the_line():
    source = 'logger.debug("key=%s", api_key)  # secret-hygiene: allow - a masked fixture value\n'

    assert checks(source) == []


def test_scan_source_with_suppression_without_reason_reports_both():
    source = 'logger.debug("key=%s", api_key)  # secret-hygiene: allow\n'

    assert checks(source) == ["log", "suppression"]


def test_scan_source_reports_path_line_and_symbol():
    finding = lint.scan_source('x = 1\nlogger.info("%s", config.password)\n', "planted.py")[0]

    assert finding.render().startswith("planted.py:2: [log] resolved secret `password`")


def test_main_with_planted_file_exits_one_and_clean_file_exits_zero(tmp_path, capsys):
    planted = tmp_path / "planted.py"
    planted.write_text("print(config.password)\n")
    clean = tmp_path / "clean.py"
    clean.write_text("x = 1\n")

    assert lint.main([str(planted)]) == 1
    assert "[log]" in capsys.readouterr().out
    assert lint.main([str(clean)]) == 0


# mutmut runs the suite in a `mutants/` copy whose sources are rewritten: nothing to lint there.
in_mutation_copy = pytest.mark.skipif(
    "mutants" in PIPELINES_SRC.parts, reason="source tree rewritten by mutmut"
)


@in_mutation_copy
def test_scan_paths_over_the_pipelines_tree_scans_files_and_finds_nothing():
    assert len(lint.python_files(PIPELINES_SRC)) > 5
    assert lint.scan_paths([PIPELINES_SRC]) == []


def test_python_files_under_a_tree_skips_virtualenvs(tmp_path):
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "vendored.py").write_text("x = 1\n")
    (tmp_path / "kept.py").write_text("x = 1\n")

    assert lint.python_files(tmp_path) == [tmp_path / "kept.py"]


def test_python_files_skip_the_mutation_copy(tmp_path):
    (tmp_path / "mutants" / "src").mkdir(parents=True)
    (tmp_path / "mutants" / "src" / "copy.py").write_text("print(config.password)\n")
    (tmp_path / "real.py").write_text("x = 1\n")

    assert lint.python_files(tmp_path) == [tmp_path / "real.py"]
