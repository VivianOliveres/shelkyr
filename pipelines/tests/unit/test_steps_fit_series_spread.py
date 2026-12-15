"""The fit of the spread of every container series on train days (`steps.fit_series_spread`):
the refusals before anything is read, the spread on hand-computed series read from real
Parquet under `tmp_path`, and the rows built for `normal_state`. What Postgres does with them
(keys, payload, one transaction) is held by
`tests/integration/test_steps_fit_series_spread.py`."""

import math
from datetime import date

import polars as pl
import pytest
from replayer_bronze import at, capture, container, write_bronze

from config import get_config
from scoring.visibility import MAD_TO_SIGMA, MEAN_AD_TO_SIGMA
from steps import fit_series_spread
from steps.fit_series_spread import (
    PAYLOAD_KIND,
    EmptySourceError,
    VersionExistsError,
    VersionIdError,
    check_version_id,
    main,
    read_points,
    require_new_version,
    series_spreads,
    state_rows,
)
from storage.s3_client import MissingPartitionError, S3Client

D04, D05, D06 = date(2021, 3, 4), date(2021, 3, 5), date(2021, 3, 6)
MEMORY = "OSLinux-OSLinux_MEMORY_MEMORY_CacheMem"
CPU = "OSLinux-CPU_CPU_CPUCpuUtil"


@pytest.fixture(autouse=True)
def lock_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("SHELKYR_PIPELINE_LOCK_DIR", str(tmp_path / "locks"))
    get_config.cache_clear()
    yield
    get_config.cache_clear()


def series_rows(day: int, component: str, kpi: str, values: list[float]) -> list[dict]:
    """Bronze container rows of production shape, one a minute from 03-<day> 10:00 UTC+8."""
    return [
        {**container(at(day, 10, minute), kpi), "cmdb_id": component, "value": value}
        for minute, value in enumerate(values)
    ]


def spreads_of(tmp_path, days: dict[date, list[dict]]) -> dict[tuple[str, str], tuple]:
    """The fitted (spread, points) of each (component, series), read from bronze Parquet."""
    s3 = S3Client.for_directory(tmp_path / "store")
    for day, rows in days.items():
        write_bronze(s3, "metric_container", day, rows)
    frame = series_spreads(read_points(s3, sorted(days)))
    return {(c, s): (spread, n) for c, s, spread, n in frame.iter_rows()}


# --- The spread, hand-computed ---------------------------------------------------------


def test_series_spreads_with_a_nonzero_mad_is_the_mad_times_its_factor(tmp_path):
    # median 3, absolute deviations 2 1 0 1 97: MAD 1
    found = spreads_of(tmp_path, {D04: series_rows(4, "Tomcat01", MEMORY, [1, 2, 3, 4, 100])})

    assert found == {("Tomcat01", MEMORY): (pytest.approx(1.0 * MAD_TO_SIGMA), 5)}


def test_series_spreads_with_an_even_count_takes_the_mean_of_the_two_middle_values(tmp_path):
    # median (2 + 3) / 2 = 2.5, deviations 1.5 0.5 0.5 7.5: MAD (0.5 + 1.5) / 2 = 1
    found = spreads_of(tmp_path, {D04: series_rows(4, "Tomcat01", MEMORY, [1, 2, 3, 10])})

    assert found[("Tomcat01", MEMORY)] == (pytest.approx(1.0 * MAD_TO_SIGMA), 4)


def test_series_spreads_with_a_zero_mad_is_the_mean_absolute_deviation_times_its_factor(
    tmp_path,
):
    # median 5, deviations 0 0 0 4 4: MAD 0, mean 8 / 5 = 1.6
    found = spreads_of(tmp_path, {D04: series_rows(4, "Mysql01", MEMORY, [5, 5, 5, 9, 1])})

    assert found[("Mysql01", MEMORY)] == (pytest.approx(1.6 * MEAN_AD_TO_SIGMA), 5)


def test_series_spreads_of_a_constant_series_is_zero(tmp_path):
    found = spreads_of(tmp_path, {D04: series_rows(4, "apache01", MEMORY, [7, 7, 7])})

    assert found[("apache01", MEMORY)] == (0.0, 3)


def test_series_spreads_of_a_single_point_is_zero_with_one_point(tmp_path):
    found = spreads_of(tmp_path, {D04: series_rows(4, "apache01", MEMORY, [42])})

    assert found[("apache01", MEMORY)] == (0.0, 1)


def test_series_spreads_ignore_non_finite_values(tmp_path):
    # finite 1 3 5: median 3, deviations 2 0 2, MAD 2
    values = [1, math.nan, math.inf, 3, -math.inf, 5]
    found = spreads_of(tmp_path, {D04: series_rows(4, "Tomcat01", MEMORY, values)})

    assert found[("Tomcat01", MEMORY)] == (pytest.approx(2.0 * MAD_TO_SIGMA), 3)


def test_series_spreads_give_no_row_to_a_series_without_a_finite_value(tmp_path):
    rows = series_rows(4, "Tomcat01", MEMORY, [1, 2, 3]) + series_rows(
        4, "Tomcat01", CPU, [math.nan, math.inf]
    )

    assert set(spreads_of(tmp_path, {D04: rows})) == {("Tomcat01", MEMORY)}


def test_series_spreads_pool_the_values_of_every_day_fitted(tmp_path):
    # 1 2 3 on 03-04, 4 100 on 03-05: the series of the first test, MAD 1 over the two days
    days = {
        D04: series_rows(4, "Tomcat01", MEMORY, [1, 2, 3]),
        D05: series_rows(5, "Tomcat01", MEMORY, [4, 100]),
    }

    assert spreads_of(tmp_path, days)[("Tomcat01", MEMORY)] == (
        pytest.approx(MAD_TO_SIGMA),
        5,
    )


def test_series_spreads_key_each_series_by_component_and_kpi_name_as_bronze_writes_them(
    tmp_path,
):
    rows = (
        series_rows(4, "Tomcat01", MEMORY, [1, 2, 3])
        + series_rows(4, "Tomcat01", CPU, [10, 10, 10])
        + series_rows(4, "Mysql01", MEMORY, [0, 4, 8])
    )

    found = spreads_of(tmp_path, {D04: rows})

    # Mysql01's MEMORY: median 4, deviations 4 0 4, MAD 4. Ordered by component, series.
    assert found == {
        ("Mysql01", MEMORY): (pytest.approx(4 * MAD_TO_SIGMA), 3),
        ("Tomcat01", CPU): (0.0, 3),
        ("Tomcat01", MEMORY): (pytest.approx(MAD_TO_SIGMA), 3),
    }


def test_series_spreads_are_sorted_by_component_then_series(tmp_path):
    # Written in reverse; the series alone would interleave the components, and the
    # component alone would leave Mysql01's six series in the order of the grouping.
    kpis = [f"KPI-{letter}" for letter in "FEDCBA"]
    rows = series_rows(4, "Tomcat01", "KPI-A", [1])
    for kpi in kpis:
        rows += series_rows(4, "Mysql01", kpi, [1])
    s3 = S3Client.for_directory(tmp_path / "store")
    write_bronze(s3, "metric_container", D04, rows)

    frame = series_spreads(read_points(s3, [D04]))

    assert frame.select("component", "series").rows() == [
        *(("Mysql01", kpi) for kpi in sorted(kpis)),
        ("Tomcat01", "KPI-A"),
    ]
    assert frame.schema == pl.Schema(
        {"component": pl.String, "series": pl.String, "spread": pl.Float64, "points": pl.UInt32}
    )


def test_read_points_reads_only_the_days_asked(tmp_path):
    s3 = S3Client.for_directory(tmp_path / "store")
    write_bronze(s3, "metric_container", D04, series_rows(4, "Tomcat01", MEMORY, [1, 2]))
    write_bronze(s3, "metric_container", D05, series_rows(5, "Tomcat01", MEMORY, [9, 9, 9]))

    assert read_points(s3, [D04])["value"].to_list() == [1.0, 2.0]


def test_read_points_with_a_day_missing_raises_before_reading(tmp_path):
    s3 = S3Client.for_directory(tmp_path / "store")
    write_bronze(s3, "metric_container", D04, series_rows(4, "Tomcat01", MEMORY, [1]))

    with pytest.raises(MissingPartitionError, match="2021-03-05"):
        read_points(s3, [D04, D05])


def test_read_points_logs_the_rows_and_the_non_finite_values_of_each_day(tmp_path, monkeypatch):
    s3 = S3Client.for_directory(tmp_path / "store")
    write_bronze(s3, "metric_container", D04, series_rows(4, "Tomcat01", MEMORY, [1, math.nan]))
    records = capture(monkeypatch, fit_series_spread.logger)

    read_points(s3, [D04])

    assert any("2021-03-04: 2 rows, 1 non-finite" in record for record in records)


def test_read_points_with_no_finite_point_on_any_day_raises_empty_source(tmp_path):
    s3 = S3Client.for_directory(tmp_path / "store")
    write_bronze(s3, "metric_container", D04, series_rows(4, "Tomcat01", MEMORY, [math.nan]))
    write_bronze(s3, "metric_container", D05, [])  # complete and empty

    with pytest.raises(EmptySourceError, match=r"2 day\(s\) \['2021-03-04', '2021-03-05'\]"):
        read_points(s3, [D04, D05])


def test_series_spreads_refuse_a_spread_that_is_not_finite(tmp_path):
    # 1e308 - (-1e308) overflows: a spread JSON cannot hold, never written
    rows = series_rows(4, "Tomcat01", MEMORY, [-1.7e308, 1.7e308, 1.7e308, -1.7e308])
    s3 = S3Client.for_directory(tmp_path / "store")
    write_bronze(s3, "metric_container", D04, rows)

    with pytest.raises(ValueError, match=f"Tomcat01 {MEMORY}"):
        series_spreads(read_points(s3, [D04]))


# --- The rows written ------------------------------------------------------------------


def test_state_rows_give_one_row_per_series_with_its_spread_and_points_as_payload():
    spreads = pl.DataFrame(
        {"component": ["Tomcat01"], "series": [MEMORY], "spread": [0.25], "points": [7]},
        schema={
            "component": pl.String,
            "series": pl.String,
            "spread": pl.Float64,
            "points": pl.UInt32,
        },
    )

    rows = state_rows("v1", spreads)

    assert [(r[0], r[1], r[2], r[3], r[4].obj) for r in rows] == [
        ("v1", "Tomcat01", MEMORY, "series_spread.v1", {"spread": 0.25, "points": 7})
    ]
    assert PAYLOAD_KIND == "series_spread.v1"
    assert type(rows[0][4].obj["points"]) is int


# --- The refusals ----------------------------------------------------------------------


@pytest.mark.parametrize("version_id", ["series-spread-train-v1", "a", "v1.2_b"])
def test_check_version_id_accepts_a_lowercase_slug(version_id):
    assert check_version_id(version_id) == version_id


@pytest.mark.parametrize("version_id", ["", "Series", "-v1", "v 1", "v1/../x", "x" * 129])
def test_check_version_id_refuses_anything_else(version_id):
    with pytest.raises(VersionIdError, match="Expected"):
        check_version_id(version_id)


class Answers:
    """A database connection whose every query answers `row`; records the statements."""

    def __init__(self, row: tuple | None) -> None:
        self.row = row
        self.statements: list[tuple[str, tuple]] = []

    def execute(self, statement: str, params: tuple = ()) -> "Answers":
        self.statements.append((statement, params))
        return self

    def fetchone(self) -> tuple | None:
        return self.row


def test_require_new_version_with_an_existing_version_raises_naming_it():
    db = Answers(("series_spread",))

    with pytest.raises(VersionExistsError, match="'v1' already exists"):
        require_new_version(db, "v1")
    assert db.statements[0][1] == ("v1",)


def test_require_new_version_with_an_unknown_version_passes():
    require_new_version(Answers(None), "v1")


class Forbidden:
    """Stands for a client no code may open: the refusal must come first."""

    def __init__(self, what: str) -> None:
        self.what = what

    def __call__(self, *args, **kwargs):
        raise AssertionError(f"{self.what} was opened before the refusal")


@pytest.fixture
def nothing_opened(monkeypatch):
    monkeypatch.setattr(fit_series_spread.S3Client, "from_config", Forbidden("the object store"))
    monkeypatch.setattr(fit_series_spread.psycopg, "connect", Forbidden("the database"))


def args(start: str, end: str, version_id: str = "v1") -> list[str]:
    return ["--start-date", start, "--end-date", end, "--version-id", version_id]


def test_main_with_a_range_holding_a_day_that_is_not_train_exits_1_naming_it(
    nothing_opened, monkeypatch
):
    records = capture(monkeypatch, fit_series_spread.logger)

    assert main(args("2021-03-07", "2021-03-09")) == 1

    refusal = " ".join(records)
    assert "2021-03-08 (no role)" in refusal
    assert "2021-03-09 (tuning)" in refusal
    assert "2021-03-07 (" not in refusal


def test_main_with_an_eval_day_exits_1_before_opening_anything(nothing_opened, monkeypatch):
    records = capture(monkeypatch, fit_series_spread.logger)

    assert main(args("2021-03-23", "2021-03-23")) == 1
    assert "2021-03-23 (eval)" in " ".join(records)


def test_main_with_an_existing_version_exits_1_before_reading_bronze(monkeypatch):
    monkeypatch.setattr(fit_series_spread.S3Client, "from_config", Forbidden("the object store"))
    monkeypatch.setattr(fit_series_spread, "require_shelkyr_endpoints", lambda config: None)
    db = Answers(("series_spread",))
    monkeypatch.setattr(fit_series_spread.psycopg, "connect", lambda *a, **k: Connection(db))
    records = capture(monkeypatch, fit_series_spread.logger)

    assert main(args("2021-03-04", "2021-03-07", "taken")) == 1
    assert "'taken' already exists" in " ".join(records)


class Connection:
    """`psycopg.connect(...)` as a context manager around `db`."""

    def __init__(self, db: Answers) -> None:
        self.db = db

    def __enter__(self) -> Answers:
        return self.db

    def __exit__(self, *exc) -> None:
        return None


def test_main_with_a_bad_version_id_stops_before_opening_anything(nothing_opened):
    with pytest.raises(SystemExit) as stopped:
        main(args("2021-03-04", "2021-03-04", "Bad Id"))

    assert stopped.value.code == 2


def test_main_without_a_version_id_stops_before_opening_anything(nothing_opened):
    with pytest.raises(SystemExit) as stopped:
        main(["--start-date", "2021-03-04", "--end-date", "2021-03-04"])

    assert stopped.value.code == 2


def test_main_without_both_dates_stops_before_opening_anything(nothing_opened):
    with pytest.raises(SystemExit, match="--start-date and --end-date"):
        main(["--start-date", "2021-03-04", "--version-id", "v1"])


def test_main_with_the_end_before_the_start_stops(nothing_opened):
    with pytest.raises(SystemExit, match="before"):
        main(args("2021-03-05", "2021-03-04"))


def test_main_dry_run_fits_and_logs_the_counts_but_writes_nothing(tmp_path, monkeypatch):
    s3 = S3Client.for_directory(tmp_path / "store")
    for day in (D04, D05):
        write_bronze(s3, "metric_container", day, series_rows(day.day, "Tomcat01", MEMORY, [1]))
    monkeypatch.setattr(fit_series_spread.S3Client, "from_config", lambda config: s3)
    monkeypatch.setattr(fit_series_spread, "require_shelkyr_endpoints", lambda config: None)
    db = Answers(None)
    monkeypatch.setattr(fit_series_spread.psycopg, "connect", lambda *a, **k: Connection(db))
    records = capture(monkeypatch, fit_series_spread.logger)

    assert main([*args("2021-03-04", "2021-03-05"), "--dry-run"]) == 0

    # The existence check only: no INSERT, and no transaction (Answers has none).
    assert [params for _, params in db.statements] == [("v1",)]
    assert any("'series': 1" in record and "'points': 2" in record for record in records)


# --- What is logged and stored beside the rows -----------------------------------------


def test_fit_counts_count_series_constant_single_point_and_points():
    spreads = pl.DataFrame(
        {
            "component": ["a", "a", "b"],
            "series": ["x", "y", "x"],
            "spread": [0.0, 0.25, 0.0],
            "points": [1, 4, 3],
        },
        schema={
            "component": pl.String,
            "series": pl.String,
            "spread": pl.Float64,
            "points": pl.UInt32,
        },
    )

    assert fit_series_spread.fit_counts(spreads) == {
        "series": 3,
        "constant_series": 2,
        "single_point_series": 1,
        "points": 8,
    }


@pytest.mark.parametrize(("dirty", "expected"), [("true", "abc123.dirty"), ("false", "abc123")])
def test_code_version_is_the_commit_marked_dirty_when_the_tree_was(dirty, expected):
    provenance = {"git_sha": "abc123", "git_dirty": dirty, "lockfile_sha256": "f"}

    assert fit_series_spread._code_version(provenance) == expected
