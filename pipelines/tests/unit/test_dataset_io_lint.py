from pathlib import Path

import pytest

from devtools import dataset_io_lint as lint

STEP_FILE = Path("pipelines/src/steps/some_step.py")
DOOR_FILE = Path("pipelines/src/storage/s3_client.py")


def checks(source: str, path: Path = STEP_FILE) -> list[str]:
    return [finding.split("[")[1].split("]")[0] for finding in lint.check_source(source, path)]


CLEAN = '''
"""pl.read_parquet("s3://bucket/x") in a docstring is not a call."""
df = s3.read_parquet(s3.glob(spec.glob(day)), dataset="bronze_items")
s3.write_parquet(df, key, dataset="bronze_items")
df.write_parquet(tmp_path / "scratch.parquet")
joined = left.join(right, on="id", how="left", validate="m:1")
crossed = left.join(right, how="cross")
label = ", ".join(names)
path = os.path.join(base, "file.txt")
worker.join(timeout=5)
module.apply(init_weights)
'''


def test_check_source_with_clean_pipeline_code_reports_nothing():
    assert checks(CLEAN) == []


@pytest.mark.parametrize("call", ["pl.read_parquet(path)", "polars.scan_parquet(path)"])
def test_check_source_with_direct_polars_read_reports_direct_read(call):
    assert checks(f"df = {call}\n") == ["direct-read"]


@pytest.mark.parametrize(
    "source",
    [
        "df = pl.read_parquet(path)  # dataset-io: local-artifact - training work-dir cohort\n",
        "# dataset-io: local-artifact - training work-dir cohort\ndf = pl.read_parquet(path)\n",
    ],
)
def test_check_source_with_reasoned_local_artifact_marker_allows_the_read(source):
    assert checks(source) == []


def test_check_source_with_marker_without_reason_still_reports_direct_read():
    assert checks("df = pl.read_parquet(path)  # dataset-io: local-artifact\n") == ["direct-read"]


@pytest.mark.parametrize(
    "call",
    ['df.write_parquet("s3://bucket/key.parquet")', "df.write_parquet(uri, storage_options=opts)"],
)
def test_check_source_with_direct_object_store_write_reports_direct_write(call):
    assert checks(f"{call}\n") == ["direct-write"]


def test_check_source_with_marker_on_object_store_write_still_reports_it():
    source = 'df.write_parquet("s3://b/k.parquet")  # dataset-io: local-artifact - no escape\n'

    assert checks(source) == ["direct-write"]


def test_check_source_inside_the_door_package_allows_direct_parquet_io():
    source = "lazy = pl.scan_parquet(uris, storage_options=opts)\n"

    assert checks(source, DOOR_FILE) == []


@pytest.mark.parametrize(
    "call",
    [
        'left.join(right, on="id", how="left")',
        'left.join(right, left_on="a", right_on="b")',
        'left.join(right, "id")',
        'left.lazy().join(right.lazy(), on="id")',
    ],
)
def test_check_source_with_frame_join_without_validate_reports_join_validate(call):
    assert checks(f"out = {call}\n") == ["join-validate"]


def test_check_source_with_unvalidated_join_inside_the_door_package_still_reports_it():
    assert checks('out = left.join(right, on="id")\n', DOOR_FILE) == ["join-validate"]


@pytest.mark.parametrize(
    "call",
    ['pl.col("a").map_elements(parse)', "df.map_rows(lambda row: row)"],
)
def test_check_source_with_per_row_python_call_reports_per_row(call):
    assert checks(f"out = {call}\n") == ["per-row"]


def test_check_source_with_reasoned_allow_marker_silences_join_and_per_row():
    source = (
        'a = left.join(right, on="id")  # dataset-io: allow - keys checked unique upstream\n'
        "# dataset-io: allow - no expression for this parser\n"
        'b = pl.col("a").map_elements(parse)\n'
    )

    assert checks(source) == []


def test_check_source_with_allow_marker_without_reason_silences_nothing():
    assert checks('a = left.join(right, on="id")  # dataset-io: allow\n') == ["join-validate"]


def test_check_source_reports_path_and_line_of_the_call():
    findings = lint.check_source("x = 1\ndf = pl.read_parquet(p)\n", STEP_FILE)

    assert findings[0].startswith(f"{STEP_FILE}:2: [direct-read]")


def test_main_with_planted_file_exits_one_and_clean_file_exits_zero(tmp_path, capsys):
    planted = tmp_path / "planted.py"
    planted.write_text("df = pl.read_parquet(p)\n")
    clean = tmp_path / "clean.py"
    clean.write_text("x = 1\n")

    assert lint.main([str(planted)]) == 1
    assert "BLOCKER" in capsys.readouterr().out
    assert lint.main([str(clean)]) == 0


# mutmut runs the suite in a `mutants/` copy whose sources are rewritten: nothing to lint there.
in_mutation_copy = pytest.mark.skipif(
    "mutants" in lint.DEFAULT_TREE.parts, reason="source tree rewritten by mutmut"
)


@in_mutation_copy
def test_check_paths_over_the_pipelines_tree_scans_files_and_finds_nothing():
    assert len(list(lint.DEFAULT_TREE.rglob("*.py"))) > 5
    assert lint.check_paths([lint.DEFAULT_TREE]) == []
