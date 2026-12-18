"""The evidence reader of the explainer (`explainer.telemetry`), on bronze Parquet of
production shape under `tmp_path`: only the rows available in the interval, both bounds
included, across day partitions; nothing of a day outside the dataset; a missing partition
refused before anything is read."""

from datetime import timedelta

import pytest
from replayer_bronze import D04, D05, at, container, log, span, write_bronze

from explainer.families import TIME
from explainer.telemetry import in_interval, read_telemetry, telemetry_days
from storage.s3_client import MissingPartitionError, S3Client

MS = timedelta(milliseconds=1)


def write_days(s3: S3Client, rows: dict[str, dict]) -> None:
    """Each signal's `rows` on the two days around 03-04 24:00 UTC+8, by day of their time."""
    for signal, signal_rows in rows.items():
        for day in (D04, D05):
            of_day = [row for row in signal_rows if row["available_time"].day == day.day]
            write_bronze(s3, signal, day, of_day)


def a_log(moment, log_id: str, log_name: str = "gc", component: str = "Tomcat01") -> dict:
    return {**log(moment, log_id), "log_name": log_name, "cmdb_id": component}


def test_read_telemetry_gives_the_rows_available_in_the_interval_both_bounds_included(tmp_path):
    s3 = S3Client.for_directory(tmp_path)
    start, end = at(4, 23, 0), at(5, 0, 30)
    times = [start - MS, start, at(4, 23, 59, 59.999), at(5, 0, 0), end, end + MS]
    write_days(
        s3,
        {
            "metric_container": [container(t, f"kpi-{i}") for i, t in enumerate(times)],
            "trace_span": [span(t, f"span-{i}") for i, t in enumerate(times)],
            "log_service": [a_log(t, f"log-{i}") for i, t in enumerate(times)],
        },
    )

    read = read_telemetry(s3, start, end)

    expected = times[1:-1]
    assert read.container["available_time"].to_list() == expected
    assert read.spans["available_time"].to_list() == expected
    assert read.logs["available_time"].to_list() == expected
    assert read.window == (start, end)


def test_read_telemetry_never_gives_a_row_after_the_end(tmp_path):
    # The guard of the explainer: a row a millisecond after the limit never reaches it.
    s3 = S3Client.for_directory(tmp_path)
    end = at(4, 12, 0)
    write_days(
        s3,
        {
            "metric_container": [container(end, "kpi-a"), container(end + MS, "kpi-b")],
            "trace_span": [span(end, "a"), span(end + MS, "b")],
            "log_service": [a_log(end, "a"), a_log(end + MS, "b")],
        },
    )

    read = read_telemetry(s3, end - timedelta(hours=2), end)

    for frame in (read.container, read.spans, read.logs):
        assert frame["available_time"].max() == end


def test_read_telemetry_keep_the_components_logs_and_spans_the_explainer_reads(tmp_path):
    s3 = S3Client.for_directory(tmp_path)
    moment = at(4, 12, 0)
    numeric_server = {**span(moment, "123"), "parent_id": "456", "cmdb_id": "dockerA1"}
    write_days(
        s3,
        {
            "metric_container": [container(moment), {**container(moment), "cmdb_id": "dockerA1"}],
            "trace_span": [span(moment, "client-1"), numeric_server],
            "log_service": [
                a_log(moment, "a"),
                a_log(moment, "b", log_name="unknown_log"),
                a_log(moment, "c", component="dockerA1"),
            ],
        },
    )

    read = read_telemetry(s3, moment, moment)

    assert read.container["cmdb_id"].to_list() == ["Tomcat01"]
    assert read.spans["span_id"].to_list() == ["client-1"]
    assert read.logs["log_name"].to_list() == ["gc"]
    assert read.logs.columns == ["cmdb_id", "log_name", "value", "available_time"]


def test_read_telemetry_of_a_day_outside_the_dataset_reads_no_partition(tmp_path):
    # 03-03 is not a day of the dataset: no partition is asked for it.
    s3 = S3Client.for_directory(tmp_path)
    write_days(
        s3, {"metric_container": [container(at(4, 0, 30))], "trace_span": [], "log_service": []}
    )

    read = read_telemetry(s3, at(3, 23, 0), at(4, 1, 0))

    assert telemetry_days(at(3, 23, 0), at(4, 1, 0)) == [D04]
    assert read.container.height == 1
    assert (read.spans.height, read.logs.height) == (0, 0)


def test_read_telemetry_with_a_missing_partition_raises_naming_the_dataset(tmp_path):
    s3 = S3Client.for_directory(tmp_path)
    write_bronze(s3, "metric_container", D04, [container(at(4, 12))])
    write_bronze(s3, "trace_span", D04, [])

    with pytest.raises(MissingPartitionError, match="bronze_bank_log_service"):
        read_telemetry(s3, at(4, 11), at(4, 12))


def test_read_telemetry_with_the_end_before_the_start_raises():
    with pytest.raises(ValueError, match="expected an end at or after the start"):
        read_telemetry(
            S3Client.for_directory(__import__("pathlib").Path("/nonexistent")), at(4, 12), at(4, 11)
        )


def test_in_interval_includes_both_bounds_only(tmp_path):
    import polars as pl

    times = [at(4, 12) - MS, at(4, 12), at(4, 13), at(4, 13) + MS]
    frame = pl.DataFrame({"available_time": times}).cast({"available_time": TIME})

    kept = frame.filter(in_interval(at(4, 12), at(4, 13)))

    assert kept["available_time"].to_list() == times[1:3]


def test_read_telemetry_starts_at_the_first_partition_read_when_the_start_is_before_it(tmp_path):
    # 03-03 is not a day of the dataset: nothing before 03-04 00:00 UTC+8 was read, and the
    # telemetry says so, for no reader to count its minutes as quiet ones.
    s3 = S3Client.for_directory(tmp_path)
    write_days(s3, {"metric_container": [], "trace_span": [], "log_service": []})
    first_bound = at(4, 0, 0)

    before = read_telemetry(s3, first_bound - timedelta(hours=2), at(4, 0, 30))
    inside = read_telemetry(s3, at(4, 0, 10), at(4, 0, 30))

    assert before.window == (first_bound, at(4, 0, 30))
    assert inside.window == (at(4, 0, 10), at(4, 0, 30))


def test_read_telemetry_of_no_day_of_the_dataset_covers_nothing(tmp_path):
    s3 = S3Client.for_directory(tmp_path)
    start, end = at(4, 0, 0) - timedelta(hours=3), at(4, 0, 0) - timedelta(hours=1)

    assert read_telemetry(s3, start, end).window == (end, end)
