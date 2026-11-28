from datetime import UTC, datetime, timedelta

import pytest
from replayer_bronze import (
    WINDOW_COUNTS,
    RealClockForbidden,
    at,
    capture,
    epoch_ms,
    fixture_window,
    write_window,
)

from replayer import publish
from replayer.contract import SIGNALS, decode, encode
from replayer.publish import Pacer, iter_rows, plan_window, publish_rows, window_counts
from replayer.window import ReplayWindow
from storage.datasets import get_spec
from storage.s3_client import MissingPartitionError, S3Client

IDS = ("exp-1", "run-1")


@pytest.fixture(autouse=True)
def no_real_clock(monkeypatch):
    monkeypatch.setattr(publish, "time", RealClockForbidden())


@pytest.fixture
def bronze(tmp_path) -> S3Client:
    return write_window(S3Client.for_directory(tmp_path))


def keys_of(rows) -> list[tuple]:
    """(available time, signal, the natural key) of each row, in the order given."""
    out = []
    for available_ms, _event_ms, signal, values in rows:
        named = dict(zip(publish.signal_columns(signal), values, strict=True))
        key = tuple(named[column] for column in get_spec(SIGNALS[signal]).natural_key)
        out.append((available_ms, signal, key))
    return out


def test_iter_rows_orders_by_available_time_then_signal_then_natural_key(bronze):
    rows = list(
        iter_rows(
            bronze, plan_window(bronze, fixture_window()), fixture_window(), timedelta(seconds=40)
        )
    )

    tie = epoch_ms(at(4, 23, 59, 30))
    app_ts = int(at(4, 23, 58, 30).timestamp())
    assert keys_of(rows) == [
        (
            epoch_ms(at(4, 23, 58)),
            "metric_container",
            (int(at(4, 23, 58).timestamp()), "Tomcat01", "OSLinux-CPU_CPU_CPUCpuUtil"),
        ),
        (tie, "metric_app", (app_ts, "ServiceTest1")),
        (tie, "metric_app", (app_ts, "ServiceTest2")),
        (
            tie,
            "metric_container",
            (int(at(4, 23, 59, 30).timestamp()), "Tomcat01", "OSLinux-CPU_CPU_CPUCpuUtil"),
        ),
        (tie, "log_service", ("log-b",)),
        (tie, "trace_span", ("span-a",)),
        (tie, "trace_span", ("span-b",)),
        (epoch_ms(at(4, 23, 59, 59.999)), "log_service", ("log-a",)),
        (epoch_ms(at(5, 0)), "metric_app", (int(at(4, 23, 59).timestamp()), "ServiceTest1")),
        (epoch_ms(at(5, 0, 0, 30)), "log_service", ("log-c",)),
    ]


def test_iter_rows_with_any_slice_width_gives_the_same_stream(bronze):
    plan = plan_window(bronze, fixture_window())

    one_slice = list(iter_rows(bronze, plan, fixture_window(), timedelta(hours=1)))
    many = list(iter_rows(bronze, plan, fixture_window(), timedelta(milliseconds=700)))

    assert many == one_slice
    assert len(one_slice) == 10


def test_iter_rows_includes_the_window_start_and_excludes_its_end(bronze):
    window = ReplayWindow(at(4, 23, 59, 30), at(5, 0, 0, 30))

    rows = keys_of(iter_rows(bronze, plan_window(bronze, window), window, timedelta(minutes=10)))

    assert rows[0][0] == epoch_ms(at(4, 23, 59, 30))
    assert rows[-1][0] == epoch_ms(at(5, 0))
    assert len(rows) == 8


def test_iter_rows_carries_event_time_and_every_source_column(bronze):
    window = ReplayWindow(at(5, 0, 1), at(5, 0, 2))

    ((available_ms, event_ms, signal, values),) = iter_rows(
        bronze, plan_window(bronze, window), window, timedelta(minutes=10)
    )

    assert (signal, available_ms, event_ms) == (
        "trace_span",
        epoch_ms(at(5, 0, 1)),
        epoch_ms(at(5, 0, 1)) - 87,
    )
    assert values == (epoch_ms(at(5, 0, 1)) - 87, "Tomcat01", "parent-1", "span-c", "trace-1", 87)


def test_plan_window_with_a_missing_partition_raises_naming_it(bronze):
    window = ReplayWindow(at(5, 23), at(6, 0, 30))

    with pytest.raises(MissingPartitionError, match="2021-03-06"):
        plan_window(bronze, window)


def test_window_counts_with_the_fixture_count_rows_per_signal_in_the_window(bronze):
    counts = window_counts(bronze, plan_window(bronze, fixture_window()), fixture_window())

    assert counts == WINDOW_COUNTS


def test_window_counts_never_read_the_labels(bronze, monkeypatch):
    read = []
    scan = S3Client.scan_parquet
    monkeypatch.setattr(
        S3Client,
        "scan_parquet",
        lambda self, keys, *, dataset: read.append(dataset) or scan(self, keys, dataset=dataset),
    )
    plan = plan_window(bronze, fixture_window())

    window_counts(bronze, plan, fixture_window())
    list(iter_rows(bronze, plan, fixture_window(), timedelta(minutes=1)))

    assert set(read) == set(SIGNALS.values())


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0
        self.slept: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def test_pacer_without_speed_never_waits():
    clock = FakeClock()
    pacer = Pacer(None, origin_ms=0, monotonic=clock.monotonic, sleep=clock.sleep)

    pacer.wait_for(3_600_000)

    assert clock.slept == []


def test_pacer_with_speed_waits_the_available_time_divided_by_the_speed():
    clock = FakeClock()
    pacer = Pacer(4.0, origin_ms=1_000, monotonic=clock.monotonic, sleep=clock.sleep)

    pacer.wait_for(1_000)
    pacer.wait_for(9_000)
    clock.now += 5.0  # the publisher fell behind
    pacer.wait_for(13_000)

    assert clock.slept == [pytest.approx(2.0)]


def test_pacer_with_a_lead_at_the_threshold_does_not_sleep(monkeypatch):
    monkeypatch.setattr(publish, "_MIN_SLEEP_S", 2.0)
    clock = FakeClock()
    pacer = Pacer(1.0, origin_ms=0, monotonic=clock.monotonic, sleep=clock.sleep)

    pacer.wait_for(2_000)
    pacer.wait_for(4_001)

    assert clock.slept == [pytest.approx(4.001)]


def test_pacer_without_a_clock_given_uses_the_time_module(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(publish, "time", clock)
    pacer = Pacer(2.0, origin_ms=0)

    pacer.wait_for(10_000)

    assert clock.slept == [pytest.approx(5.0)]


def test_pacer_with_a_non_positive_speed_is_refused():
    with pytest.raises(ValueError, match="positive"):
        Pacer(0.0, origin_ms=0)


def test_publish_rows_emits_one_message_per_row_and_counts_them(bronze):
    sent: list[bytes] = []
    rows = iter_rows(
        bronze, plan_window(bronze, fixture_window()), fixture_window(), timedelta(minutes=10)
    )

    counts = publish_rows(rows, IDS, lambda m: sent.append(encode(7, m)), Pacer(None, 0))

    assert counts == WINDOW_COUNTS
    assert len(sent) == sum(WINDOW_COUNTS.values())
    first = decode(sent[0])[1]
    assert first["kind"] == "metric_container"
    assert (first["experiment_id"], first["replay_run_id"]) == IDS
    assert first["available_time"] == epoch_ms(at(4, 23, 58))
    assert first["fields"]["kpi_name"] == "OSLinux-CPU_CPU_CPUCpuUtil"


def test_publish_rows_with_pacing_waits_on_each_row_available_time(bronze):
    clock = FakeClock()
    pacer = Pacer(
        1.0, origin_ms=fixture_window().start_ms, monotonic=clock.monotonic, sleep=clock.sleep
    )
    rows = iter_rows(
        bronze, plan_window(bronze, fixture_window()), fixture_window(), timedelta(minutes=10)
    )

    publish_rows(rows, IDS, [].append, pacer)

    assert sum(clock.slept) == pytest.approx(150.0)  # 23:58:00 to the last row at 00:00:30


def test_iter_rows_reads_only_the_partitions_a_slice_overlaps(bronze, monkeypatch):
    read: list[list[str]] = []
    scan = S3Client.scan_parquet
    monkeypatch.setattr(
        S3Client,
        "scan_parquet",
        lambda self, keys, *, dataset: read.append(list(keys)) or scan(self, keys, dataset=dataset),
    )
    window = ReplayWindow(at(4, 23, 59), at(5, 0, 1))

    list(iter_rows(bronze, plan_window(bronze, window), window, timedelta(minutes=1)))

    days = [{key.split("/day=")[1][:2] for key in keys} for keys in read]
    assert days[:4] == [{"04"}] * 4
    assert all(day <= {"05"} for day in days[4:])


def test_epoch_helper_matches_utc():
    assert epoch_ms(datetime(2021, 3, 4, tzinfo=UTC)) == 1_614_816_000_000


def test_publish_rows_logs_progress_with_the_replay_clock(bronze, monkeypatch):
    records = capture(monkeypatch, publish.logger)
    monkeypatch.setattr(publish, "PROGRESS_EVERY", 4)
    rows = iter_rows(
        bronze, plan_window(bronze, fixture_window()), fixture_window(), timedelta(minutes=10)
    )

    publish_rows(rows, IDS, [].append, Pacer(None, origin_ms=0))

    assert records == [
        "4 messages published, replay clock at 2021-03-04 15:59:30+00:00",
        "8 messages published, replay clock at 2021-03-04 15:59:59.999000+00:00",
    ]
