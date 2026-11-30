"""The label reader of the scoring, on real Parquet under `tmp_path` (fixtures:
`scoring_labels`). Production t0 is always on the minute; an instant off the minute here is a
boundary test."""

from datetime import UTC, date, datetime, timedelta

import pytest
from replayer_bronze import at, capture
from scoring_labels import D11, D12, D13, label, write_labels

from replayer.window import ReplayWindow
from scoring import labels
from scoring.detection import Incident
from scoring.labels import LABELS, label_days, read_dataset_incidents, read_incidents
from storage.s3_client import MissingPartitionError, S3Client


@pytest.fixture
def s3(tmp_path) -> S3Client:
    return S3Client.for_directory(tmp_path / "lake")


def test_label_days_of_a_window_inside_one_day_reach_no_other_day():
    assert label_days(ReplayWindow(at(12, 10), at(12, 11))) == ([D12], [])


def test_label_days_reach_the_day_before_when_an_incident_there_can_end_in_the_window():
    # An incident at 23:59:59.999 of the 11th has a window ending at 00:14:59.999 of the 12th.
    assert label_days(ReplayWindow(at(12, 0, 14, 59.999), at(12, 1))) == ([D12], [D11])
    assert label_days(ReplayWindow(at(12, 0, 15), at(12, 1))) == ([D12], [])


def test_label_days_reach_the_day_after_when_an_incident_there_can_start_in_the_window():
    # An incident at 00:00 of the 13th has a window starting at 23:59, the end excluded.
    assert label_days(ReplayWindow(at(12, 23), at(12, 23, 59, 0.001))) == ([D12], [D13])
    assert label_days(ReplayWindow(at(12, 23), at(12, 23, 59))) == ([D12], [])


def test_label_days_of_a_window_over_midnight_require_both_days():
    assert label_days(ReplayWindow(at(12, 23), at(13, 1))) == ([D12, D13], [])


def test_read_incidents_gives_t0_in_utc_and_no_missing_day(s3):
    write_labels(
        s3,
        D12,
        [
            label(at(12, 10, 12), "Tomcat01", "high CPU usage"),
            label(at(12, 10, 24), "Mysql02", "network latency"),
        ],
    )

    incidents, missing = read_incidents(s3, ReplayWindow(at(12, 10), at(12, 11)))

    assert missing == []
    assert sorted(incidents) == [
        Incident(datetime(2021, 3, 12, 2, 12, tzinfo=UTC), "Tomcat01", "high CPU usage"),
        Incident(datetime(2021, 3, 12, 2, 24, tzinfo=UTC), "Mysql02", "network latency"),
    ]
    assert all(incident.t0.utcoffset() == timedelta(0) for incident in incidents)


def test_read_incidents_reads_the_margin_day_an_incident_reaches_from(s3):
    write_labels(s3, D11, [label(at(11, 23, 50), "Redis01", "high memory usage")])
    write_labels(s3, D12, [])

    incidents, missing = read_incidents(s3, ReplayWindow(at(12, 0), at(12, 1)))

    assert [incident.component for incident in incidents] == ["Redis01"]
    assert missing == []


def test_read_incidents_with_a_replayed_day_missing_raises_naming_it(s3):
    write_labels(s3, D11, [])

    with pytest.raises(MissingPartitionError, match=r"no partition for \['2021-03-12'\]"):
        read_incidents(s3, ReplayWindow(at(12, 0), at(12, 1)))


def test_read_incidents_with_a_margin_day_missing_returns_it_and_warns(s3, monkeypatch):
    records = capture(monkeypatch, labels.logger)
    write_labels(s3, D12, [label(at(12, 0, 5), "IG01", "network packet loss")])

    incidents, missing = read_incidents(s3, ReplayWindow(at(12, 0), at(12, 1)))

    assert [incident.component for incident in incidents] == ["IG01"]
    assert missing == [D11]
    assert (
        f"{LABELS}: no partition for ['2021-03-11'], a day only the detection windows reach: "
        "read as no incident"
    ) in records


def test_read_incidents_of_a_day_without_incident_is_empty_and_silent(s3, monkeypatch):
    records = capture(monkeypatch, labels.logger)
    write_labels(s3, date(2021, 3, 5), [])

    assert read_incidents(s3, ReplayWindow(at(5, 10), at(5, 11))) == ([], [])
    assert not any("no partition" in record for record in records)


def test_read_incidents_takes_t0_from_event_time_as_bronze_derived_it(s3):
    # The two columns disagree here only, to show which one is read: bronze derives
    # `event_time` from `timestamp` once, at normalisation.
    row = label(at(12, 10, 12), "Tomcat01", "high CPU usage") | {
        "timestamp": float(at(12, 10, 30).timestamp())
    }
    write_labels(s3, D12, [row])

    (incident,), _ = read_incidents(s3, ReplayWindow(at(12, 10), at(12, 11)))

    assert incident.t0 == at(12, 10, 12)


def test_read_dataset_incidents_reads_every_day_between_the_first_and_the_last(s3):
    write_labels(s3, D11, [label(at(11, 9), "IG01", "high CPU usage")])
    # A day between them, not a dataset day: an incident there is read, so the scenario
    # derivation can refuse it instead of it being dropped.
    write_labels(s3, D12, [label(at(12, 9), "MG01", "high CPU usage")])
    write_labels(s3, D13, [label(at(13, 9), "IG02", "high CPU usage")])

    incidents = read_dataset_incidents(s3, [D11, D13])

    assert sorted(incidents) == [
        Incident(at(11, 9), "IG01", "high CPU usage"),
        Incident(at(12, 9), "MG01", "high CPU usage"),
        Incident(at(13, 9), "IG02", "high CPU usage"),
    ]


def test_read_dataset_incidents_allows_a_missing_day_between_dataset_days(s3):
    write_labels(s3, D11, [label(at(11, 9), "IG01", "high CPU usage")])
    write_labels(s3, D13, [])

    assert [i.component for i in read_dataset_incidents(s3, [D11, D13])] == ["IG01"]


def test_read_dataset_incidents_with_a_dataset_day_missing_raises_naming_it(s3):
    write_labels(s3, D11, [])

    with pytest.raises(MissingPartitionError, match=r"no partition for \['2021-03-13'\]"):
        read_dataset_incidents(s3, [D11, D13])
