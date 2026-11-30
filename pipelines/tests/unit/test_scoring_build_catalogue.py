"""The catalogue command, on a lake under `tmp_path`: raw telemetry directories and labels
partitions of production shape, invented incidents."""

from datetime import date

import pytest
from replayer_bronze import D04, D05, at
from scoring_labels import label, write_labels

from config import load_config
from replayer.isolation import ForeignEndpointError
from scoring import build_catalogue
from scoring.catalogue import read_catalogue
from scoring.scenarios import ScenarioKind
from storage.paths import RAW_BANK_TELEMETRY
from storage.s3_client import S3Client

ENV = {
    "SHELKYR_DATABASE_URL": "postgresql://u:invented-pw@127.0.0.1:25432/shelkyr",
    "SHELKYR_S3_ACCESS_KEY_ID": "invented-id",
    "SHELKYR_S3_SECRET_ACCESS_KEY": "invented-secret",
}


@pytest.fixture
def s3(tmp_path) -> S3Client:
    """Two telemetry directories, the 4th with two close incidents, the 5th with none."""
    lake = tmp_path / "lake"
    for name in ("2021_03_04", "2021_03_05"):
        (lake / RAW_BANK_TELEMETRY / name).mkdir(parents=True)
    s3 = S3Client.for_directory(lake)
    write_labels(
        s3,
        D04,
        [
            label(at(4, 10), "Tomcat01", "high CPU usage"),
            label(at(4, 10, 30), "Mysql02", "network latency"),
        ],
    )
    write_labels(s3, D05, [])
    return s3


def test_build_derives_the_scenarios_of_the_telemetry_days_from_the_labels(s3):
    scenarios = build_catalogue.build(s3)

    assert [(s.name, s.kind, s.expected_incidents) for s in scenarios] == [
        ("2021-03-04-day", ScenarioKind.DAY, 2),
        ("2021-03-04-01", ScenarioKind.INCIDENT, 2),
        ("2021-03-05-day", ScenarioKind.DAY, 0),
    ]
    assert scenarios[-1].day == date(2021, 3, 5)


def test_main_writes_the_catalogue_file(s3, tmp_path, monkeypatch):
    (tmp_path / "repo").mkdir()  # the repository exists; its scenarios/ directory may not
    path = tmp_path / "repo" / "scenarios" / "bank.toml"
    monkeypatch.setattr(build_catalogue, "get_config", lambda: load_config(ENV))
    monkeypatch.setattr(build_catalogue.S3Client, "from_config", lambda config: s3)
    monkeypatch.setattr(build_catalogue, "catalogue_path", lambda: path)

    assert build_catalogue.main() == 0

    assert list(read_catalogue(path)) == ["2021-03-04-day", "2021-03-04-01", "2021-03-05-day"]


def test_main_run_again_rewrites_the_same_file(s3, tmp_path, monkeypatch):
    (tmp_path / "repo").mkdir()
    path = tmp_path / "repo" / "scenarios" / "bank.toml"
    monkeypatch.setattr(build_catalogue, "get_config", lambda: load_config(ENV))
    monkeypatch.setattr(build_catalogue.S3Client, "from_config", lambda config: s3)
    monkeypatch.setattr(build_catalogue, "catalogue_path", lambda: path)
    build_catalogue.main()
    first = path.read_bytes()

    assert build_catalogue.main() == 0

    assert path.read_bytes() == first


def test_main_with_a_foreign_endpoint_writes_nothing(s3, tmp_path, monkeypatch):
    (tmp_path / "repo").mkdir()  # the repository exists; its scenarios/ directory may not
    path = tmp_path / "repo" / "scenarios" / "bank.toml"
    foreign = ENV | {"SHELKYR_S3_ENDPOINT_URL": "http://127.0.0.1:9000"}
    monkeypatch.setattr(build_catalogue, "get_config", lambda: load_config(foreign))
    monkeypatch.setattr(build_catalogue.S3Client, "from_config", lambda config: s3)
    monkeypatch.setattr(build_catalogue, "catalogue_path", lambda: path)

    with pytest.raises(ForeignEndpointError, match="SHELKYR_S3_ENDPOINT_URL"):
        build_catalogue.main()

    assert not path.exists()
