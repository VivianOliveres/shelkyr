"""End to end: the replayer, service-anomaly-detector and the score, on short real scenarios.

Needs `just up`, `bronze/Bank/` written, the environment of `infra-local/.env` (`just
test-integration` loads it) and `cargo`. The test builds the binary itself (`cargo build
--release`, a no-op when it is up to date): a binary built earlier could be older than the
source and still be the one whose version gets recorded. It starts the binary as its own
subprocess, on a free port of Shelkyr's range with only the variables it needs (the database
URL included: the detector writes its detections). It refuses to start while another
detector answers (`require_no_detector_answering`): two detectors on the topic would both
write the same runs. At the end it stops the process it started (its own PID, SIGTERM) and
removes what the replays created: their MLflow runs, their `detection` and `replay_run`
rows, and an `experiment` row only if the test created it.

- `experiments/skeleton.toml` on two scenarios: done, the bronze counts, nothing detected.
- `experiments/fixed-rate-15min.toml` on an incident scenario, twice: the detector writes a
  detection at each tick of the schedule, the run is scored, and its verdicts are those the
  ticks imply against the incident's detection window, derived here from the scenario, the
  period and the scoring constants. The second replay writes the same rows apart from the
  run id (`rca-evaluation`, rule 4). Its rows are read while the run is `scoring`, as
  another session sees it, never `published`.
- A row written by another hand after the detector reports the run done: the run fails
  before it is scored, since the rows are not the ones the detector reported.
- A scored replay whose scenario cuts a detection window (one built by hand: the catalogue
  holds none) is refused before anything is touched.
- The result of an experiment over the scenarios replayed (`scoring.experiment_result`): it
  pools the latest done run of each, re-scored from its rows to the score its replay logged,
  and logs one MLflow run, which the test removes with the replays.
"""

import dataclasses
import socket
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import mlflow
import psycopg
import pytest
from confluent_kafka import TopicPartition
from confluent_kafka.admin import AdminClient, OffsetSpec
from replayer_stack import bronze_counts, checked_config, remove_created

from config import Config
from replayer import replay as replay_module
from replayer.__main__ import replay
from replayer.contract import TOPIC
from replayer.experiment import Experiment, load_experiment
from replayer.isolation import SHELKYR_PORTS
from replayer.replay import ReplayRequest, ReplayResult
from replayer.run_registry import RunStatus, insert_replay_run
from replayer.wait import (
    DETECTOR,
    FetchError,
    Published,
    Service,
    ServiceDone,
    ServiceNotReadyError,
    fetch_json,
    wait_until_done,
)
from replayer.window import ReplayWindow
from scoring import replay_run as scoring_replay_run
from scoring.catalogue import catalogue_path, read_catalogue
from scoring.detection import (
    NAB_A_FP,
    WINDOW_AFTER_T0,
    WINDOW_BEFORE_T0,
    CutWindowError,
    Detection,
    Incident,
    exclusions_version,
    score_detections,
)
from scoring.exclusions import exclusions_path, read_exclusions
from scoring.experiment_result import (
    BREAKDOWN_ARTIFACT,
    RESULT_MLFLOW_EXPERIMENT,
    ExperimentResult,
    ResultRequest,
    compute_result,
    log_result,
)
from scoring.replay_run import MATCHING_ARTIFACT, DetectionCountError, read_detections
from scoring.scenarios import SCENARIO_LEAD, Scenario, ScenarioKind
from steps.normalize_bank import LABELS
from storage.datasets import BANK_EVENT_TIME
from storage.s3_client import S3Client

pytestmark = pytest.mark.integration

REPO = next(path for path in Path(__file__).resolve().parents if (path / "justfile").is_file())
CRATE = REPO / "service-anomaly-detector"
BINARY = CRATE / "target" / "release" / "service-anomaly-detector"
LOG = Path.home() / ".local" / "state" / "shelkyr" / "logs" / "itest-service-anomaly-detector.log"
# Ports of Shelkyr's range next to the detector's default, none of them in `.env.example`.
CANDIDATE_PORTS = range(28091, 28100)
BUILD_TIMEOUT_S = 900
READY_TIMEOUT_S = 60.0
STOP_TIMEOUT_S = 30.0
# Two of the shortest scenarios of the catalogue (50 minutes, one incident each).
REPLAYED = ("2021-03-04-02", "2021-03-04-04")


def scenario_named(name: str) -> Scenario:
    return read_catalogue(catalogue_path())[name]


def scored_request(experiment: Experiment, scenario: Scenario) -> ReplayRequest:
    return ReplayRequest(experiment, scenario.window, None, scenario=scenario)


@pytest.fixture(scope="module")
def config() -> Config:
    return checked_config()


def free_ports(count: int) -> list[str]:
    """Ports of CANDIDATE_PORTS nothing listens on now."""
    found = []
    for port in CANDIDATE_PORTS:
        assert port in SHELKYR_PORTS
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) != 0:
                found.append(str(port))
        if len(found) == count:
            return found
    raise AssertionError(f"fewer than {count} free ports in {CANDIDATE_PORTS}")


def build_detector() -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as log:
        built = subprocess.run(
            ["cargo", "build", "--release", "--quiet"],
            cwd=CRATE,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=BUILD_TIMEOUT_S,
            check=False,
        )
    assert built.returncode == 0, f"cargo build failed: see {LOG}"


def wait_ready(process: subprocess.Popen, url: str) -> None:
    deadline = time.monotonic() + READY_TIMEOUT_S
    while True:
        assert process.poll() is None, f"the detector exited with {process.returncode}: {LOG}"
        try:
            fetch_json(f"{url}/ready")
            return
        except FetchError as error:
            assert time.monotonic() < deadline, f"not ready in {READY_TIMEOUT_S}s: {error}"
        time.sleep(0.2)  # a poll interval, not a synchronisation: the deadline decides


def stop(process: subprocess.Popen) -> None:
    """The process this module started, and only it: SIGTERM, then SIGKILL if it hangs."""
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=STOP_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=STOP_TIMEOUT_S)


# A probe of one port: a detector answers its status in well under this.
PROBE_TIMEOUT_S = 2.0


def require_no_detector_answering(config: Config) -> None:
    """Refuse to start while a detector answers on the default port (`just detector`) or on a
    port of CANDIDATE_PORTS (one left by an earlier run of these tests): it consumes the
    topic too and would write the runs of this module, a second writer. Only asked, never
    signalled: the owner stops it."""
    ports = [config.anomaly_detector_port, *(str(port) for port in CANDIDATE_PORTS)]
    answering = []
    for port in ports:
        url = dataclasses.replace(config, anomaly_detector_port=port).anomaly_detector_url
        try:
            status = fetch_json(f"{url}/status", PROBE_TIMEOUT_S)
        except FetchError:  # nothing listens, or not a detector
            continue
        if "schema_sha256" in status:  # a field of the detector's status
            answering.append(url)
    if answering:
        pytest.fail(
            f"{DETECTOR} already answers at {', '.join(answering)} (`just detector`, or one "
            "left by an earlier test run). It would write this module's runs too: stop it, "
            "then rerun. The tests signal no process they did not start.",
            pytrace=False,
        )


def detector_env(config: Config, port: str) -> dict[str, str]:
    """The only variables the binary gets. The database URL holds a password: it goes to the
    process and nowhere else (never into a message)."""
    return {
        "SHELKYR_KAFKA_BOOTSTRAP_SERVERS": config.kafka_bootstrap_servers,
        "SHELKYR_DATABASE_URL": config.database_url or "",
        "SHELKYR_ANOMALY_DETECTOR_PORT": port,
        "SHELKYR_ANOMALY_DETECTOR_LOG": "info",
    }


@pytest.fixture(scope="module")
def detector_config(config) -> Iterator[Config]:
    """The configuration of a detector this module starts, built from the current source."""
    require_no_detector_answering(config)
    build_detector()
    (port,) = free_ports(1)
    own = dataclasses.replace(config, anomaly_detector_port=port)
    with LOG.open("a", encoding="utf-8") as log:
        process = subprocess.Popen(
            [BINARY], env=detector_env(config, port), stdout=log, stderr=subprocess.STDOUT
        )
    try:
        wait_ready(process, own.anomaly_detector_url)
        yield own
    finally:
        stop(process)
    assert process.returncode == 0, f"the detector stopped with {process.returncode}: {LOG}"


def stored_experiment(config: Config, experiment: Experiment) -> bool:
    with psycopg.connect(config.database_url or "") as db:
        row = db.execute(
            "SELECT 1 FROM experiment WHERE experiment_id = %s", (experiment.experiment_id,)
        ).fetchone()
    return row is not None


@pytest.fixture(scope="module")
def skeleton() -> Experiment:
    return load_experiment(REPO / "experiments" / "skeleton.toml")


@dataclass(frozen=True)
class Replays:
    scenarios: list[Scenario]
    results: list[ReplayResult]
    final_status: dict


@contextmanager
def recording(created_runs: list[str]) -> Iterator[None]:
    """Appends to `created_runs` every run a replay registers in the body, a failed one
    included: exactly what the cleanup removes."""

    def recorded(db: object, replay_run_id: str, *rest: object) -> None:
        created_runs.append(replay_run_id)
        insert_replay_run(db, replay_run_id, *rest)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(replay_module, "insert_replay_run", recorded)
        yield


@pytest.fixture(scope="module")
def replays(config, detector_config, skeleton) -> Iterator[Replays]:
    """Two replays of different scenarios against the same detector process."""
    created_experiment = not stored_experiment(config, skeleton)
    created_runs: list[str] = []
    scenarios = [scenario_named(name) for name in REPLAYED]
    try:
        with recording(created_runs):
            results = [
                replay(scored_request(skeleton, scenario), detector_config)
                for scenario in scenarios
            ]
        status = fetch_json(f"{detector_config.anomaly_detector_url}/status")
        yield Replays(scenarios, results, status)
    finally:
        experiment_id = skeleton.experiment_id if created_experiment else None
        remove_created(config, created_runs, experiment_id)


def test_replays_with_the_detector_end_done_with_its_version_and_the_bronze_counts(config, replays):
    version = replays.final_status["build_version"]
    runs = [result.replay_run_id for result in replays.results]
    with psycopg.connect(config.database_url or "") as db:
        stored = db.execute(
            "SELECT replay_run_id, status, service_versions, finished_at IS NOT NULL"
            " FROM replay_run WHERE replay_run_id = ANY(%s) ORDER BY started_at",
            (runs,),
        ).fetchall()

    assert stored == [(run, "done", {DETECTOR: version}, True) for run in runs]
    for result, scenario in zip(replays.results, replays.scenarios, strict=True):
        assert result.counts == bronze_counts(config, scenario.window)
        assert result.service_versions == {DETECTOR: version}


def test_replays_with_the_detector_log_its_version_and_counts_to_mlflow(config, replays):
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    for result in replays.results:
        logged = mlflow.get_run(result.replay_run_id).data

        assert logged.params[f"{DETECTOR}.build_version"] == replays.final_status["build_version"]
        for signal, count in result.counts.items():
            assert logged.metrics[f"{DETECTOR}.messages_{signal}"] == count
        assert logged.metrics[f"{DETECTOR}.detections"] == 0  # the skeleton detects nothing


def test_the_detector_ends_on_the_second_run_with_its_counts(replays):
    second = replays.results[1]

    assert replays.final_status["replay_run_id"] == second.replay_run_id
    assert replays.final_status["counts"] == second.counts
    assert replays.final_status["done"] is True


def watermarks(config: Config) -> tuple[int, int]:
    admin = AdminClient({"bootstrap.servers": config.kafka_bootstrap_servers})
    partition = TopicPartition(TOPIC, 0)
    low = admin.list_offsets({partition: OffsetSpec.earliest()}, request_timeout=10)
    high = admin.list_offsets({partition: OffsetSpec.latest()}, request_timeout=10)
    return low[partition].result().offset, high[partition].result().offset


def run_count(config: Config, experiment: Experiment) -> int:
    with psycopg.connect(config.database_url or "") as db:
        row = db.execute(
            "SELECT count(*) FROM replay_run WHERE experiment_id = %s", (experiment.experiment_id,)
        ).fetchone()
    return row[0] if row else 0


def test_replay_with_the_detector_not_running_fails_and_touches_nothing(config, skeleton):
    (port,) = free_ports(1)
    nobody = dataclasses.replace(config, anomaly_detector_port=port)
    before = (watermarks(config), run_count(config, skeleton))

    with pytest.raises(ServiceNotReadyError, match=f"{DETECTOR} is under test but not ready"):
        replay(scored_request(skeleton, scenario_named(REPLAYED[0])), nobody)

    assert (watermarks(config), run_count(config, skeleton)) == before


MINUTE = timedelta(minutes=1)
HOUR = timedelta(hours=1)
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
FIXED_RATE = "fixed-rate-15min"
FALSE_POSITIVE, MATCH, DUPLICATE = "false_positive", "match", "duplicate"


def single_incident_scenarios() -> Iterator[Scenario]:
    """The scenarios of the committed catalogue with one incident, a whole lead and no
    midnight inside: the t0 of each is its start plus the lead."""
    return (
        scenario
        for scenario in read_catalogue(catalogue_path()).values()
        if scenario.kind is ScenarioKind.INCIDENT
        and scenario.expected_incidents == 1
        and not scenario.lead_shortened
        and scenario.window.days() == [scenario.day]
    )


def single_incident_scenario() -> Scenario:
    return next(single_incident_scenarios())


def epoch_ticks(scenario: Scenario, period: timedelta) -> list[datetime]:
    """The ticks of a fixed rate anchored on the epoch that a replay of `scenario` answers:
    the multiples of `period` strictly after its start (the start message never fires) and
    before its end (the end marker never fires either)."""
    tick = EPOCH + ((scenario.start - EPOCH) // period + 1) * period
    ticks = []
    while tick < scenario.end:
        ticks.append(tick)
        tick += period
    return ticks


def in_detection_window(moment: datetime, t0: datetime) -> bool:
    """The detection window of the scoring, both bounds included (`scoring.detection`)."""
    return t0 - WINDOW_BEFORE_T0 <= moment <= t0 + WINDOW_AFTER_T0


def verdicts_at(moments: list[datetime], t0: datetime) -> list[str]:
    """The verdicts of detections at `moments`, in time order, against one incident: the
    first inside its window matches, the later ones inside are duplicates, the others are
    false positives."""
    verdicts, matched = [], False
    for moment in moments:
        if not in_detection_window(moment, t0):
            verdicts.append(FALSE_POSITIVE)
        else:
            verdicts.append(DUPLICATE if matched else MATCH)
            matched = True
    return verdicts


def fixed_rate_period(experiment: Experiment) -> timedelta:
    section = experiment.config["detector"]
    assert (section["algorithm"], section["anchor"]) == ("fixed_rate", "epoch"), section
    return timedelta(seconds=section["period_s"])


# A detection lands at the first message after its tick, and bronze has messages every few
# seconds: a tick whose verdict is the same this long after it gives its detection's verdict.
SETTLED_WITHIN = MINUTE


def settled(tick: datetime, t0: datetime) -> bool:
    return in_detection_window(tick, t0) == in_detection_window(tick + SETTLED_WITHIN, t0)


def scenario_with_every_verdict(period: timedelta) -> Scenario:
    """The first single-incident scenario whose ticks give a false positive, a match and a
    duplicate, none of them on a bound of the detection window: one replay shows the three
    verdicts, whatever the instant of the message that answers each tick."""
    every = {FALSE_POSITIVE, MATCH, DUPLICATE}
    for scenario in single_incident_scenarios():
        t0, ticks = scenario.start + SCENARIO_LEAD, epoch_ticks(scenario, period)
        if set(verdicts_at(ticks, t0)) == every and all(settled(tick, t0) for tick in ticks):
            return scenario
    raise AssertionError(f"no single-incident scenario shows every verdict every {period}")


@dataclass(frozen=True)
class FixedRateRuns:
    experiment: Experiment
    scenario: Scenario
    t0: datetime
    ticks: list[datetime]
    results: list[ReplayResult]
    # Per read of a run's `detection` rows: the run, then its status and whether its
    # finished_at is null, as another session saw them just before the read.
    reads: list[tuple[str, str, bool]]


@contextmanager
def observing_reads(config: Config, reads: list[tuple[str, str, bool]]) -> Iterator[None]:
    """Appends to `reads` the `replay_run` row of each run the score reads the rows of, as a
    separate session sees it at that moment: what a service checking it would see."""

    def observed(db: object, replay_run_id: str) -> list[Detection]:
        with psycopg.connect(config.database_url or "") as other:
            row = other.execute(
                "SELECT status, finished_at IS NULL FROM replay_run WHERE replay_run_id = %s",
                (replay_run_id,),
            ).fetchone()
        assert row is not None, f"no replay_run row {replay_run_id}"
        reads.append((replay_run_id, *row))
        return read_detections(db, replay_run_id)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(scoring_replay_run, "read_detections", observed)
        yield


@pytest.fixture(scope="module")
def fixed_rate(config, detector_config) -> Iterator[FixedRateRuns]:
    """Two replays of the same incident scenario with the fixed rate of the repository."""
    experiment = load_experiment(REPO / "experiments" / f"{FIXED_RATE}.toml")
    period = fixed_rate_period(experiment)
    scenario = scenario_with_every_verdict(period)
    created_experiment = not stored_experiment(config, experiment)
    created_runs: list[str] = []
    reads: list[tuple[str, str, bool]] = []
    try:
        with recording(created_runs), observing_reads(config, reads):
            results = [
                replay(scored_request(experiment, scenario), detector_config) for _ in range(2)
            ]
        t0 = scenario.start + SCENARIO_LEAD
        ticks = epoch_ticks(scenario, period)
        yield FixedRateRuns(experiment, scenario, t0, ticks, results, reads)
    finally:
        experiment_id = experiment.experiment_id if created_experiment else None
        remove_created(config, created_runs, experiment_id)


@dataclass(frozen=True)
class StoredDetection:
    sequence: int
    experiment_id: str
    stage: str
    detected_at: datetime
    component: str | None
    score: float | None
    evidence: dict


def stored_detections(config: Config, replay_run_id: str) -> list[StoredDetection]:
    """Every column of a run's `detection` rows but the run id, by sequence."""
    with psycopg.connect(config.database_url or "") as db:
        rows = db.execute(
            "SELECT sequence, experiment_id, stage, detected_at, component, score, evidence"
            " FROM detection WHERE replay_run_id = %s ORDER BY sequence",
            (replay_run_id,),
        ).fetchall()
    return [StoredDetection(*row) for row in rows]


def run_status(config: Config, replay_run_id: str) -> str | None:
    with psycopg.connect(config.database_url or "") as db:
        row = db.execute(
            "SELECT status FROM replay_run WHERE replay_run_id = %s", (replay_run_id,)
        ).fetchone()
    return None if row is None else row[0]


def test_fixed_rate_scenario_is_the_labels_incident(config, fixed_rate):
    # The expectation takes t0 as the scenario's start plus its lead: the labels agree.
    assert labelled_t0s(config, fixed_rate.scenario.window) == [
        fixed_rate.t0.astimezone(UTC).isoformat()
    ]


def test_fixed_rate_replays_end_done_with_the_rows_the_detector_reported(config, fixed_rate):
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    for result in fixed_rate.results:
        reported = mlflow.get_run(result.replay_run_id).data.metrics[f"{DETECTOR}.detections"]

        assert (result.status, run_status(config, result.replay_run_id)) == (
            RunStatus.DONE,
            RunStatus.DONE.value,
        )
        assert len(stored_detections(config, result.replay_run_id)) == reported > 0


def test_fixed_rate_rows_are_read_while_the_run_is_scoring_and_not_finished(fixed_rate):
    # Once per run, and the row already `scoring` when read: no service writes it any more.
    assert fixed_rate.reads == [(r.replay_run_id, "scoring", True) for r in fixed_rate.results]


def test_fixed_rate_detects_once_per_tick_at_the_first_message_after_it(config, fixed_rate):
    rows = stored_detections(config, fixed_rate.results[0].replay_run_id)
    period = fixed_rate_period(fixed_rate.experiment)

    assert [datetime.fromisoformat(row.evidence["tick"]) for row in rows] == fixed_rate.ticks
    assert [row.sequence for row in rows] == list(range(len(fixed_rate.ticks)))
    for row, tick in zip(rows, fixed_rate.ticks, strict=True):
        assert tick <= row.detected_at < min(tick + period, fixed_rate.scenario.end)
        assert (row.experiment_id, row.stage) == (fixed_rate.experiment.experiment_id, "fixed_rate")
        assert (row.component, row.score) == (None, None)


def test_fixed_rate_verdicts_are_those_its_ticks_imply(config, fixed_rate):
    result = fixed_rate.results[0]
    rows = stored_detections(config, result.replay_run_id)
    # A detection lands at the first message after its tick: it must fall on the same side
    # of the window's bounds as the tick, or the expectation from the ticks would not hold.
    for row, tick in zip(rows, fixed_rate.ticks, strict=True):
        if in_detection_window(tick, fixed_rate.t0) != in_detection_window(
            row.detected_at, fixed_rate.t0
        ):
            pytest.fail(f"tick {tick} and its detection at {row.detected_at} straddle a bound")

    assert result.score is not None
    assert [v.verdict.value for v in result.score.verdicts] == verdicts_at(
        fixed_rate.ticks, fixed_rate.t0
    )


def test_fixed_rate_replayed_again_writes_the_same_rows_apart_from_the_run_id(config, fixed_rate):
    first, second = (stored_detections(config, r.replay_run_id) for r in fixed_rate.results)

    assert first == second
    assert first


def test_fixed_rate_replay_logs_the_detection_metrics_to_its_mlflow_run(config, fixed_rate):
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    result = fixed_rate.results[0]
    logged = mlflow.get_run(result.replay_run_id).data
    rows = stored_detections(config, result.replay_run_id)
    verdicts = verdicts_at(fixed_rate.ticks, fixed_rate.t0)
    (matched,) = [row for row, v in zip(rows, verdicts, strict=True) if v == MATCH]
    delay_s = (matched.detected_at - fixed_rate.t0).total_seconds()

    metrics = {
        k: v
        for k, v in logged.metrics.items()
        if k.startswith("detection.") and not k.startswith("detection.nab_")
    }
    replayed = fixed_rate.scenario.end - fixed_rate.scenario.start
    normal = replayed - (WINDOW_BEFORE_T0 + WINDOW_AFTER_T0)
    assert metrics == {
        "detection.incidents": 1,
        "detection.incidents_detected": 1,
        # The fixed rate names no component: matched by time alone.
        "detection.incidents_found_on_own_component": 0,
        "detection.incidents_missed": 0,
        "detection.detections": len(rows),
        "detection.matches": verdicts.count(MATCH),
        "detection.duplicates": verdicts.count(DUPLICATE),
        "detection.false_positives": verdicts.count(FALSE_POSITIVE),
        "detection.replayed_hours": pytest.approx(replayed / HOUR),
        "detection.normal_period_hours": pytest.approx(normal / HOUR),
        # The scenario reaches no committed exclusion: nothing is excluded.
        "detection.excluded": 0,
        "detection.excluded_hours": 0.0,
        "detection.exclusions_strict": 0,
        "detection.exclusions_strict_detected": 0,
        "detection.exclusions_loose": 0,
        "detection.exclusions_loose_detected": 0,
        "detection.rate": 1.0,
        "detection.rate_ci_low": 1.0,
        "detection.rate_ci_high": 1.0,
        "detection.delay_median_s": pytest.approx(delay_s),
        "detection.delay_p90_s": pytest.approx(delay_s),
        "detection.false_positives_per_hour": pytest.approx(
            verdicts.count(FALSE_POSITIVE) / (normal / HOUR)
        ),
    }
    # NAB's score: its formula is held by hand in the unit tests; here, that the run logs
    # the module's score of its own stored rows, with the weights that produced it.
    nab = {k: v for k, v in logged.metrics.items() if k.startswith("detection.nab_")}
    incident = Incident(fixed_rate.t0, "the incident", "its reason")  # NAB reads neither
    detections = [Detection(r.sequence, r.detected_at, r.stage, r.component) for r in rows]
    committed = read_exclusions(exclusions_path())
    rescored = score_detections(
        [incident], detections, fixed_rate.scenario.window, committed
    ).metrics
    expected = {k: v for k, v in rescored.items() if k.startswith("detection.nab_")}
    assert len(expected) == 7
    assert nab == pytest.approx(expected)
    assert logged.params["scoring.nab_a_fp"] == str(NAB_A_FP)
    assert logged.params["scoring.exclusions_sha256"] == exclusions_version(committed)
    assert logged.params["scoring.window_before_t0_s"] == str(WINDOW_BEFORE_T0.total_seconds())
    assert logged.params["scoring.window_after_t0_s"] == str(WINDOW_AFTER_T0.total_seconds())
    assert logged.params["replayed_days"] == str(fixed_rate.scenario.day)
    assert logged.params["scenario"] == fixed_rate.scenario.name
    assert logged.params["scenario_kind"] == "incident"
    assert logged.params["scenario_expected_incidents"] == "1"


def logged_matching(run_id: str) -> dict:
    """The matching artifact of a run. Listed first: a download of a missing artifact is
    retried for minutes before it fails."""
    listed = [artifact.path for artifact in mlflow.MlflowClient().list_artifacts(run_id, "scoring")]
    assert listed == [MATCHING_ARTIFACT]
    return mlflow.artifacts.load_dict(f"runs:/{run_id}/{MATCHING_ARTIFACT}")


def test_fixed_rate_replay_logs_the_matching_a_reader_can_audit(config, fixed_rate):
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    result = fixed_rate.results[0]

    record = logged_matching(result.replay_run_id)

    verdicts = verdicts_at(fixed_rate.ticks, fixed_rate.t0)
    assert [(d["sequence"], d["verdict"]) for d in record["detections"]] == list(
        enumerate(verdicts)
    )
    t0 = fixed_rate.t0.astimezone(UTC).isoformat()
    ((incident,),) = [record["incidents"]]
    assert (incident["t0"], incident["detected"], incident["matched_sequence"]) == (
        t0,
        True,
        verdicts.index(MATCH),
    )


def insert_detection(config: Config, published: Published, experiment_id: str) -> None:
    """A row of the run written by another hand than the detector's."""
    with psycopg.connect(config.database_url or "", autocommit=True) as db:
        db.execute(
            "INSERT INTO detection (replay_run_id, sequence, experiment_id, stage, detected_at)"
            " VALUES (%s, 0, %s, 'itest', %s)",
            (published.replay_run_id, experiment_id, datetime.now(UTC)),
        )


def test_scored_replay_with_a_row_from_another_writer_fails_before_the_score(
    config, detector_config, skeleton
):
    scenario = scenario_named(REPLAYED[0])
    created_experiment = not stored_experiment(config, skeleton)
    created_runs: list[str] = []

    def done_then_written(service: Service, published: Published, timeout: float) -> ServiceDone:
        done = wait_until_done(service, published, timeout)
        insert_detection(config, published, skeleton.experiment_id)
        return done

    try:
        with recording(created_runs), pytest.MonkeyPatch.context() as patch:
            patch.setattr(replay_module, "wait_until_done", done_then_written)
            with pytest.raises(DetectionCountError, match="reported 0 committed"):
                replay(scored_request(skeleton, scenario), detector_config)
        (run,) = created_runs
        mlflow.set_tracking_uri(config.mlflow_tracking_uri)
        logged = mlflow.get_run(run).data

        assert run_status(config, run) == RunStatus.FAILED.value
        assert not any(name.startswith("detection.") for name in logged.metrics)
    finally:
        experiment_id = skeleton.experiment_id if created_experiment else None
        remove_created(config, created_runs, experiment_id)


def test_replays_without_detections_are_scored_with_none(config, replays):
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    for result, scenario in zip(replays.results, replays.scenarios, strict=True):
        logged = mlflow.get_run(result.replay_run_id).data
        record = logged_matching(result.replay_run_id)

        labelled = labelled_t0s(config, scenario.window)
        assert len(labelled) == scenario.expected_incidents
        assert logged.metrics["detection.detections"] == 0
        assert logged.metrics["detection.incidents"] == len(labelled)
        assert [incident["t0"] for incident in record["incidents"]] == labelled
        assert record["detections"] == []


def labelled_t0s(config: Config, window: ReplayWindow) -> list[str]:
    """The t0 of the labels inside `window`, read straight from bronze (not through the
    scoring), in UTC as the matching artifact writes them."""
    frame, _ = S3Client.from_config(config).read_days(LABELS, window.days())
    t0s = sorted(t0 for (t0,) in frame.select(BANK_EVENT_TIME).iter_rows())
    return [t0.astimezone(UTC).isoformat() for t0 in t0s if window.start <= t0 < window.end]


def test_scored_replay_cutting_a_detection_window_is_refused_before_anything(config, skeleton):
    # No detector listens: the refusal comes before the service is even asked.
    (port,) = free_ports(1)
    nobody = dataclasses.replace(config, anomaly_detector_port=port)
    real = single_incident_scenario()
    t0 = real.start + SCENARIO_LEAD
    # A scenario the catalogue cannot hold: its end falls inside the incident's window.
    cut = dataclasses.replace(
        real, name="itest-cut", start=t0 - 5 * MINUTE, end=t0 + 5 * MINUTE, expected_incidents=1
    )
    before = (watermarks(config), run_count(config, skeleton))

    with pytest.raises(CutWindowError, match="its end .* falls inside"):
        replay(scored_request(skeleton, cut), nobody)

    assert (watermarks(config), run_count(config, skeleton)) == before


def result_of(config: Config, request: ResultRequest) -> ExperimentResult:
    with psycopg.connect(config.database_url or "", autocommit=True) as db:
        return compute_result(db, S3Client.from_config(config), request)


def test_result_over_the_replayed_scenarios_pools_their_runs_and_logs_one_run(
    config, replays, skeleton
):
    request = ResultRequest(skeleton, tuple(replays.scenarios))
    result = result_of(config, request)
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    run_id = log_result(result)
    try:
        logged = mlflow.get_run(run_id)
        listed = [a.path for a in mlflow.MlflowClient().list_artifacts(run_id, "result")]
        breakdown = mlflow.artifacts.load_dict(f"runs:/{run_id}/{BREAKDOWN_ARTIFACT}")
    finally:
        mlflow.delete_run(run_id)

    ids = [r.replay_run_id for r in replays.results]
    assert [run.replay_run_id for run in result.runs] == ids
    incidents = sum(scenario.expected_incidents for scenario in replays.scenarios)
    assert result.pooled.metrics["detection.incidents"] == incidents
    assert result.pooled.metrics["detection.detections"] == 0  # the skeleton detects nothing
    assert result.pooled.metrics["detection.rate"] == 0.0
    experiment = mlflow.get_experiment(logged.info.experiment_id)
    assert experiment.name == RESULT_MLFLOW_EXPERIMENT
    assert logged.data.tags["experiment_id"] == skeleton.experiment_id
    assert logged.data.tags["report_excluded"] == "false"
    assert logged.data.params["replay_run_ids"] == ",".join(ids)
    assert logged.data.params["scenarios"] == ",".join(REPLAYED)
    assert logged.data.metrics["detection.incidents"] == incidents
    assert sorted(listed) == [
        "result/breakdown.json",
        "result/runs.json",
        "result/table.txt",
    ]
    assert sum(c["missed"] for c in breakdown["reason"].values()) == incidents


def test_result_takes_the_latest_of_two_runs_and_rescores_it_to_its_logged_score(
    config, fixed_rate
):
    result = result_of(config, ResultRequest(fixed_rate.experiment, (fixed_rate.scenario,)))

    (run,) = result.runs
    assert run.replay_run_id == fixed_rate.results[1].replay_run_id
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    logged = mlflow.get_run(run.replay_run_id).data.metrics
    assert result.pooled.metrics == {
        name: value for name, value in logged.items() if name.startswith("detection.")
    }
