import io
import json
from dataclasses import dataclass, field
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler

import pytest
from replayer_bronze import RealClockForbidden, capture
from test_replayer_run_registry import EXPERIMENT

from replayer import wait
from replayer.experiment import Experiment
from replayer.wait import (
    DETECTOR,
    HTTP_TIMEOUT_S,
    POLL_EVERY_S,
    FetchError,
    Published,
    Service,
    ServiceDone,
    ServiceNotReadyError,
    ServiceRunError,
    ServiceWaitTimeout,
    fetch_json,
    require_ready,
    services_under_test,
    wait_until_done,
)

URL = "http://127.0.0.1:28090"
RUN = "4f9c2a7e1b3d4c5e8f6a7b8c9d0e1f2a"
PREVIOUS_RUN = "0a1b2c3d4e5f60718293a4b5c6d7e8f9"
COUNTS = {"metric_app": 60, "metric_container": 5175, "log_service": 11305, "trace_span": 76571}


@pytest.fixture(autouse=True)
def no_real_clock(monkeypatch):
    monkeypatch.setattr(wait, "time", RealClockForbidden())


def status(run: str | None = RUN, done: bool = True, **changes: object) -> dict:
    """A status body as `service-anomaly-detector` serialises it (`tracker.rs`, `Status`)."""
    finished = run is not None and done
    body = {
        "build_version": "0.1.0+394f1df78fb6.dirty",
        "experiment_id": None if run is None else "bedd6a91aa47e0e2",
        "replay_run_id": run,
        "done": finished,
        "latest_available_time_ms": None if run is None else 1614826800000,
        "counts": dict(COUNTS) if run is not None else dict.fromkeys(COUNTS, 0),
        "expected_counts": dict(COUNTS) if finished else None,
        "counts_match": True if finished else None,
        "decode_errors": 0,
        "ignored": 0,
    }
    return body | changes


@dataclass
class FakeApi:
    """Answers each GET with the next body of its script; an exception is raised instead."""

    script: list[object]
    urls: list[str] = field(default_factory=list)

    def __call__(self, url: str) -> dict:
        self.urls.append(url)
        answer = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(answer, Exception):
            raise answer
        assert isinstance(answer, dict)
        return answer


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0
        self.slept: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def detector(*script: object) -> tuple[Service, FakeApi]:
    api = FakeApi(list(script))
    return Service(DETECTOR, URL, fetch=api), api


def wait_for(service: Service, timeout_s: float = 10.0, clock: FakeClock | None = None):
    return wait_until_done(service, Published(RUN, dict(COUNTS)), timeout_s, clock or FakeClock())


def test_services_under_test_with_a_detector_section_is_the_detector():
    service, _ = detector(status())

    assert services_under_test(EXPERIMENT, service) == [service]


def test_services_under_test_without_a_detector_section_is_none():
    experiment = Experiment("publish-only", {"name": "publish-only"}, "{}", "0" * 16)
    service, api = detector(status())

    assert services_under_test(experiment, service) == []
    assert api.urls == []


def test_require_ready_with_the_service_answering_asks_its_ready_route():
    service, api = detector({"status": "ready", "broker": "ok"})

    require_ready(service)

    assert api.urls == [f"{URL}/ready"]


def test_require_ready_with_the_service_down_names_it_its_url_and_the_error():
    service, _ = detector(FetchError(f"GET {URL}/ready: connection refused"))

    with pytest.raises(ServiceNotReadyError) as raised:
        require_ready(service)

    message = str(raised.value)
    assert message.startswith(f"{DETECTOR} is under test but not ready at {URL}/ready: ")
    assert "connection refused" in message


def test_wait_until_done_with_the_run_done_at_once_returns_its_version_and_counts():
    service, api = detector(status())
    clock = FakeClock()

    done = wait_for(service, clock=clock)

    assert done == ServiceDone(DETECTOR, "0.1.0+394f1df78fb6.dirty", COUNTS, 0.0)
    assert api.urls == [f"{URL}/status"]
    assert clock.slept == []


def test_wait_until_done_with_the_previous_run_still_shown_done_waits_for_this_one():
    service, api = detector(status(PREVIOUS_RUN), status(PREVIOUS_RUN), status())
    clock = FakeClock()

    done = wait_for(service, clock=clock)

    assert done.build_version == "0.1.0+394f1df78fb6.dirty"
    assert len(api.urls) == 3
    assert clock.slept == [POLL_EVERY_S, POLL_EVERY_S]
    assert done.wait_seconds == 2 * POLL_EVERY_S


def test_wait_until_done_before_any_start_message_keeps_polling():
    service, api = detector(status(None), status(done=False), status())

    wait_for(service)

    assert len(api.urls) == 3


def test_wait_until_done_with_the_run_not_done_keeps_polling_even_with_a_match_shown():
    service, api = detector(status(done=False, counts_match=True), status())

    wait_for(service)

    assert len(api.urls) == 2


def test_wait_until_done_with_a_done_flag_that_is_not_true_keeps_polling():
    service, api = detector(status(done="true"), status(done=1), status())

    wait_for(service)

    assert len(api.urls) == 3


def test_wait_until_done_with_the_service_briefly_unreachable_keeps_polling():
    service, api = detector(FetchError("GET /status: connection refused"), status())

    wait_for(service)

    assert len(api.urls) == 2


def test_wait_until_done_at_the_timeout_fails_with_what_the_status_last_showed():
    service, api = detector(status(PREVIOUS_RUN))
    clock = FakeClock()

    with pytest.raises(ServiceWaitTimeout) as raised:
        wait_for(service, timeout_s=3.0, clock=clock)

    message = str(raised.value)
    assert message.startswith(
        f"{DETECTOR} did not report replay run {RUN} done within 3.0 s. Its status last showed: "
    )
    assert message.endswith(f"last showed: {json.dumps(status(PREVIOUS_RUN))}")
    assert len(api.urls) == 7  # at 0, 0.5, ..., 3.0 s
    assert clock.now == 1003.0


def test_wait_until_done_at_the_timeout_without_any_answer_shows_the_last_error():
    service, _ = detector(FetchError(f"GET {URL}/status: connection refused"))

    with pytest.raises(ServiceWaitTimeout, match=r"last showed: no answer \(GET .*refused\)"):
        wait_for(service, timeout_s=1.0)


def test_wait_until_done_with_no_time_left_polls_once():
    service, api = detector(status(PREVIOUS_RUN))

    with pytest.raises(ServiceWaitTimeout):
        wait_for(service, timeout_s=0.0)

    assert len(api.urls) == 1


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"counts_match": False}, "counts_match is False"),
        ({"counts_match": None}, "counts_match is None"),
        ({"decode_errors": 2}, "decode_errors is 2"),
        ({"ignored": 1}, "ignored is 1"),
        ({"build_version": ""}, "build_version is ''"),
        ({"build_version": None}, "build_version is None"),
    ],
)
def test_wait_until_done_with_a_run_done_badly_fails_naming_the_problem(changes, problem):
    service, _ = detector(status(**changes))

    with pytest.raises(ServiceRunError) as raised:
        wait_for(service)

    assert str(raised.value) == f"{DETECTOR} finished replay run {RUN} with: {problem}"


def test_wait_until_done_with_counts_other_than_published_fails_naming_both():
    received = COUNTS | {"trace_span": 76570}
    service, _ = detector(status(counts=received))

    with pytest.raises(ServiceRunError) as raised:
        wait_for(service)

    assert str(raised.value) == (
        f"{DETECTOR} finished replay run {RUN} with: counts {received} differ from the "
        f"{COUNTS} published"
    )


def test_wait_until_done_with_several_problems_names_them_all():
    service, _ = detector(status(decode_errors=1, ignored=3))

    with pytest.raises(ServiceRunError, match="decode_errors is 1; ignored is 3$"):
        wait_for(service)


def test_wait_until_done_logs_the_version_the_run_and_the_wait(monkeypatch):
    records = capture(monkeypatch, wait.logger)
    service, _ = detector(status(done=False), status())

    wait_for(service)

    assert records == [
        f"{DETECTOR} 0.1.0+394f1df78fb6.dirty reports replay run {RUN} done after 0.5 s of "
        f"wait: {COUNTS}"
    ]


def test_wait_until_done_without_a_clock_uses_the_time_module(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(wait, "time", clock)
    service, _ = detector(status(done=False), status())

    wait_until_done(service, Published(RUN, dict(COUNTS)), 10.0)

    assert clock.slept == [POLL_EVERY_S]


@dataclass
class FakeResponse:
    body: bytes
    reads: list[int] = field(default_factory=list)

    def read(self, limit: int) -> bytes:
        self.reads.append(limit)
        return self.body[:limit]

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *_: object) -> None:
        pass


@dataclass
class FakeOpener:
    answer: object
    handlers: tuple = ()
    opened: list[tuple[str, float]] = field(default_factory=list)

    def open(self, url: str, timeout: float) -> object:
        self.opened.append((url, timeout))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def opener(monkeypatch, answer: object) -> FakeOpener:
    fake = FakeOpener(answer)

    def build(*handlers: object) -> FakeOpener:
        fake.handlers = handlers
        return fake

    monkeypatch.setattr(wait, "build_opener", build)
    return fake


def test_fetch_json_reads_the_object_with_a_timeout_and_no_proxy_even_one_set(monkeypatch):
    monkeypatch.setenv("http_proxy", "http://proxy.invalid:3128")
    response = FakeResponse(b'{"status": "ready", "broker": "ok"}')
    fake = opener(monkeypatch, response)

    assert fetch_json(f"{URL}/ready") == {"status": "ready", "broker": "ok"}

    assert fake.opened == [(f"{URL}/ready", HTTP_TIMEOUT_S)]
    ((handler,),) = [fake.handlers]
    assert isinstance(handler, ProxyHandler)
    assert handler.proxies == {}
    assert response.reads == [wait.MAX_BODY_BYTES]


def test_fetch_json_with_an_http_error_names_the_code_and_the_bounded_body(monkeypatch):
    body = FakeResponse(b'{"status":"not ready","broker":"unreachable"}')
    opener(monkeypatch, HTTPError(f"{URL}/ready", 503, "Service Unavailable", {}, body))  # type: ignore[arg-type]

    with pytest.raises(FetchError) as raised:
        fetch_json(f"{URL}/ready")

    assert str(raised.value) == (
        f'GET {URL}/ready: HTTP 503 {{"status":"not ready","broker":"unreachable"}}'
    )
    assert body.reads == [wait.MAX_BODY_BYTES]


def test_fetch_json_with_an_http_error_body_not_utf8_shows_it_replaced(monkeypatch):
    body = io.BytesIO(b"busy \xff")
    opener(monkeypatch, HTTPError(f"{URL}/ready", 500, "Internal", {}, body))  # type: ignore[arg-type]

    with pytest.raises(FetchError, match="HTTP 500 busy \ufffd$"):
        fetch_json(f"{URL}/ready")


def test_fetch_json_with_the_service_unreachable_names_the_reason(monkeypatch):
    opener(monkeypatch, URLError(ConnectionRefusedError(111, "Connection refused")))

    with pytest.raises(FetchError, match=rf"^GET {URL}/status: .*Connection refused"):
        fetch_json(f"{URL}/status")


def test_fetch_json_with_a_socket_timeout_raises_a_fetch_error(monkeypatch):
    opener(monkeypatch, TimeoutError("timed out"))

    with pytest.raises(FetchError, match=rf"^GET {URL}/status: timed out$"):
        fetch_json(f"{URL}/status")


def test_fetch_json_with_a_long_body_not_json_shows_its_first_200_bytes(monkeypatch):
    opener(monkeypatch, FakeResponse(b"<html>" + b"x" * 400))

    with pytest.raises(FetchError) as raised:
        fetch_json(f"{URL}/status")

    shown = b"<html>" + b"x" * 194
    assert str(raised.value) == f"GET {URL}/status: expected a JSON object, got {shown!r}"


@pytest.mark.parametrize("body", [b"not json", b"[1, 2]", b'"ready"'])
def test_fetch_json_with_a_body_that_is_not_a_json_object_raises(monkeypatch, body):
    opener(monkeypatch, FakeResponse(body))

    with pytest.raises(FetchError, match=rf"^GET {URL}/status: expected a JSON object, got "):
        fetch_json(f"{URL}/status")
