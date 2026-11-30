import json
import socket
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field

import pytest
from replayer_bronze import RealClockForbidden, capture
from test_replayer_run_registry import EXPERIMENT

from replayer import wait
from replayer.contract import schema_sha256
from replayer.experiment import Experiment
from replayer.isolation import SHELKYR_PORTS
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
    deadline_socket,
    fetch_json,
    require_ready,
    sections_under_test,
    services_under_test,
    wait_until_done,
)

URL = "http://127.0.0.1:28090"
RUN = "4f9c2a7e1b3d4c5e8f6a7b8c9d0e1f2a"
PREVIOUS_RUN = "0a1b2c3d4e5f60718293a4b5c6d7e8f9"
COUNTS = {"metric_app": 60, "metric_container": 5175, "log_service": 11305, "trace_span": 76571}
START_OFFSET = 1_661_054
# Another schema's hash, as a service built before a schema change reports it.
OTHER_SCHEMA = "0" * 64


@pytest.fixture(autouse=True)
def no_real_clock(monkeypatch):
    monkeypatch.setattr(wait, "time", RealClockForbidden())


def status(run: str | None = RUN, done: bool = True, **changes: object) -> dict:
    """A status body as `service-anomaly-detector` serialises it (`tracker.rs`, `Status`)."""
    finished = run is not None and done
    body = {
        "build_version": "0.1.0+394f1df78fb6",
        "experiment_id": None if run is None else "bedd6a91aa47e0e2",
        "replay_run_id": run,
        "done": finished,
        "latest_available_time_ms": None if run is None else 1614826800000,
        "start_offset": None if run is None else START_OFFSET,
        "schema_sha256": schema_sha256(),
        "counts": dict(COUNTS) if run is not None else dict.fromkeys(COUNTS, 0),
        "expected_counts": dict(COUNTS) if finished else None,
        "counts_match": True if finished else None,
        "decode_errors": 0,
        "ignored": 0,
        "detections": 0,
        "error": None,
    }
    return body | changes


@dataclass
class FakeApi:
    """Answers each GET with the next body of its script; an exception is raised instead."""

    script: list[object]
    urls: list[str] = field(default_factory=list)
    timeouts: list[float] = field(default_factory=list)

    def __call__(self, url: str, timeout_s: float | None = None) -> dict:
        self.urls.append(url)
        self.timeouts.append(timeout_s)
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


def published() -> Published:
    return Published(RUN, dict(COUNTS), START_OFFSET)


def wait_for(service: Service, timeout_s: float = 10.0, clock: FakeClock | None = None):
    return wait_until_done(service, published(), timeout_s, clock or FakeClock())


def test_services_under_test_with_a_detector_section_is_the_detector():
    service, _ = detector(status())

    assert services_under_test(EXPERIMENT, service) == [service]


def test_services_under_test_without_a_detector_section_is_none():
    experiment = Experiment("publish-only", {"name": "publish-only"}, "{}", "0" * 16)
    service, api = detector(status())

    assert services_under_test(experiment, service) == []
    assert api.urls == []


def test_sections_under_test_with_a_detector_section_names_it():
    assert sections_under_test(EXPERIMENT) == ["detector"]


def test_sections_under_test_without_a_service_section_is_none():
    experiment = Experiment("publish-only", {"name": "publish-only", "note": {}}, "{}", "0" * 16)

    assert sections_under_test(experiment) == []


def test_require_ready_asks_its_ready_route_then_its_status_with_the_request_bound():
    service, api = detector({"status": "ready", "broker": "ok"}, status(None))

    require_ready(service)

    assert api.urls == [f"{URL}/ready", f"{URL}/status"]
    assert api.timeouts == [HTTP_TIMEOUT_S, HTTP_TIMEOUT_S]


def test_require_ready_with_the_service_down_names_it_its_url_and_the_error():
    service, _ = detector(FetchError(f"GET {URL}/ready: connection refused"))

    with pytest.raises(ServiceNotReadyError) as raised:
        require_ready(service)

    message = str(raised.value)
    assert message.startswith(f"{DETECTOR} is under test but not ready at {URL}/ready: ")
    assert "connection refused" in message


def test_require_ready_with_its_status_unreachable_names_the_status_route():
    service, _ = detector({"status": "ready"}, FetchError(f"GET {URL}/status: timed out"))

    with pytest.raises(ServiceNotReadyError, match=rf"not ready at {URL}/status: GET .*timed out"):
        require_ready(service)


def test_require_ready_with_another_schema_compiled_in_refuses_naming_both_hashes():
    service, _ = detector({"status": "ready"}, status(None, schema_sha256=OTHER_SCHEMA))

    with pytest.raises(ServiceNotReadyError) as raised:
        require_ready(service)

    assert str(raised.value) == (
        f"{DETECTOR} is under test but decodes with schema {OTHER_SCHEMA!r}, the replayer "
        f"encodes with {schema_sha256()!r}: rebuild and restart the service (`just detector`)"
    )


def test_require_ready_with_a_service_reporting_no_schema_refuses_asking_a_rebuild():
    older = status(None)
    del older["schema_sha256"]
    service, _ = detector({"status": "ready"}, older)

    with pytest.raises(ServiceNotReadyError) as raised:
        require_ready(service)

    assert str(raised.value) == (
        f"{DETECTOR} is under test but reports no schema_sha256: it predates the check, "
        "rebuild and restart the service (`just detector`)"
    )


def test_wait_until_done_with_the_run_done_at_once_returns_its_version_and_counts():
    service, api = detector(status())
    clock = FakeClock()

    done = wait_for(service, clock=clock)

    assert done == ServiceDone(DETECTOR, "0.1.0+394f1df78fb6", COUNTS, 0.0, 0)
    assert api.urls == [f"{URL}/status"]
    assert clock.slept == []


def test_wait_until_done_with_the_previous_run_still_shown_done_waits_for_this_one():
    service, api = detector(status(PREVIOUS_RUN), status(PREVIOUS_RUN), status())
    clock = FakeClock()

    done = wait_for(service, clock=clock)

    assert done.build_version == "0.1.0+394f1df78fb6"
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


def test_wait_until_done_with_a_malformed_answer_keeps_polling_until_the_deadline():
    # fetch_json turns a bad status line into a FetchError: one malformed answer is a retry.
    bad = FetchError(f"GET {URL}/status: BadStatusLine: garbage")
    service, api = detector(bad, bad, status())

    wait_for(service)

    assert len(api.urls) == 3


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


def test_wait_until_done_bounds_each_request_by_the_time_left_and_a_poll_period():
    # A request that may last HTTP_TIMEOUT_S would outlast a deadline closer than that.
    service, api = detector(status(PREVIOUS_RUN))

    with pytest.raises(ServiceWaitTimeout):
        wait_for(service, timeout_s=3.0)

    assert api.timeouts == [3.0, 2.5, 2.0, 1.5, 1.0, 0.5, POLL_EVERY_S]


def test_wait_until_done_with_a_long_timeout_bounds_each_request_by_the_http_timeout():
    service, api = detector(status(PREVIOUS_RUN), status())

    wait_for(service, timeout_s=600.0)

    assert api.timeouts == [HTTP_TIMEOUT_S, HTTP_TIMEOUT_S]


def test_wait_until_done_at_the_timeout_without_any_answer_shows_the_last_error():
    service, _ = detector(FetchError(f"GET {URL}/status: connection refused"))

    with pytest.raises(ServiceWaitTimeout, match=r"last showed: no answer \(GET .*refused\)"):
        wait_for(service, timeout_s=1.0)


def test_wait_until_done_with_no_time_left_polls_once():
    service, api = detector(status(PREVIOUS_RUN))

    with pytest.raises(ServiceWaitTimeout):
        wait_for(service, timeout_s=0.0)

    assert len(api.urls) == 1
    assert api.timeouts == [POLL_EVERY_S]


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"counts_match": False}, "counts_match is False"),
        ({"counts_match": None}, "counts_match is None"),
        ({"counts_match": 1}, "counts_match is 1"),
        ({"decode_errors": 2}, "decode_errors is 2"),
        ({"decode_errors": False}, "decode_errors is False"),
        ({"decode_errors": 0.0}, "decode_errors is 0.0"),
        ({"decode_errors": None}, "decode_errors is None"),
        ({"ignored": 1}, "ignored is 1"),
        ({"ignored": False}, "ignored is False"),
        ({"ignored": 0.0}, "ignored is 0.0"),
        ({"build_version": ""}, "build_version is ''"),
        ({"build_version": None}, "build_version is None"),
        ({"start_offset": START_OFFSET + 1}, f"start_offset is {START_OFFSET + 1}, the run's"),
        ({"start_offset": float(START_OFFSET)}, f"start_offset is {float(START_OFFSET)}, the"),
        ({"start_offset": None}, "start_offset is None, the run's start message is at"),
        ({"detections": -1}, "detections is -1, expected a count of rows"),
        ({"detections": True}, "detections is True, expected a count of rows"),
        ({"detections": 2.0}, "detections is 2.0, expected a count of rows"),
        ({"detections": "2"}, "detections is '2', expected a count of rows"),
        ({"detections": None}, "detections is None, expected a count of rows"),
    ],
)
def test_wait_until_done_with_a_run_done_badly_fails_naming_the_problem(changes, problem):
    service, _ = detector(status(**changes))

    with pytest.raises(ServiceRunError) as raised:
        wait_for(service)

    assert str(raised.value).startswith(f"{DETECTOR} finished replay run {RUN} with: {problem}")


def test_wait_until_done_returns_the_detections_the_service_reported_committed():
    service, _ = detector(status(detections=3))

    assert wait_for(service).detections == 3


def test_wait_until_done_with_a_status_without_detections_fails_naming_the_field():
    older = status()
    del older["detections"]
    service, _ = detector(older)

    with pytest.raises(ServiceRunError, match="detections is None, expected a count of rows"):
        wait_for(service)


ERROR = "detection 0 was not written: no answer from the database within 10 s"


@pytest.mark.parametrize("done", [False, True])
def test_wait_until_done_with_this_run_in_error_fails_at_once_with_its_message(done):
    service, api = detector(status(done=done, error=ERROR), status())
    clock = FakeClock()

    with pytest.raises(ServiceRunError) as raised:
        wait_for(service, clock=clock)

    assert str(raised.value) == f"{DETECTOR} reports replay run {RUN} in error: {ERROR}"
    assert (len(api.urls), clock.slept) == (1, [])


def test_wait_until_done_with_the_previous_run_in_error_waits_for_this_one():
    service, api = detector(status(PREVIOUS_RUN, done=False, error=ERROR), status())

    assert wait_for(service).build_version == "0.1.0+394f1df78fb6"
    assert len(api.urls) == 2


def test_wait_until_done_with_another_start_offset_says_the_run_was_not_read_from_its_start():
    service, _ = detector(status(start_offset=START_OFFSET - 74_247))

    with pytest.raises(ServiceRunError) as raised:
        wait_for(service)

    assert str(raised.value) == (
        f"{DETECTOR} finished replay run {RUN} with: start_offset is {START_OFFSET - 74_247}, "
        f"the run's start message is at {START_OFFSET}: it did not read this run from its start"
    )


def test_wait_until_done_with_a_start_offset_of_true_is_refused():
    # True == 1 in Python: a run started at offset 1 would accept it.
    service, _ = detector(status(start_offset=True))

    with pytest.raises(ServiceRunError, match="start_offset is True"):
        wait_until_done(service, Published(RUN, dict(COUNTS), 1), 10.0, FakeClock())


def test_wait_until_done_with_another_schema_at_the_end_fails_naming_it():
    service, _ = detector(status(schema_sha256=OTHER_SCHEMA))

    with pytest.raises(
        ServiceRunError, match=f"decodes with schema '{OTHER_SCHEMA}', the replayer"
    ):
        wait_for(service)


def test_wait_until_done_with_no_schema_at_the_end_asks_a_rebuild():
    older = status()
    del older["schema_sha256"]
    service, _ = detector(older)

    with pytest.raises(ServiceRunError, match="reports no schema_sha256: it predates the check"):
        wait_for(service)


@pytest.mark.parametrize(
    "received",
    [
        COUNTS | {"trace_span": 76570},
        COUNTS | {"trace_span": 76571.0},
        COUNTS | {"metric_app": 60.0},
        {name: count for name, count in COUNTS.items() if name != "log_service"},
        None,
        [60, 5175, 11305, 76571],
    ],
)
def test_wait_until_done_with_counts_other_than_published_fails_naming_both(received):
    service, _ = detector(status(counts=received))

    with pytest.raises(ServiceRunError) as raised:
        wait_for(service)

    assert str(raised.value) == (
        f"{DETECTOR} finished replay run {RUN} with: counts {received} differ from the "
        f"{COUNTS} published"
    )


def test_wait_until_done_with_a_count_of_true_for_one_message_is_refused():
    # True == 1: a window of one row per signal would accept `true` for each count.
    service, _ = detector(status(counts=dict.fromkeys(COUNTS, True)))

    with pytest.raises(ServiceRunError, match="counts .* differ"):
        wait_until_done(
            service, Published(RUN, dict.fromkeys(COUNTS, 1), START_OFFSET), 10.0, FakeClock()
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
        f"{DETECTOR} 0.1.0+394f1df78fb6 reports replay run {RUN} done after 0.5 s of wait: {COUNTS}"
    ]


def test_wait_until_done_without_a_clock_uses_the_time_module(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(wait, "time", clock)
    service, _ = detector(status(done=False), status())

    wait_until_done(service, published(), 10.0)

    assert clock.slept == [POLL_EVERY_S]


@pytest.mark.parametrize(
    ("version", "committed"),
    [
        ("0.1.0+394f1df78fb6", True),
        ("0.1.0+394f1df78fb6.dirty", False),
        ("0.1.0+unknown", False),
        ("0.1.0+unknown.dirty", False),
    ],
)
def test_service_done_build_committed_only_for_a_commit_s_clean_build(version, committed):
    assert ServiceDone(DETECTOR, version, COUNTS, 0.0, 0).build_committed is committed


# Below: fetch_json end to end, against a peer the test holds. Nothing waits on a real
# timeout to fail, whatever a mutant does: a peer's answer is written before the call and its
# end shut for writing, so the client always reaches the answer's end or EOF at once; the
# request is read back afterwards without blocking. No test port is shared between processes
# (mutmut runs mutants in parallel): the peers are socket pairs, not ports, except in the one
# test of a real TCP connection, whose listener only that test reaches.
URL_OF_PEER = "http://127.0.0.1:29899"
# A socket pair holds this much unread: a larger answer would block its write.
PEER_ANSWER_MAX = 100_000


@dataclass
class Peer:
    """The service's end of each connection fetch_json opens, through a patched
    `socket.create_connection`."""

    answer: bytes
    connects: list[tuple[tuple, float]] = field(default_factory=list)
    _ends: list[socket.socket] = field(default_factory=list)

    def create_connection(self, address: tuple, timeout: float) -> socket.socket:
        assert len(self.answer) <= PEER_ANSWER_MAX, "the answer would not fit unread"
        self.connects.append((address, timeout))
        ours, theirs = socket.socketpair()
        theirs.setblocking(False)  # an answer that does not fit fails here, never waits
        theirs.sendall(self.answer)
        theirs.shutdown(socket.SHUT_WR)
        self._ends.append(theirs)
        return ours

    def requests(self) -> list[bytes]:
        """What each connection sent, as far as it is there now."""
        sent = []
        for end in self._ends:
            data = b""
            try:
                while chunk := end.recv(65536):
                    data += chunk
            except BlockingIOError:
                pass
            sent.append(data)
        return sent

    def close(self) -> None:
        for end in self._ends:
            end.close()


@pytest.fixture
def peer(monkeypatch) -> Iterator:
    made: list[Peer] = []

    def answering(answer: bytes) -> Peer:
        made.append(Peer(answer))
        monkeypatch.setattr(wait.socket, "create_connection", made[-1].create_connection)
        return made[-1]

    yield answering
    for one in made:
        one.close()


def no_connection(monkeypatch) -> None:
    def refuse(address: tuple, timeout: float) -> socket.socket:
        raise AssertionError(f"a connection to {address} was attempted")

    monkeypatch.setattr(wait.socket, "create_connection", refuse)


def http_answer(status_line: str, body: bytes, *headers: str) -> bytes:
    head = [status_line, f"Content-Length: {len(body)}", *headers, "Connection: close"]
    return ("\r\n".join(head) + "\r\n\r\n").encode() + body


def test_fetch_json_over_a_real_loopback_connection_with_a_proxy_set_reads_the_object(
    monkeypatch,
):
    # The one test on a real port: a listener of its own, held for the whole test; the
    # server answers at once and closes, so the client never waits on it.
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")  # ignored: the request goes direct
    listener = own_listener()
    port = listener.getsockname()[1]
    received: list[bytes] = []

    def serve_once() -> None:
        try:
            connection, _ = listener.accept()
            with connection:
                connection.sendall(http_answer("HTTP/1.1 200 OK", b'{"status": "ready"}'))
                connection.shutdown(socket.SHUT_WR)
                request = b""
                while b"\r\n\r\n" not in request and (chunk := connection.recv(4096)):
                    request += chunk
                received.append(request)
        except OSError:  # the test's own wake-up connection, already closed
            return

    server = threading.Thread(target=serve_once, daemon=True)
    server.start()
    try:
        answer = fetch_json(f"http://127.0.0.1:{port}/ready")
    finally:
        # Closing a listener does not wake an accept() already waiting (Linux): a connection
        # of the test's own does, so the thread ends at once even if fetch_json never came.
        socket.create_connection(("127.0.0.1", port)).close()
        server.join()
        listener.close()

    assert answer == {"status": "ready"}
    (request,) = received
    assert request.split(b"\r\n")[0] == b"GET /ready HTTP/1.1"
    assert f"Host: 127.0.0.1:{port}".encode() in request.split(b"\r\n")


def own_listener() -> socket.socket:
    """A listener on the first free port of 29800-29899, in Shelkyr's range and in no
    `.env.example`. SO_REUSEADDR: the closed connections of earlier runs stay in TIME_WAIT
    for a minute and would hold the port. Bound and listening at once: two processes may
    bind one port with SO_REUSEADDR, but only one can listen on it."""
    for port in range(29800, 29900):
        assert port in SHELKYR_PORTS
        listener = socket.socket()
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind(("127.0.0.1", port))
            listener.listen()
        except OSError:
            listener.close()
            continue
        return listener
    raise AssertionError("no free port in 29800-29899")


def test_fetch_json_sends_a_plain_get_of_the_path_and_query_to_the_url_s_address(peer):
    one = peer(http_answer("HTTP/1.1 200 OK", b"{}"))

    fetch_json(f"{URL_OF_PEER}/status?run=x", timeout_s=3.0)
    fetch_json(URL_OF_PEER)

    assert [address for address, _ in one.connects] == [("127.0.0.1", 29899)] * 2
    lines = [request.split(b"\r\n") for request in one.requests()]
    assert [request[0] for request in lines] == [b"GET /status?run=x HTTP/1.1", b"GET / HTTP/1.1"]
    assert all(b"Host: 127.0.0.1:29899" in request for request in lines)


def test_fetch_json_with_a_redirect_refuses_it_and_connects_nowhere_else(peer):
    one = peer(http_answer("HTTP/1.1 302 Found", b"", "Location: http://127.0.0.1:29898/status"))

    with pytest.raises(FetchError) as raised:
        fetch_json(f"{URL_OF_PEER}/status")

    assert str(raised.value) == (
        f"GET {URL_OF_PEER}/status: HTTP 302 redirect to 'http://127.0.0.1:29898/status' "
        "refused: a service under test answers itself"
    )
    assert [address for address, _ in one.connects] == [("127.0.0.1", 29899)]


@pytest.mark.parametrize("code", [300, 399])
def test_fetch_json_with_any_3xx_refuses_it_as_a_redirect(peer, code):
    peer(http_answer(f"HTTP/1.1 {code} Other", b"", "location: http://127.0.0.1:29898/"))

    with pytest.raises(FetchError) as raised:
        fetch_json(f"{URL_OF_PEER}/status")

    assert str(raised.value) == (
        f"GET {URL_OF_PEER}/status: HTTP {code} redirect to 'http://127.0.0.1:29898/' "
        "refused: a service under test answers itself"
    )


@pytest.mark.parametrize("code", [201, 400])
def test_fetch_json_with_a_status_that_is_neither_200_nor_a_redirect_is_an_http_error(peer, code):
    peer(http_answer(f"HTTP/1.1 {code} Other", b"{}"))

    with pytest.raises(FetchError) as raised:
        fetch_json(f"{URL_OF_PEER}/status")

    assert str(raised.value) == f"GET {URL_OF_PEER}/status: HTTP {code} {{}}"


def test_fetch_json_with_an_http_error_names_the_code_and_the_bounded_body(peer):
    body = b'{"status":"not ready","broker":"unreachable"}'
    peer(http_answer("HTTP/1.1 503 Service Unavailable", body))

    with pytest.raises(FetchError) as raised:
        fetch_json(f"{URL_OF_PEER}/ready")

    assert str(raised.value) == f"GET {URL_OF_PEER}/ready: HTTP 503 {body.decode()}"


def test_fetch_json_with_an_http_error_body_not_utf8_shows_it_replaced(peer):
    peer(http_answer("HTTP/1.1 500 Internal", b"busy \xff"))

    with pytest.raises(FetchError, match="HTTP 500 busy \ufffd$"):
        fetch_json(f"{URL_OF_PEER}/ready")


def test_fetch_json_with_a_malformed_status_line_raises_a_fetch_error_naming_it(peer):
    peer(b"garbage\r\n\r\n")

    with pytest.raises(FetchError, match=rf"^GET {URL_OF_PEER}/status: BadStatusLine: "):
        fetch_json(f"{URL_OF_PEER}/status")


def test_fetch_json_with_an_endless_header_line_raises_a_fetch_error(peer):
    peer(b"HTTP/1.1 200 OK\r\nX: " + b"a" * 70_000 + b"\r\n\r\n")

    with pytest.raises(FetchError, match=rf"^GET {URL_OF_PEER}/status: LineTooLong: "):
        fetch_json(f"{URL_OF_PEER}/status")


def test_fetch_json_with_the_service_unreachable_names_the_reason(monkeypatch):
    def refused(address: tuple, timeout: float) -> socket.socket:
        raise ConnectionRefusedError(111, "Connection refused")

    monkeypatch.setattr(wait.socket, "create_connection", refused)

    with pytest.raises(FetchError) as raised:
        fetch_json(f"{URL_OF_PEER}/status")

    assert str(raised.value) == (
        f"GET {URL_OF_PEER}/status: ConnectionRefusedError: [Errno 111] Connection refused"
    )


def test_fetch_json_with_a_peer_that_keeps_sending_stops_at_the_deadline(peer, monkeypatch):
    # Each read and write takes one second of the socket clock. The peer has far more of a
    # 10 MB body ready than the client reads by the deadline: data keeps coming, and the
    # request still ends at 4 s. Its end is shut: a client that does not stop gets an
    # incomplete body at once, never a wait.
    ticks = iter(range(1, 1000))
    monkeypatch.setattr(wait, "_socket_clock", lambda: float(next(ticks)))
    monkeypatch.setattr(wait, "MAX_BODY_BYTES", 10_000_000)
    peer(b"HTTP/1.1 200 OK\r\nContent-Length: 10000000\r\n\r\n" + b"x" * 90_000)

    with pytest.raises(FetchError, match=rf"^GET {URL_OF_PEER}/status: TimeoutError: timed out$"):
        fetch_json(f"{URL_OF_PEER}/status", timeout_s=4.0)

    assert next(ticks) <= 8


def test_deadline_socket_bounds_each_read_by_the_time_left_then_refuses(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(wait, "_socket_clock", lambda: now[0])
    ours, peer = socket.socketpair()
    with peer, deadline_socket(ours, deadline=103.0) as bounded:
        peer.sendall(b"ab")
        peer.shutdown(socket.SHUT_WR)  # then EOF: no read can wait, whatever a mutant does
        buffer = bytearray(1)

        assert bounded.recv_into(buffer, 1) == 1
        assert bounded.gettimeout() == 3.0
        now[0] = 102.5
        assert bounded.recv_into(buffer, 1) == 1
        assert bounded.gettimeout() == 0.5
        now[0] = 103.0
        with pytest.raises(TimeoutError):
            bounded.recv_into(buffer, 1)
        with pytest.raises(TimeoutError):
            bounded.sendall(b"x")


def test_deadline_socket_bounds_a_write_by_the_time_left(monkeypatch):
    monkeypatch.setattr(wait, "_socket_clock", lambda: 10.0)
    ours, peer = socket.socketpair()
    with peer, deadline_socket(ours, deadline=12.0) as bounded:
        bounded.sendall(b"GET")

        assert bounded.gettimeout() == 2.0
        peer.setblocking(False)  # nothing sent is a failure now, never a wait
        assert peer.recv(3) == b"GET"


def test_fetch_json_with_a_long_body_not_json_shows_its_first_200_bytes(peer):
    peer(http_answer("HTTP/1.1 200 OK", b"<html>" + b"x" * 400))

    with pytest.raises(FetchError) as raised:
        fetch_json(f"{URL_OF_PEER}/status")

    shown = b"<html>" + b"x" * 194
    assert str(raised.value) == f"GET {URL_OF_PEER}/status: expected a JSON object, got {shown!r}"


def test_fetch_json_reads_at_most_the_body_bound(peer, monkeypatch):
    monkeypatch.setattr(wait, "MAX_BODY_BYTES", 10)
    # Only the bound's bytes are read: the error shows those ten, not the 108 sent.
    peer(http_answer("HTTP/1.1 200 OK", b'{"a": 1}' + b"x" * 100))

    with pytest.raises(FetchError, match=r"""got b'\{"a": 1\}xx'$"""):
        fetch_json(f"{URL_OF_PEER}/status")


@pytest.mark.parametrize("body", [b"not json", b"[1, 2]", b'"ready"'])
def test_fetch_json_with_a_body_that_is_not_a_json_object_raises(peer, body):
    peer(http_answer("HTTP/1.1 200 OK", body))

    with pytest.raises(
        FetchError, match=rf"^GET {URL_OF_PEER}/status: expected a JSON object, got "
    ):
        fetch_json(f"{URL_OF_PEER}/status")


# Each URL is refused before any connection: an attempt fails the test at once, so a broken
# check reaches nothing, not even this machine.
@pytest.mark.parametrize(
    "url",
    [
        "https://127.0.0.1:29899/status",
        "ftp://127.0.0.1:29899/status",
        "file:///etc/passwd",
        "http://127.0.0.2:29899/status",
        "http://0.0.0.0:29899/status",
        "http://127.0.0.1:19999/status",
        "http://127.0.0.1/status",
        "http://127.0.0.1:port/status",
    ],
)
def test_fetch_json_to_anything_but_plain_http_on_a_shelkyr_loopback_port_is_refused(
    url, monkeypatch
):
    no_connection(monkeypatch)

    with pytest.raises(FetchError, match=r"refused, expected plain http:// to a loopback port"):
        fetch_json(url)


def test_fetch_json_with_another_scheme_to_a_good_address_names_only_the_scheme(monkeypatch):
    # The host and the port are Shelkyr's: the message has no address problem to show.
    no_connection(monkeypatch)

    with pytest.raises(FetchError) as raised:
        fetch_json("https://127.0.0.1:29899/status")

    assert str(raised.value) == (
        "GET https://127.0.0.1:29899/status: refused, expected plain http:// to a loopback "
        "port of Shelkyr's range"
    )


def test_deadline_socket_reads_what_the_buffer_holds_by_default(monkeypatch):
    # http.client calls recv_into(buffer) alone: a read must fill as much as is there.
    monkeypatch.setattr(wait, "_socket_clock", lambda: 0.0)
    ours, peer = socket.socketpair()
    with peer, deadline_socket(ours, deadline=5.0) as bounded:
        peer.sendall(b"abc")
        peer.shutdown(socket.SHUT_WR)
        buffer = bytearray(3)

        assert bounded.recv_into(buffer) == 3
        assert bytes(buffer) == b"abc"


def test_deadline_socket_passes_the_read_flags_on(monkeypatch):
    monkeypatch.setattr(wait, "_socket_clock", lambda: 0.0)
    ours, peer = socket.socketpair()
    with peer, deadline_socket(ours, deadline=0.5) as bounded:
        peer.sendall(b"a")
        peer.shutdown(socket.SHUT_WR)  # then EOF: a read past the byte returns at once
        buffer = bytearray(1)

        bounded.recv_into(buffer, 1, socket.MSG_PEEK)  # a peek leaves the byte to read again
        assert bounded.recv_into(buffer, 1) == 1
        assert bytes(buffer) == b"a"
        assert bounded.recv_into(buffer, 1) == 0


def test_connection_connects_within_the_time_left_on_a_deadline_socket(monkeypatch):
    monkeypatch.setattr(wait, "_socket_clock", lambda: 100.0)
    asked = []
    ours, peer = socket.socketpair()

    def create_connection(address: tuple, timeout: float) -> socket.socket:
        asked.append((address, timeout))
        return ours

    monkeypatch.setattr(wait.socket, "create_connection", create_connection)
    connection = wait._Connection("127.0.0.1", 29899, deadline=104.5)
    with peer:
        connection.connect()

        assert asked == [(("127.0.0.1", 29899), 4.5)]
        assert isinstance(connection.sock, wait._DeadlineSocket)
        assert connection.sock.deadline == 104.5
        connection.close()


def test_connection_past_its_deadline_connects_with_no_time_at_all(monkeypatch):
    # A timeout of 0 fails at once; a negative one is refused by the socket module.
    monkeypatch.setattr(wait, "_socket_clock", lambda: 100.0)
    asked = []
    ours, peer = socket.socketpair()
    monkeypatch.setattr(
        wait.socket, "create_connection", lambda address, timeout: asked.append(timeout) or ours
    )
    with peer:
        connection = wait._Connection("127.0.0.1", 29899, deadline=99.0)
        connection.connect()
        connection.close()

    assert asked == [0.0]


def test_fetch_json_with_a_port_that_is_not_a_number_shows_the_url_problem(monkeypatch):
    no_connection(monkeypatch)

    with pytest.raises(FetchError) as raised:
        fetch_json("http://127.0.0.1:port/status")

    assert str(raised.value) == (
        "GET http://127.0.0.1:port/status: refused, expected plain http:// to a loopback port "
        "of Shelkyr's range (127.0.0.1:None is not a loopback host with a port in 20000-29999)"
    )
