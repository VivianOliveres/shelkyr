"""The wait step (the `replay` skill, step 5): the services under test, ready, then done.

Which services a replay waits for comes from its experiment: a `[detector]` section puts
`service-anomaly-detector` under test; an experiment without one waits for no service.

Before the reset, each service under test must answer `GET /ready` and report, in its
`GET /status`, the schema this replayer encodes with (`contract.schema_sha256`), or the
replay stops with nothing touched. After the close, its `/status` is polled until it
reports THIS replay run as done: right after a new replay starts, a service can still show
the previous run as done, so the run id is compared, never `done` alone. A run is accepted
only when the service also reports every count matched, no message undecodable or
ignored, the counts the replayer published, the start offset the reset returned (it read
the run from its first message) and the same schema. Every check is on exact JSON types: a
count is an integer, never `1.0` or `true`. The contract is the Rust source: `Status` in
`service-anomaly-detector/src/tracker.rs`, the routes in `src/api.rs`.

Two fields tell what a service wrote. `error` is null while the run is well, else a message
for a human (its configuration was refused, a write of its detections failed); a service
never reports a run in error done, so the wait fails at once, with that message, when this
run's status shows one, instead of waiting for the timeout. `detections` is the number of
`detection` rows the service committed for the run: an integer, returned with the run done
so that the score can check it read exactly those rows (`scoring.replay_run`).

The HTTP client speaks plain HTTP to a loopback port of Shelkyr's range and nothing else:
no proxy, no redirect followed, no other scheme, and the whole exchange of one request is
bounded in time, however slowly the peer answers. The fetch and the clock are arguments, so
the unit tests of the wait need neither network nor real time.
"""

import http.client
import json
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, TypeGuard, cast
from urllib.parse import urlsplit

from replayer.contract import schema_sha256
from replayer.experiment import Experiment
from replayer.isolation import host_port_problem
from utils.logging import get_logger

logger = get_logger(__name__)

DETECTOR = "service-anomaly-detector"
# The experiment section that puts the detector under test.
DETECTOR_SECTION = "detector"
# After the close, the service only has its lag to catch up: it consumes while the
# replayer publishes.
WAIT_TIMEOUT_S = 600.0
POLL_EVERY_S = 0.5
# The whole of one request, connection included: a peer cannot stretch it.
HTTP_TIMEOUT_S = 5.0
# A status body is a few hundred bytes; the bound keeps a wrong endpoint from filling memory.
MAX_BODY_BYTES = 65536
# The suffix and the marker of a build that no commit reproduces (`build.rs` of the crate).
_DIRTY_SUFFIX = ".dirty"
_NO_COMMIT = "unknown"
_REBUILD = "rebuild and restart the service (`just detector`)"
# The socket's own clock, never the wait's: the unit tests replace the wait's.
_socket_clock = time.monotonic


class FetchError(RuntimeError):
    """A service did not answer with a JSON object."""


class ServiceNotReadyError(RuntimeError):
    """A service under test does not answer `/ready`: the replay touches nothing."""


class ServiceWaitTimeout(RuntimeError):
    """A service did not report the run done in time: the run fails."""


class ServiceRunError(RuntimeError):
    """A service reported the run done, but not as the replayer published it, or reported it
    in error."""


class Clock(Protocol):
    """The `time` module, or a fake of its two functions."""

    def monotonic(self) -> float: ...

    def sleep(self, seconds: float) -> None: ...


class _DeadlineSocket(socket.socket):
    """A socket whose every read and write ends by one deadline: a peer that sends a byte
    now and then cannot hold a request past it, as a per-operation timeout would allow."""

    deadline: float = 0.0

    def _bound(self) -> None:
        remaining = self.deadline - _socket_clock()
        if remaining <= 0:
            raise TimeoutError("timed out")  # pragma: no mutate - error wording
        self.settimeout(remaining)

    def recv_into(self, buffer: Any, nbytes: int = 0, flags: int = 0) -> int:
        self._bound()
        return super().recv_into(buffer, nbytes, flags)

    def sendall(self, data: Any, flags: int = 0) -> None:
        self._bound()
        super().sendall(data, flags)  # pragma: no mutate - http.client passes no flags


def deadline_socket(plain: socket.socket, deadline: float) -> _DeadlineSocket:
    """`plain`, now bounded by `deadline` (a value of the socket clock); `plain` is consumed."""
    # From a descriptor, Python reads the family, the type and the protocol of the socket.
    bounded = _DeadlineSocket(fileno=plain.detach())
    bounded.deadline = deadline
    return bounded


class _Connection(http.client.HTTPConnection):
    """Plain HTTP over a deadline socket. http.client follows no redirect and reads no proxy
    variable; the subclass only replaces the socket."""

    def __init__(self, host: str, port: int, deadline: float) -> None:
        super().__init__(host, port)
        self._deadline = deadline

    def connect(self) -> None:
        remaining = max(self._deadline - _socket_clock(), 0.0)
        plain = socket.create_connection((self.host, self.port), timeout=remaining)
        self.sock = deadline_socket(plain, self._deadline)


def _target(url: str) -> tuple[str, int, str]:
    """Host, port and path of `url`, which must be plain HTTP to a loopback port of
    Shelkyr's range: the only place a service under test can be."""
    parts = urlsplit(url)
    try:
        port = parts.port
    except ValueError:
        port = None
    problem = host_port_problem(parts.hostname, port)
    if parts.scheme != "http" or problem:
        raise FetchError(
            f"GET {url}: refused, expected plain http:// to a loopback port of Shelkyr's range"
            + (f" ({problem})" if problem else "")
        )
    # Unreachable, a missing host or port is a `problem` above: this narrows the types.
    if parts.hostname is None or port is None:  # pragma: no mutate - unreachable
        raise FetchError(f"GET {url}: refused")  # pragma: no mutate - unreachable
    path = parts.path or "/"
    return parts.hostname, port, f"{path}?{parts.query}" if parts.query else path


def fetch_json(url: str, timeout_s: float = HTTP_TIMEOUT_S) -> dict[str, Any]:
    """GET `url` and return its JSON object, within `timeout_s` for the whole exchange; any
    other outcome raises FetchError. A redirect is refused, never followed."""
    host, port, path = _target(url)
    connection = _Connection(host, port, _socket_clock() + timeout_s)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        body = response.read(MAX_BODY_BYTES)
    except (OSError, http.client.HTTPException) as error:  # a timeout, a reset, a bad answer
        raise FetchError(f"GET {url}: {type(error).__name__}: {error}") from error
    finally:
        connection.close()
    if 300 <= response.status < 400:
        location = response.getheader("Location")  # pragma: no mutate - case-insensitive name
        raise FetchError(
            f"GET {url}: HTTP {response.status} redirect to {location!r} "
            "refused: a service under test answers itself"  # pragma: no mutate - error wording
        )
    if response.status != 200:
        detail = body.decode(errors="replace")
        raise FetchError(f"GET {url}: HTTP {response.status} {detail}")
    try:
        parsed = json.loads(body)
    except ValueError:
        parsed = None  # pragma: no mutate - any value but a dict is refused just below
    if not isinstance(parsed, dict):
        raise FetchError(f"GET {url}: expected a JSON object, got {body[:200]!r}")
    return parsed


@dataclass(frozen=True)
class Service:
    """A service's HTTP API as the wait step reaches it; `fetch(url, timeout_s)` is replaced
    in tests."""

    name: str
    url: str
    fetch: Callable[[str, float], dict[str, Any]] = fetch_json


@dataclass(frozen=True)
class Published:
    """What the replayer published for a run: what a service must report done."""

    replay_run_id: str
    counts: dict[str, int]
    # The offset of the run's start message: the one the reset returned.
    start_offset: int


@dataclass(frozen=True)
class ServiceDone:
    name: str
    build_version: str
    counts: dict[str, int]
    wait_seconds: float
    detections: int  # `detection` rows the service committed for the run

    @property
    def build_committed(self) -> bool:
        """Whether the build is a commit's: neither built with uncommitted changes nor
        without git. A development run is dirty by nature: it is recorded, not refused."""
        return not self.build_version.endswith(_DIRTY_SUFFIX) and (
            _NO_COMMIT not in self.build_version
        )


def sections_under_test(experiment: Experiment) -> list[str]:
    """The sections of `experiment` that put a service under test. The one place that decides
    whether a run is scored: a run with one waits for its service and is scored."""
    return [DETECTOR_SECTION] if DETECTOR_SECTION in experiment.config else []


def services_under_test(experiment: Experiment, detector: Service) -> list[Service]:
    return [detector] if DETECTOR_SECTION in sections_under_test(experiment) else []


def _is_count(value: object) -> TypeGuard[int]:
    """A JSON integer: `true` and `1.0` compare equal to 1 in Python, and are refused."""
    return type(value) is int


def _schema_problem(status: dict[str, Any]) -> str | None:
    found = status.get("schema_sha256")
    if found == schema_sha256():
        return None
    if found is None:
        return f"reports no schema_sha256: it predates the check, {_REBUILD}"
    return (
        f"decodes with schema {found!r}, the replayer encodes with {schema_sha256()!r}: " + _REBUILD
    )


def _answer(service: Service, route: str) -> dict[str, Any]:
    url = f"{service.url}/{route}"
    try:
        return service.fetch(url, HTTP_TIMEOUT_S)
    except FetchError as error:
        raise ServiceNotReadyError(
            f"{service.name} is under test but not ready at {url}: {error}. "
            "Start it first (the replay skill, step 5)"  # pragma: no mutate - error wording
        ) from error


def require_ready(service: Service) -> None:
    """`/ready` answers, and `/status` names the schema the replayer encodes with."""
    _answer(service, "ready")
    if problem := _schema_problem(_answer(service, "status")):
        raise ServiceNotReadyError(f"{service.name} is under test but {problem}")


def wait_until_done(
    service: Service,
    published: Published,
    timeout_s: float = WAIT_TIMEOUT_S,
    clock: Clock | None = None,
) -> ServiceDone:
    """Poll `/status` until it shows this run done, then check it. Polls at least once; a
    poll never outlasts the timeout by more than a poll period."""
    # Looked up at the call, not at the definition: a test can replace the module's clock.
    # pyrefly does not take a module for a protocol; `time` has both functions.
    ticks = clock or cast(Clock, time)  # pragma: no mutate - cast does nothing at run time
    started = ticks.monotonic()
    run = published.replay_run_id
    while True:
        remaining = timeout_s - (ticks.monotonic() - started)
        try:
            status = service.fetch(
                f"{service.url}/status", min(HTTP_TIMEOUT_S, max(remaining, POLL_EVERY_S))
            )
        except FetchError as error:  # a restart, a slow or malformed answer: the deadline decides
            last = f"no answer ({error})"
        else:
            if _shows_done(service, run, status):
                return _accepted(service, published, status, ticks.monotonic() - started)
            last = json.dumps(status)
        if ticks.monotonic() - started >= timeout_s:
            raise ServiceWaitTimeout(
                f"{service.name} did not report replay run {run} done within {timeout_s} s. "
                f"Its status last showed: {last}"
            )
        ticks.sleep(POLL_EVERY_S)


def _shows_done(service: Service, run: str, status: dict[str, Any]) -> bool:
    """Whether `status` shows run `run` done. Raises ServiceRunError when it shows that run in
    error, done or not: such a run is never done, so its message is the answer, not the
    timeout. Another run's status, in error or not, is waited past."""
    if status.get("replay_run_id") != run:
        return False
    if status.get("error") is not None:
        raise ServiceRunError(
            f"{service.name} reports replay run {run} in error: {status['error']}"
        )
    return status.get("done") is True


def _problems(published: Published, status: dict[str, Any]) -> list[str]:
    """What keeps a status showing the run done from being accepted, one line each."""
    problems = []
    if status.get("counts_match") is not True:
        problems.append(f"counts_match is {status.get('counts_match')!r}")
    for key in ("decode_errors", "ignored"):
        if not _is_count(status.get(key)) or status.get(key) != 0:
            problems.append(f"{key} is {status.get(key)!r}")
    counts = status.get("counts")
    exact = isinstance(counts, dict) and all(_is_count(count) for count in counts.values())
    if not exact or counts != published.counts:
        problems.append(f"counts {counts} differ from the {published.counts} published")
    offset = status.get("start_offset")
    if not _is_count(offset) or offset != published.start_offset:
        problems.append(
            f"start_offset is {offset!r}, the run's start message is at "
            f"{published.start_offset}: it did not read this run from its start"
        )
    if problem := _schema_problem(status):
        problems.append(problem)
    detections = status.get("detections")
    if not _is_count(detections) or detections < 0:
        problems.append(f"detections is {detections!r}, expected a count of rows")
    version = status.get("build_version")
    if not isinstance(version, str) or not version:
        problems.append(f"build_version is {version!r}")
    return problems


def _accepted(
    service: Service, published: Published, status: dict[str, Any], seconds: float
) -> ServiceDone:
    if problems := _problems(published, status):
        raise ServiceRunError(
            f"{service.name} finished replay run {published.replay_run_id} with: "
            + "; ".join(problems)
        )
    version = str(status["build_version"])
    logger.info(
        "%s %s reports replay run %s done after %.1f s of wait: %s",
        service.name,
        version,
        published.replay_run_id,
        seconds,
        status["counts"],
    )
    # The counts the service reported: checked equal to the published ones above.
    return ServiceDone(service.name, version, dict(published.counts), seconds, status["detections"])
