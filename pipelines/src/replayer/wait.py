"""The wait step (the `replay` skill, step 5): the services under test, ready, then done.

Which services a replay waits for comes from its experiment: a `[detector]` section puts
`service-anomaly-detector` under test; an experiment without one waits for no service.

Before the reset, each service under test must answer `GET /ready`, or the replay stops
with nothing touched. After the close, its `GET /status` is polled until it reports THIS
replay run as done: right after a new replay starts, a service can still show the previous
run as done, so the run id is compared, never `done` alone. A run is accepted only when the
service also reports every count matched, no message undecodable or ignored, and the counts
the replayer published. The contract is the Rust source: `Status` in
`service-anomaly-detector/src/tracker.rs`, the routes in `src/api.rs`.

The HTTP client and the clock are arguments, so the unit tests need neither network nor
real time. The service binds loopback only and its URL is checked to be Shelkyr's own
(`isolation`); the client ignores the proxy variables, which `isolation` refuses anyway.
"""

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, cast
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, build_opener

from replayer.experiment import Experiment
from utils.logging import get_logger

logger = get_logger(__name__)

DETECTOR = "service-anomaly-detector"
# The experiment section that puts the detector under test.
DETECTOR_SECTION = "detector"
# After the close, the service only has its lag to catch up: it consumes while the
# replayer publishes.
WAIT_TIMEOUT_S = 600.0
POLL_EVERY_S = 0.5
HTTP_TIMEOUT_S = 5.0
# A status body is a few hundred bytes; the bound keeps a wrong endpoint from filling memory.
MAX_BODY_BYTES = 65536


class FetchError(RuntimeError):
    """A service did not answer with a JSON object."""


class ServiceNotReadyError(RuntimeError):
    """A service under test does not answer `/ready`: the replay touches nothing."""


class ServiceWaitTimeout(RuntimeError):
    """A service did not report the run done in time: the run fails."""


class ServiceRunError(RuntimeError):
    """A service reported the run done, but not as the replayer published it."""


class Clock(Protocol):
    """The `time` module, or a fake of its two functions."""

    def monotonic(self) -> float: ...

    def sleep(self, seconds: float) -> None: ...


def fetch_json(url: str) -> dict[str, Any]:
    """GET `url` and return its JSON object; any other outcome raises FetchError."""
    # No proxy whatever the environment: the service is on loopback.
    opener = build_opener(ProxyHandler({}))
    try:
        with opener.open(url, timeout=HTTP_TIMEOUT_S) as response:
            body = response.read(MAX_BODY_BYTES)
    except HTTPError as error:
        detail = error.read(MAX_BODY_BYTES).decode(errors="replace")
        raise FetchError(f"GET {url}: HTTP {error.code} {detail}") from error
    except URLError as error:
        raise FetchError(f"GET {url}: {error.reason}") from error
    except OSError as error:  # a timeout on the read, a reset connection
        raise FetchError(f"GET {url}: {error}") from error
    try:
        parsed = json.loads(body)
    except ValueError:
        parsed = None  # pragma: no mutate - any value but a dict is refused just below
    if not isinstance(parsed, dict):
        raise FetchError(f"GET {url}: expected a JSON object, got {body[:200]!r}")
    return parsed


@dataclass(frozen=True)
class Service:
    """A service's HTTP API as the wait step reaches it; `fetch` is replaced in tests."""

    name: str
    url: str
    fetch: Callable[[str], dict[str, Any]] = fetch_json


@dataclass(frozen=True)
class Published:
    """What the replayer published for a run: what a service must report done."""

    replay_run_id: str
    counts: dict[str, int]


@dataclass(frozen=True)
class ServiceDone:
    name: str
    build_version: str
    counts: dict[str, int]
    wait_seconds: float


def services_under_test(experiment: Experiment, detector: Service) -> list[Service]:
    return [detector] if DETECTOR_SECTION in experiment.config else []


def require_ready(service: Service) -> None:
    url = f"{service.url}/ready"
    try:
        service.fetch(url)
    except FetchError as error:
        raise ServiceNotReadyError(
            f"{service.name} is under test but not ready at {url}: {error}. "
            "Start it first (the replay skill, step 5)"  # pragma: no mutate - error wording
        ) from error


def wait_until_done(
    service: Service,
    published: Published,
    timeout_s: float = WAIT_TIMEOUT_S,
    clock: Clock | None = None,
) -> ServiceDone:
    """Poll `/status` until it shows this run done, then check it. Polls at least once."""
    # Looked up at the call, not at the definition: a test can replace the module's clock.
    # pyrefly does not take a module for a protocol; `time` has both functions.
    ticks = clock or cast(Clock, time)  # pragma: no mutate - cast does nothing at run time
    started = ticks.monotonic()
    run = published.replay_run_id
    while True:
        try:
            status = service.fetch(f"{service.url}/status")
        except FetchError as error:  # a restart, a slow answer: the deadline decides
            last = f"no answer ({error})"
        else:
            if status.get("replay_run_id") == run and status.get("done") is True:
                return _accepted(service, published, status, ticks.monotonic() - started)
            last = json.dumps(status)
        if ticks.monotonic() - started >= timeout_s:
            raise ServiceWaitTimeout(
                f"{service.name} did not report replay run {run} done within {timeout_s} s. "
                f"Its status last showed: {last}"
            )
        ticks.sleep(POLL_EVERY_S)


def _accepted(
    service: Service, published: Published, status: dict[str, Any], seconds: float
) -> ServiceDone:
    counts = status.get("counts")
    version = status.get("build_version")
    problems = [
        f"{key} is {status.get(key)!r}"
        for key, accepted in (("counts_match", True), ("decode_errors", 0), ("ignored", 0))
        if status.get(key) != accepted
    ]
    if counts != published.counts:
        problems.append(f"counts {counts} differ from the {published.counts} published")
    if not isinstance(version, str) or not version:
        problems.append(f"build_version is {version!r}")
    if problems:
        raise ServiceRunError(
            f"{service.name} finished replay run {published.replay_run_id} with: "
            + "; ".join(problems)
        )
    logger.info(
        "%s %s reports replay run %s done after %.1f s of wait: %s",  # pragma: no mutate - wording
        service.name,
        version,
        published.replay_run_id,
        seconds,
        counts,
    )
    # The counts the service reported: checked equal to the published ones above.
    return ServiceDone(service.name, str(version), dict(published.counts), seconds)
