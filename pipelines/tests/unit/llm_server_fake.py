"""A model server in process, shaped like vLLM 0.20.1: the endpoints the client reads, answers
given by the test, every request kept. Never the GPU."""

import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

MODEL = "qwen3.8-27b-int4"
ROOT = "/hub/models--RedHatAI--Qwen3.8-27B-INT4/snapshots/91bd022d5b49442a868bc35008f6c21e1860edfa"


def completion(content: str | None, finish_reason: str = "stop", tokens: int = 700) -> dict:
    """The response to a chat completion, the fields the project reads as vLLM gives them."""
    message = {"role": "assistant", "content": content, "reasoning": "invented reasoning"}
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "model": MODEL,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": 9000,
            "completion_tokens": tokens,
            "total_tokens": 9000 + tokens,
        },
    }


def an_answer(*pairs: tuple[str, str], start: int = 0, cited: tuple[str, ...] = ("E1",)) -> str:
    """The JSON answer naming `pairs`, by default three of Tomcat01."""
    pairs = pairs or (
        ("Tomcat01", "high CPU usage"),
        ("Tomcat01", "high JVM CPU load"),
        ("Mysql02", "network latency"),
    )
    candidates = [
        {
            "component": component,
            "reason": reason,
            "start_minute": start,
            "confidence": 50,
            "evidence": list(cited),
        }
        for component, reason in pairs
    ]
    return json.dumps(
        {"candidates": candidates, "doubt_alert": False, "doubt_reason": "It is clear."}
    )


class FakeServer:
    """`answer(request body)` gives the response to a chat completion; `failures` holds, per
    path, the statuses answered first (0: the connection is closed without a word)."""

    def __init__(self) -> None:
        self.answer: Callable[[dict], dict] = lambda body: completion(an_answer())
        self.failures: dict[str, list[int]] = {}
        self.models = [MODEL]
        self.prompt_tokens = 9000
        self.text_tokens = 450  # of a text alone, no conversation
        self.version = "0.20.1"
        self.not_json: set[str] = set()  # paths answered 200 with a page
        self.context = 32768
        self.requests: list[tuple[str, str, Any]] = []
        self.url = ""
        self._lock = threading.Lock()

    @property
    def completions(self) -> list[dict]:
        return [body for _, path, body in self.requests if path == "/v1/chat/completions"]

    def respond(self, method: str, path: str, body: Any) -> tuple[int, Any]:
        with self._lock:
            self.requests.append((method, path, body))
            failing = self.failures.get(path)
            status = failing.pop(0) if failing else 200
        if status != 200:
            return status, {"error": {"message": f"invented {status}"}}
        if path == "/v1/chat/completions":
            return 200, self.answer(body)
        cards = [{"id": m, "root": ROOT, "max_model_len": self.context} for m in self.models]
        return 200, {
            "/health": "",
            "/version": {"version": self.version},
            "/v1/models": {"object": "list", "data": cards},
            "/tokenize": {
                "count": self.text_tokens if "prompt" in (body or {}) else self.prompt_tokens,
                "max_model_len": self.context,
                "tokens": [1, 2, 3],
            },
        }[path]


@contextmanager
def fake_server() -> Iterator[FakeServer]:
    fake = FakeServer()

    class Handler(BaseHTTPRequestHandler):
        def _handle(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length)) if length else None
            if length and self.headers.get("Content-Type") != "application/json":
                self.send_error(415)
                return
            status, answer = fake.respond(self.command, self.path, body)
            if status == 0:
                self.close_connection = True
                return
            page = self.path in fake.not_json
            data = b"<html>" if page else json.dumps(answer).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = _handle

        def log_message(self, format: str, *args: Any) -> None:
            return

    class Server(ThreadingHTTPServer):
        def handle_error(self, request: Any, client_address: Any) -> None:
            """A client that stopped waiting is part of a test, not an error to print."""

    server = Server(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    fake.url = f"http://127.0.0.1:{server.server_port}/v1"
    try:
        yield fake
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
