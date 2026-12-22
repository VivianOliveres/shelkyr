"""The client of a vLLM server's OpenAI-compatible API: the check before a batch, the count of
a prompt's tokens, one chat completion (`llm-inference` rules 1 to 3).

Over the standard library: one JSON POST and three GETs do not need a new dependency, and the
project has no HTTP client of its own (`requests` and `aiohttp` are only there for MLflow and
s3fs). No proxy is used: the server is on this machine.

It is safe to share between threads: it keeps nothing. The caller bounds how many it runs.
A connection that fails, a timeout, a 429 and a 5xx are retried `ATTEMPTS` times with a doubling
pause; anything else, and the last failure, raises `LlmServerError`.
"""

import hashlib
import http.client
import json
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any

from utils.logging import get_logger

logger = get_logger(__name__)

ATTEMPTS = 3
CHECK_TIMEOUT_S = 10.0
ERROR_CHARS = 300
# Rendered by the server's chat template to fingerprint it: a changed template gives other tokens.
_PROBE = ({"role": "system", "content": "s"}, {"role": "user", "content": "u"})
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


# What the command of the compose service `llm` sets and no endpoint of the server states: declared
# here, and held equal to that command by a test. With the constraint of a schema off during the
# reasoning, the server's default, the model reasons in free text, then answers in the schema.
REASONING_PARSER = "qwen3"
CONSTRAINED_REASONING = False  # `enable_in_reasoning` of `--structured-outputs-config`


class LlmServerError(RuntimeError):
    """The model server is not ready, is not the one expected, or refused a request."""


class PromptTooLongError(LlmServerError):
    """The prompt and its answer do not fit in the model's context: refused, never cut."""


class ServerChangedError(LlmServerError):
    """What is served is not what was checked first: two annotators in one result."""


class _TransientError(Exception):
    """A failure worth another try."""


@dataclass(frozen=True)
class ServerIdentity:
    """What served a batch (rule 1), as the server states it, and the two settings it does not."""

    model: str  # the served name
    model_root: str  # the weights: for a Hugging Face snapshot, it ends with the revision
    context_tokens: int
    vllm_version: str
    chat_template_sha256: str  # of the tokens of a fixed conversation
    reasoning_parser: str = REASONING_PARSER
    constrained_reasoning: bool = CONSTRAINED_REASONING


@dataclass(frozen=True)
class ChatClient:
    base_url: str  # ends with /v1
    model: str
    timeout_s: float = 600.0  # a request waits for its turn behind the others
    pause_s: float = 1.0  # before the second attempt, then doubled

    def identity(self, template_kwargs: Mapping[str, Any]) -> ServerIdentity:
        """Check that the server answers and serves the model, before a batch (rule 2). Raises
        `LlmServerError`."""
        # In this order: a server that is loading answers none of the others.
        self._send("GET", f"{self._root}/health", None, CHECK_TIMEOUT_S)
        served = self._json("GET", f"{self.base_url}/models", None, CHECK_TIMEOUT_S)["data"]
        card = next((card for card in served if card["id"] == self.model), None)
        if card is None:
            raise LlmServerError(
                f"{self.base_url} serves {[card['id'] for card in served]}. Expected {self.model!r}"
            )
        version = self._json("GET", f"{self._root}/version", None, CHECK_TIMEOUT_S)["version"]
        tokens = self._tokenize(_PROBE, template_kwargs)["tokens"]
        return ServerIdentity(
            self.model,
            card["root"],
            card["max_model_len"],
            version,
            hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
        )

    def require_fits(
        self,
        messages: Sequence[Mapping[str, str]],
        template_kwargs: Mapping[str, Any],
        max_tokens: int,
    ) -> int:
        """The tokens of the prompt, counted by the server's tokenizer and template. Raises
        `PromptTooLongError` when they do not fit in the context with `max_tokens` more."""
        found = self._tokenize(messages, template_kwargs)
        count, context = found["count"], found["max_model_len"]
        if count + max_tokens > context:
            raise PromptTooLongError(
                f"A prompt of {count} tokens and an answer of up to {max_tokens}. Expected at most "
                f"{context} together, the context of {self.model}"
            )
        return count

    def require_same(self, known: ServerIdentity, template_kwargs: Mapping[str, Any]) -> None:
        """Check the server again: raises `ServerChangedError` when it is not `known`."""
        found = self.identity(template_kwargs)
        if found != known:
            changed = [
                f.name for f in fields(known) if getattr(found, f.name) != getattr(known, f.name)
            ]
            raise ServerChangedError(
                f"{self.base_url}: {', '.join(changed)} changed since the first check. Expected "
                f"the same server for a whole result: {known}, got {found}"
            )

    def count_tokens(self, text: str) -> int:
        """The tokens of `text` alone, no template around it."""
        body = {"model": self.model, "prompt": text, "add_special_tokens": False}
        return self._json("POST", f"{self._root}/tokenize", body, CHECK_TIMEOUT_S)["count"]

    def complete(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """The response to one chat completion of `body`, as the server gives it."""
        return self._json("POST", f"{self.base_url}/chat/completions", body, self.timeout_s)

    @property
    def _root(self) -> str:
        return self.base_url.removesuffix("/v1")

    def _tokenize(
        self, messages: Sequence[Mapping[str, str]], template_kwargs: Mapping[str, Any]
    ) -> dict[str, Any]:
        body = {
            "model": self.model,
            "messages": list(messages),
            "add_generation_prompt": True,
            "chat_template_kwargs": dict(template_kwargs),
        }
        return self._json("POST", f"{self._root}/tokenize", body, CHECK_TIMEOUT_S)

    def _json(
        self, method: str, url: str, body: Mapping[str, Any] | None, timeout_s: float
    ) -> dict[str, Any]:
        sent = self._send(method, url, body, timeout_s)
        try:
            return json.loads(sent)
        except ValueError as error:  # not JSON, or not text
            raise LlmServerError(
                f"{method} {url}: status 200 and a body that is not JSON, {sent[:ERROR_CHARS]!r}. "
                "Is it the model server that listens there?"
            ) from error

    def _send(
        self, method: str, url: str, body: Mapping[str, Any] | None, timeout_s: float
    ) -> bytes:
        pauses = [self.pause_s * 2**rank for rank in range(ATTEMPTS - 1)]
        for pause in pauses:
            try:
                return _exchange(method, url, body, timeout_s)
            except _TransientError as error:
                logger.warning("%s %s: %s. Trying again in %.0f s", method, url, error, pause)
                time.sleep(pause)
        try:
            return _exchange(method, url, body, timeout_s)
        except _TransientError as error:
            raise LlmServerError(
                f"{method} {url}: {error}, {ATTEMPTS} times. Is `just llm-up` done?"
            ) from error


def _exchange(method: str, url: str, body: Mapping[str, Any] | None, timeout_s: float) -> bytes:
    """One request. Raises `_TransientError` or `LlmServerError`."""
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data, {"Content-Type": "application/json"}, method=method)
    try:
        with _OPENER.open(request, timeout=timeout_s) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        with error:
            said = error.read().decode(errors="replace")[:ERROR_CHARS]
        if error.code == http.HTTPStatus.TOO_MANY_REQUESTS or error.code >= 500:
            raise _TransientError(f"status {error.code}") from error
        raise LlmServerError(f"{method} {url}: status {error.code}: {said}") from error
    except (OSError, http.client.HTTPException) as error:  # a URLError and a timeout are OSErrors
        raise _TransientError(f"{type(error).__name__}: {error}") from error
