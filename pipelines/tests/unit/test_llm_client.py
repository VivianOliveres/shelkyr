"""The client of the model server (`llm.client`), against a server in process: the check before a
batch, the length of a prompt, and which failures are tried again."""

import hashlib
import importlib.util
import json
import re
import sys
import threading

import pytest
from llm_server_fake import MODEL, ROOT, an_answer, completion, fake_server
from replayer_bronze import REPO

import llm.client
from llm.client import (
    ATTEMPTS,
    CONSTRAINED_REASONING,
    REASONING_PARSER,
    ChatClient,
    LlmServerError,
    PromptTooLongError,
    ServerChangedError,
    ServerIdentity,
)

KWARGS = {"enable_thinking": True}
MESSAGES = [{"role": "user", "content": "invented"}]


@pytest.fixture
def server():
    with fake_server() as fake:
        yield fake


def client(server, **fields) -> ChatClient:
    return ChatClient(server.url, MODEL, **{"timeout_s": 5.0, "pause_s": 0.0, **fields})


def test_identity_checks_the_health_first_and_states_what_is_served(server):
    found = client(server).identity(KWARGS)

    sha = hashlib.sha256(json.dumps([1, 2, 3]).encode()).hexdigest()
    assert found == ServerIdentity(MODEL, ROOT, 32768, "0.20.1", sha)
    assert [(method, path) for method, path, _ in server.requests] == [
        ("GET", "/health"),
        ("GET", "/v1/models"),
        ("GET", "/version"),
        ("POST", "/tokenize"),
    ]
    # The template is fingerprinted as the requests will use it.
    assert server.requests[-1][2]["chat_template_kwargs"] == KWARGS


def test_identity_of_a_server_of_another_model_refuses_naming_both(server):
    server.models = ["another-model"]

    with pytest.raises(LlmServerError, match=rf"serves \['another-model'\]. Expected '{MODEL}'"):
        client(server).identity(KWARGS)


def test_identity_without_a_server_refuses_after_every_attempt():
    with fake_server() as fake:
        gone = client(fake)

    with pytest.raises(LlmServerError, match=rf"/health: .*, {ATTEMPTS} times"):
        gone.identity(KWARGS)


def test_require_fits_counts_the_prompt_with_its_template_and_gives_the_count(server):
    assert client(server).require_fits(MESSAGES, KWARGS, 5000) == 9000

    _, path, body = server.requests[0]
    assert path == "/tokenize"
    assert body == {
        "model": MODEL,
        "messages": MESSAGES,
        "add_generation_prompt": True,
        "chat_template_kwargs": KWARGS,
    }


@pytest.mark.parametrize(("tokens", "fits"), [(27768, True), (27769, False)])
def test_require_fits_leaves_room_for_the_answer_to_the_token(server, tokens, fits):
    server.prompt_tokens = tokens

    if fits:
        assert client(server).require_fits(MESSAGES, KWARGS, 5000) == tokens
    else:
        with pytest.raises(PromptTooLongError, match="27769 tokens and an answer of up to 5000"):
            client(server).require_fits(MESSAGES, KWARGS, 5000)


def test_complete_sends_the_body_and_gives_the_response_as_it_is(server):
    body = {"model": MODEL, "messages": MESSAGES, "seed": 3}

    assert client(server).complete(body) == completion(an_answer())
    assert server.completions == [body]


@pytest.mark.parametrize("status", [429, 500, 503, 0])
def test_complete_tries_a_transient_failure_again(server, status):
    server.failures["/v1/chat/completions"] = [status] * (ATTEMPTS - 1)

    assert client(server).complete({"seed": 1}) == completion(an_answer())
    assert server.completions == [{"seed": 1}] * ATTEMPTS  # the whole request, each time


def test_complete_gives_up_after_the_last_attempt(server):
    server.failures["/v1/chat/completions"] = [503] * ATTEMPTS

    with pytest.raises(LlmServerError, match=f"status 503, {ATTEMPTS} times"):
        client(server).complete({"seed": 1})
    assert len(server.completions) == ATTEMPTS


def test_complete_does_not_try_a_refused_request_again_and_says_why(server):
    server.failures["/v1/chat/completions"] = [400]

    with pytest.raises(LlmServerError, match="status 400: .*invented 400"):
        client(server).complete({"seed": 1})
    assert len(server.completions) == 1


def test_complete_of_a_server_too_slow_is_a_transient_failure(server):
    release = threading.Event()

    def slow(body: dict) -> dict:
        release.wait(5)
        return completion(an_answer())

    server.answer = slow
    try:
        with pytest.raises(LlmServerError, match=f"TimeoutError: .*, {ATTEMPTS} times"):
            client(server, timeout_s=0.05).complete({"seed": 1})
    finally:
        release.set()
    assert len(server.completions) == ATTEMPTS


def test_the_pause_between_attempts_doubles(server, monkeypatch):
    pauses: list[float] = []
    monkeypatch.setattr("llm.client.time.sleep", pauses.append)
    server.failures["/v1/chat/completions"] = [500] * ATTEMPTS

    with pytest.raises(LlmServerError):
        client(server, pause_s=1.5).complete({"seed": 1})

    assert pauses == [1.5, 3.0]


def test_the_client_goes_through_no_proxy(server, monkeypatch):
    # The proxies of the environment are read when the module builds its opener.
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.setenv("no_proxy", "")
    assert llm.client.__file__ is not None
    spec = importlib.util.spec_from_file_location("fresh_client", llm.client.__file__)
    assert spec is not None and spec.loader is not None
    fresh = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "fresh_client", fresh)  # its dataclasses look it up
    spec.loader.exec_module(fresh)

    found = fresh.ChatClient(server.url, MODEL, pause_s=0.0).complete({"seed": 1})

    assert found == completion(an_answer())


def test_the_settings_no_endpoint_states_are_those_of_the_compose_command():
    compose = (REPO / "infra-local" / "docker-compose.yml").read_text(encoding="utf-8")

    assert re.findall(r"--reasoning-parser=(\S+)", compose) == [REASONING_PARSER]
    # Off is the server's default: the command would have to turn it on.
    assert ("enable_in_reasoning" in compose or "structured-outputs-config" in compose) is (
        CONSTRAINED_REASONING
    )


def test_require_same_takes_the_server_checked_first_and_refuses_another(server):
    asked = client(server)
    known = asked.identity(KWARGS)

    asked.require_same(known, KWARGS)
    server.version, server.context = "0.21.0", 16384

    with pytest.raises(ServerChangedError, match="context_tokens, vllm_version changed since"):
        asked.require_same(known, KWARGS)


def test_count_tokens_counts_a_text_alone(server):
    assert client(server).count_tokens("some reasoning") == 450
    assert server.requests[-1][2] == {
        "model": MODEL,
        "prompt": "some reasoning",
        "add_special_tokens": False,
    }


def test_an_answer_that_is_not_json_is_an_error_of_the_server(server):
    server.not_json.add("/v1/chat/completions")

    with pytest.raises(LlmServerError, match="status 200 and a body that is not JSON, b'<html>'"):
        client(server).complete({"seed": 1})
    assert len(server.completions) == 1
