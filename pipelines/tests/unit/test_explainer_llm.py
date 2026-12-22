"""The LLM explainer (`explainer.llm`) on real Parquet under `tmp_path` and a model server in
process: what the model is sent, how its answer becomes candidates, what an invalid one gives,
and what it never reads."""

import dataclasses
import hashlib
import json
import re
import threading
import time
from datetime import timedelta

import numpy as np
import polars as pl
import pytest
from llm_server_fake import MODEL, FakeServer, an_answer, completion, fake_server
from onset_explainer import onset_explainer
from replayer_bronze import D04, REPO, at, container, log, write_bronze

from explainer import llm
from explainer.calibration import Calibration
from explainer.evidence import (
    CHANGED_BY,
    FIRST_MINUTE,
    MAX_LINES,
    MAX_SERIES,
    MAX_SERIES_PER_FAMILY,
    MAX_TEMPLATES,
    SLOWED_BY_MS,
    Section,
    require_no_date,
    swapped_components,
)
from explainer.families import COUNTERS_SCHEMA
from explainer.llm import (
    ANSWER_TOKENS,
    RETRY_SEED_STEP,
    SAMPLING,
    TEMPLATE_KWARGS,
    TRIES,
    WORKERS,
    LlmExplainer,
    Mode,
)
from explainer.llm_answer import ANSWER_SCHEMA
from explainer.llm_prompt import LLM_V1, LLM_V2, Prompt
from explainer.rules import LOOKBACK, RulesExplainer
from explainer.telemetry import read_telemetry
from llm.client import ChatClient, LlmServerError, PromptTooLongError, ServerChangedError
from scoring.root_cause import Candidate
from scoring.supplied_trigger import Trigger, explain_triggers
from storage.s3_client import S3Client

T = at(4, 12, 0, 20)
WAIT = timedelta(seconds=300)
FS = "OSLinux-OSLinux_FILESYSTEM_-tomcat_FSCapacity"


@pytest.fixture
def server():
    with fake_server() as fake:
        yield fake


@pytest.fixture
def s3(tmp_path) -> S3Client:
    """Tomcat03's disk steps from 40 to 60 % a minute after T, and to 99 % just after the read
    limit; two hours later, Mysql01's does. A log line with a date, an id and a component."""
    s3 = S3Client.for_directory(tmp_path / "lake")
    rows = []
    for component, moment in (("Tomcat03", T), ("Mysql01", T + timedelta(hours=2))):
        steps = [(-60 * m, 40.0) for m in range(60, 0, -1)]
        steps += [(60 * m, 60.0) for m in range(1, 5)]
        late = (WAIT.total_seconds() + 0.001, 99.0)
        rows += [
            {**container(moment + timedelta(seconds=s), FS), "cmdb_id": component, "value": v}
            for s, v in [*steps, late]
        ]
    line = "2021-03-04T12:00:21.000+0800 [Tomcat02] timestamp=1614830421 SEVERE down"
    logs = [
        {**log(T + timedelta(seconds=s), f"l{s}"), "log_name": "catalina", "value": line}
        for s in range(5)
    ]
    write_bronze(s3, "metric_container", D04, rows)
    write_bronze(s3, "trace_span", D04, [])
    write_bronze(s3, "log_service", D04, logs)
    return s3


def calibration() -> Calibration:
    controls = {(c, "disk_space", 300): np.zeros(99) for c in ("Tomcat03", "Mysql01")}
    return Calibration("cal-v1", (D04,), controls, pl.DataFrame(schema=COUNTERS_SCHEMA))


def explainer(server: FakeServer, s3: S3Client, prompt: Prompt = LLM_V1, **fields) -> LlmExplainer:
    client = ChatClient(server.url, MODEL, timeout_s=5.0, pause_s=0.0)
    return LlmExplainer(
        s3, calibration(), client, client.identity(TEMPLATE_KWARGS), prompt, **fields
    )


def reviewed(s3: S3Client) -> RulesExplainer:
    """`rules-v3` on the calibration of the test: a rise of the disk is one of its rules."""
    fields = {
        f.name: getattr(onset_explainer(), f.name) for f in dataclasses.fields(RulesExplainer)
    }
    return RulesExplainer(**{**fields, "s3": s3, "calibration": calibration()})


def prompt_of(body: dict) -> str:
    return "\n".join(message["content"] for message in body["messages"])


def test_explain_gives_the_answer_as_candidates_at_their_start_minute(server, s3):
    server.answer = lambda body: completion(
        an_answer(
            ("Tomcat03", "high disk space usage"),
            ("Tomcat03", "high disk I/O read usage"),
            ("IG01", "network latency"),
            start=-2,
        )
    )

    found = explainer(server, s3).explain(T, T + WAIT)

    start = T - timedelta(minutes=2)
    assert found == (
        Candidate("Tomcat03", "high disk space usage", start),
        Candidate("Tomcat03", "high disk I/O read usage", start),
        Candidate("IG01", "network latency", start),
    )


@pytest.mark.parametrize(
    ("prompt", "caps"),
    [(LLM_V1, (6000, 8000)), (LLM_V2, (10_000, 12_000))],
    ids=["llm-v1", "llm-v2"],
)
def test_a_version_sends_its_own_text_pack_and_cap(server, s3, prompt, caps):
    cap, most = caps
    asked = explainer(server, s3, prompt)
    # A calibration in which nothing is unusual: the versions write its families differently.
    ordinary = {key: np.full(99, 1e9) for key in asked.calibration.controls}
    asked = dataclasses.replace(
        asked, calibration=dataclasses.replace(asked.calibration, controls=ordinary)
    )

    asked.explain(T, T + WAIT)

    (body,) = server.completions
    system, user = body["messages"]
    assert system["content"] == prompt.system
    assert ("not unusual:" in user["content"]) is (prompt is LLM_V2)
    assert (body["thinking_token_budget"], body["max_tokens"]) == (cap, most)
    params = asked.params()
    assert (params["explainer.name"], asked.title) == (prompt.name, f"{prompt.name} alone")
    assert params["explainer.evidence.version"] == prompt.evidence.value
    assert params.get("explainer.evidence.ordinary_p") == (0.1 if prompt is LLM_V2 else None)
    assert params["explainer.llm.thinking_token_budget"] == cap
    assert params["explainer.llm.max_tokens"] == most


def test_explain_sends_the_sampling_the_seed_of_its_repeat_and_the_schema(server, s3):
    explainer(server, s3, repeat=2).explain(T, T + WAIT)

    (body,) = server.completions
    assert {key: body[key] for key in SAMPLING} == SAMPLING
    assert SAMPLING == {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
    assert (body["model"], body["seed"]) == (MODEL, 2)
    assert body["chat_template_kwargs"] == TEMPLATE_KWARGS
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "root_cause", "schema": ANSWER_SCHEMA, "strict": True},
    }
    counted = next(b for _, _, b in reversed(server.requests) if b and "add_generation_prompt" in b)
    assert counted["messages"] == body["messages"]  # what was counted is what is sent


def test_the_prompt_sent_holds_the_evidence_and_no_date_time_id_or_later_reading(server, s3):
    explainer(server, s3, rules=reviewed(s3)).explain(T, T + WAIT)

    text = prompt_of(server.completions[0])
    assert "E1 Tomcat03: disk_space p=0.010" in text
    assert "SEVERE down" in text
    require_no_date(text)
    assert not re.search(r"2021|\b0?3-0?4\b|12:0|1614|04:00|-day", text)
    assert "=99" not in text  # read 1 ms after the limit


def test_the_prompt_of_a_trigger_does_not_depend_on_an_earlier_one(server, s3):
    later = T + timedelta(hours=2)
    asked_twice, asked_once = explainer(server, s3), explainer(server, s3)

    asked_twice.explain(T, T + WAIT)
    asked_twice.explain(later, later + WAIT)
    asked_once.explain(later, later + WAIT)

    first, second, alone = server.completions
    assert second == alone
    assert first != second


def test_alone_no_rule_of_the_detector_is_computed(server, s3, monkeypatch):
    monkeypatch.setattr(llm, "detector_decisions", lambda *_: pytest.fail("a rule was computed"))
    alone = explainer(server, s3)

    alone.explain(T, T + WAIT)

    assert alone.mode is Mode.ALONE
    text = prompt_of(server.completions[0])
    assert "disk_space_rise" not in text and "proposal" not in text


def test_a_reviewer_reads_the_rules_that_decided_then_the_candidates_of_rules_v3(server, s3):
    rules = reviewed(s3)
    reviewer = explainer(server, s3, rules=rules)
    telemetry = read_telemetry(s3, T - LOOKBACK, T + WAIT)

    pack = reviewer.pack(telemetry, T)

    alone = explainer(server, s3).pack(telemetry, T)
    assert pack.lines[: len(alone.lines)] == alone.lines
    added = [(x.section, x.component, x.text) for x in pack.lines[len(alone.lines) :]]
    assert added[0] == (
        Section.RULES,
        "Tomcat03",
        "rule disk_space_rise decided 4 time(s), first at 1.00, last at 4.00",
    )
    expected = rules.explain_read(telemetry, T)
    assert added[1:] == [
        (Section.PROPOSALS, c.component, f"proposal {rank}: {c.reason}, started at {_minutes(c)}")
        for rank, c in enumerate(expected, start=1)
    ]
    assert expected[0].component == "Tomcat03"
    assert reviewer.mode is Mode.REVIEWER


def _minutes(candidate: Candidate) -> str:
    return f"{(candidate.time - T).total_seconds() / 60:.2f}"


@pytest.mark.parametrize("case", [(0, "0.00"), (20, "-0.33"), (80, "-1.33")])
def test_a_proposal_is_given_at_its_time_to_the_second(server, s3, monkeypatch, case):
    back, shown = case
    start = T - timedelta(seconds=back)
    rules = reviewed(s3)
    monkeypatch.setattr(
        RulesExplainer, "explain_read", lambda *_: (Candidate("IG01", "high CPU usage", start),)
    )
    telemetry = read_telemetry(s3, T - LOOKBACK, T + WAIT)

    last = explainer(server, s3, rules=rules).pack(telemetry, T).lines[-1]

    assert last.text == f"proposal 1: high CPU usage, started at {shown}"


def test_a_rule_already_deciding_before_the_minutes_shown_says_so(server, s3, monkeypatch):
    def decided(minutes: list[float]) -> pl.DataFrame:
        times = [T + timedelta(minutes=m) for m in minutes]
        frame = pl.DataFrame({"at": times}).with_columns(
            pl.col("at").dt.convert_time_zone("UTC").dt.cast_time_unit("ms"),
            rule=pl.lit("cpu_high"),
            component=pl.lit("IG01"),
        )
        return frame.select("rule", "component", "at")

    reviewer = explainer(server, s3, rules=reviewed(s3))
    telemetry = read_telemetry(s3, T - LOOKBACK, T + WAIT)
    texts = []
    # Before the minutes shown by a second; by the quiet period, 15 minutes; a second over it.
    for before in (-15 - 1 / 60, -30, -30 - 1 / 60):
        frame = decided([before, -15, 2.5])
        monkeypatch.setattr(llm, "detector_decisions", lambda *_, frame=frame: frame)
        lines = reviewer.pack(telemetry, T).lines
        texts.append(next(x.text for x in lines if x.section is Section.RULES))

    plain = "rule cpu_high decided 2 time(s), first at -15.00, last at 2.50"
    assert texts == [f"{plain}, and before minute -15"] * 2 + [plain]


def test_the_rules_that_decided_are_in_the_order_of_their_first_minute_then_their_names(
    server, s3, monkeypatch
):
    def decision(component: str, rule: str, minute: int) -> dict:
        return {"rule": rule, "component": component, "at": T + timedelta(minutes=minute)}

    rows = [
        decision("IG02", "b_rule", 1),
        decision("IG02", "a_rule", 1),
        decision("IG01", "b_rule", 1),
        decision("Tomcat01", "z_rule", 0),
    ]
    frame = pl.DataFrame(rows).with_columns(
        pl.col("at").dt.convert_time_zone("UTC").dt.cast_time_unit("ms")
    )
    monkeypatch.setattr(llm, "detector_decisions", lambda *_: frame)
    telemetry = read_telemetry(s3, T - LOOKBACK, T + WAIT)

    lines = explainer(server, s3, rules=reviewed(s3)).pack(telemetry, T).lines

    shown = [(x.component, x.text.split()[1]) for x in lines if x.section is Section.RULES]
    assert shown == [
        ("Tomcat01", "z_rule"),
        ("IG01", "b_rule"),
        ("IG02", "a_rule"),
        ("IG02", "b_rule"),
    ]


# An answer that is not usable.


def test_an_invalid_answer_is_asked_again_once_with_another_seed(server, s3):
    answers = iter([completion("cut", "length", 5000), completion(an_answer())])
    server.answer = lambda body: next(answers)
    asked = explainer(server, s3, repeat=3)

    assert asked.explain(T, T + WAIT) is not None

    assert [body["seed"] for body in server.completions] == [3, 3 + RETRY_SEED_STEP]
    first, second = server.completions
    assert {**first, "seed": 0} == {**second, "seed": 0}
    ((cut, valid),) = asked.calls
    assert (cut.attempt, cut.fault, cut.answer, cut.citations) == (1, "cut", None, None)
    assert (valid.attempt, valid.fault, valid.completion_tokens) == (2, None, 700)


def test_a_second_invalid_answer_gives_no_answer_and_not_an_empty_one(server, s3):
    server.answer = lambda body: completion("{}")
    asked = explainer(server, s3)

    assert asked.explain(T, T + WAIT) is None

    assert len(server.completions) == TRIES == 2
    assert [exchange.fault for exchange in asked.calls[0]] == ["off_schema"] * 2


def test_a_doubted_alert_keeps_its_candidates(server, s3):
    doubted = an_answer().replace('"doubt_alert": false', '"doubt_alert": true')
    server.answer = lambda body: completion(doubted)
    asked = explainer(server, s3)

    found = asked.explain(T, T + WAIT)

    assert found is not None and len(found) == 3
    answer = asked.calls[0][0].answer
    assert answer is not None and answer.doubt_alert


def test_a_prompt_too_long_is_refused_before_it_is_sent(server, s3):
    asked = explainer(server, s3)
    server.prompt_tokens = server.context - (LLM_V1.reasoning_cap + ANSWER_TOKENS) + 1

    with pytest.raises(PromptTooLongError):
        asked.explain(T, T + WAIT)

    assert server.completions == []


def test_a_server_lost_at_the_second_try_leaves_the_first_exchange(server, s3):
    asked = explainer(server, s3)

    def lose(body: dict) -> dict:
        server.failures["/v1/chat/completions"] = [500] * 3
        return completion("not json")

    server.answer = lose
    with pytest.raises(LlmServerError):
        asked.explain(T, T + WAIT)

    assert [exchange.fault for exchange in asked.calls[0]] == ["unparsable"]


def test_the_exchange_keeps_the_request_the_response_and_the_failed_citations(server, s3):
    server.answer = lambda body: completion(an_answer(cited=("E1", "E99")))
    asked = explainer(server, s3)

    asked.explain(T, T + WAIT)

    record = asked.calls[0][0].record()
    assert record["request"] == server.completions[0]
    assert record["response"] == completion(an_answer(cited=("E1", "E99")))
    # E1 is a line of Tomcat03: none of the three candidates cites one of its own.
    assert record["citations"] == {"cited": 6, "unknown": 3, "unsupported": 3}
    assert record["trigger_time"] == T.isoformat()
    assert record["read_until"] == (T + WAIT).isoformat()
    assert record["prompt_tokens"] == 9000
    assert 0 < record["latency_s"] < 60
    assert (record["reasoning_tokens"], record["reasoning_cut"]) == (450, False)
    assert asked.calls[0][0].answer_tokens == 700 - 450


# The names exchanged.


def test_swapped_the_model_reads_other_names_and_its_answer_is_mapped_back(server, s3):
    shown = swapped_components()
    server.answer = lambda body: completion(
        an_answer(
            (shown["Tomcat03"], "high disk space usage"),
            (shown["apache01"], "high CPU usage"),
            (shown["Mysql02"], "network latency"),
        )
    )

    found = explainer(server, s3, swap=True, rules=reviewed(s3)).explain(T, T + WAIT)

    evidence = server.completions[0]["messages"][1]["content"]
    assert f" {shown['Tomcat03']}: " in evidence and " Tomcat03: " not in evidence
    assert found is not None
    assert [candidate.component for candidate in found] == ["Tomcat03", "apache01", "Mysql02"]


# Overlapping calls.


def test_calls_overlap_and_the_answers_keep_the_order_of_the_triggers(server, s3):
    asked = explainer(server, s3)
    later = T + timedelta(hours=2)
    # Broken unless two requests are open at once; before the client gives up and asks again.
    both = threading.Barrier(2, timeout=4)

    def answer(body: dict) -> dict:
        both.wait()
        component = "Mysql01" if "E1 Mysql01" in prompt_of(body) else "Tomcat03"
        return completion(
            an_answer(
                *[
                    (component, r)
                    for r in ("high CPU usage", "network latency", "high memory usage")
                ]
            )
        )

    server.answer = answer
    triggers = [Trigger("s/2", later), Trigger("s/1", T)]

    explained = explain_triggers(asked, triggers, WAIT, workers=2)

    assert [trigger.trigger_id for trigger, _ in explained] == ["s/1", "s/2"]
    assert [candidates[0].component for _, candidates in explained if candidates] == [
        "Tomcat03",
        "Mysql01",
    ]


def test_the_reads_of_the_telemetry_never_overlap(server, s3, monkeypatch):
    read, inside, most, lock = llm.read_telemetry, 0, 0, threading.Lock()

    def counted(*args):
        nonlocal inside, most
        with lock:
            inside += 1
            most = max(most, inside)
        time.sleep(0.02)  # long enough for another read to start, were it not held
        found = read(*args)
        with lock:
            inside -= 1
        return found

    monkeypatch.setattr(llm, "read_telemetry", counted)
    triggers = [Trigger(f"s/{n}", T + timedelta(minutes=n)) for n in range(4)]

    explain_triggers(explainer(server, s3), triggers, WAIT, workers=4)

    assert most == 1


@pytest.mark.parametrize("prompt", [LLM_V1, LLM_V2], ids=["llm-v1", "llm-v2"])
@pytest.mark.parametrize("case", [(0, True), (1, True), (50, False)])
def test_a_reasoning_is_cut_when_it_reaches_the_cap_of_its_version(server, s3, prompt, case):
    below, cut = case
    # The text of a reasoning the server closed was seen to count one token under the cap.
    server.text_tokens = prompt.reasoning_cap - below
    asked = explainer(server, s3, prompt)

    asked.explain(T, T + WAIT)

    assert asked.calls[0][0].reasoning_cut is cut


def test_the_tokens_counted_are_those_of_the_reasoning_and_none_without_one(server, s3):
    asked = explainer(server, s3)
    asked.explain(T, T + WAIT)
    assert server.requests[-1][1:] == (
        "/tokenize",
        {"model": MODEL, "prompt": "invented reasoning", "add_special_tokens": False},
    )

    silent = completion(an_answer())
    del silent["choices"][0]["message"]["reasoning"]
    server.answer = lambda _: silent
    asked.explain(T, T + WAIT)

    assert [call[0].reasoning_tokens for call in asked.calls] == [450, 0]
    assert server.requests[-1][1] == "/v1/chat/completions"


def test_an_explainer_refuses_a_server_that_changed_since_it_was_made(server, s3):
    asked = explainer(server, s3)
    asked.require_same_server()

    server.version = "0.21.0"

    with pytest.raises(ServerChangedError, match="vllm_version changed"):
        asked.require_same_server()


# What it says of itself.


def test_the_model_and_the_workers_are_those_of_the_compose_file():
    compose = (REPO / "infra-local" / "docker-compose.yml").read_text(encoding="utf-8")

    assert re.findall(r"--served-model-name=(\S+)", compose) == [llm.MODEL]
    assert re.findall(r"--max-num-seqs=(\d+)", compose) == [str(WORKERS)]


def test_params_name_the_prompt_the_mode_the_server_and_every_setting(server, s3):
    alone = explainer(server, s3)
    reviewer = explainer(server, s3, rules=reviewed(s3), swap=True)

    params = alone.params()
    assert (params["explainer.name"], params["explainer.mode"]) == ("llm-v1", "alone")
    assert params["explainer.components_swapped"] is False
    assert params["explainer.calibration_version"] == "cal-v1"
    assert params["explainer.fitted_on_days"] == "2021-03-04"
    assert params["explainer.lookback_s"] == 7200
    assert params["explainer.calibration_days"] == "2021-03-04"
    assert params["explainer.reads_telemetry"] is True
    evidence = {k.split(".")[-1]: v for k, v in params.items() if ".evidence." in k}
    assert evidence == {
        "version": "evidence-v1",
        "first_minute": FIRST_MINUTE,
        "max_lines": MAX_LINES,
        "max_series": MAX_SERIES,
        "max_series_per_family": MAX_SERIES_PER_FAMILY,
        "max_templates": MAX_TEMPLATES,
        "slowed_by_ms": SLOWED_BY_MS,
        "changed_by": CHANGED_BY,
    }
    assert (params["explainer.llm.tries"], params["explainer.llm.workers"]) == (2, 8)
    assert params["explainer.llm.model"] == MODEL
    assert params["explainer.llm.model_root"].endswith("91bd022d5b49442a868bc35008f6c21e1860edfa")
    assert params["explainer.llm.vllm_version"] == "0.20.1"
    assert params["explainer.llm.thinking_token_budget"] == LLM_V1.reasoning_cap
    assert params["explainer.llm.reasoning_effort"] == TEMPLATE_KWARGS["reasoning_effort"]
    assert params["explainer.llm.reasoning_parser"] == "qwen3"
    assert params["explainer.llm.constrained_reasoning"] is False
    assert params["explainer.prompt.system_sha256"] == LLM_V1.hashes["system"]
    assert params["explainer.prompt.reviewer_sha256"] == LLM_V1.hashes["reviewer"]
    assert params["explainer.answer_schema_sha256"] == (
        hashlib.sha256(json.dumps(ANSWER_SCHEMA).encode()).hexdigest()
    )
    assert not any(key.startswith("reviewed.") for key in params)
    assert not any(key.endswith("repeat") for key in params)  # the same for every repeat
    assert reviewer.params()["explainer.mode"] == "reviewer"
    assert reviewer.params()["reviewed.name"] == "rules-v3"
    assert reviewer.params()["explainer.components_swapped"] is True


def test_its_title_and_description_name_the_mode_what_it_reviews_and_the_swap(server, s3):
    alone = explainer(server, s3)
    reviewer = explainer(server, s3, rules=reviewed(s3), swap=True)

    assert (alone.title, reviewer.title) == ("llm-v1 alone", "llm-v1 reviewer components swapped")
    assert alone.describe().startswith("Explainer llm-v1, mode alone: one call per trigger to ")
    assert "reads the telemetry from 120 min before the trigger" in alone.describe()
    assert reviewer.describe().startswith(
        "Explainer llm-v1, mode reviewer, reviewing rules-v3 rules D1, component numbers exchanged"
    )


def test_a_repeat_starts_with_no_call_of_the_one_it_is_made_from(server, s3):
    first = explainer(server, s3)
    first.explain(T, T + WAIT)

    second = dataclasses.replace(first, repeat=2)

    assert (len(first.calls), second.calls, second.repeat) == (1, [], 2)
