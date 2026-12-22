"""What a result adds for a model (`scoring.llm_result`): how its answers went, every exchange,
and the repeats scored apart, with their range and their agreement."""

import dataclasses
from collections.abc import Callable

import pytest
from fixed_llm import CUT, RIGHT, fixed_llm
from mlflow_fake import FakeMlflow
from replayer_bronze import at

from explainer.constant import ConstantExplainer
from explainer.llm import LlmExplainer
from explainer.llm_prompt import LLM_V1, LLM_V2, Prompt
from llm.client import ServerChangedError
from scoring import llm_result
from scoring.day_roles import TRAIN_DAYS
from scoring.llm_result import (
    AGREEMENT_ARTIFACT,
    EXCHANGES_ARTIFACT,
    INTERRUPTED_ARTIFACT,
    SUMMARY_ARTIFACT,
    Known,
    Pair,
    Repeat,
    llm_artifacts,
    llm_lines,
    llm_metrics,
    llm_tags,
    log_repeats,
    repeat_name,
    repeat_params,
    summary_metrics,
    summary_table,
)
from scoring.root_cause import TOP_K, Element, metric_name

T1, T2, T3 = at(4, 10), at(4, 11), at(4, 12)
KNOWN = Known(
    "explainer-result",
    "bank-v1",
    {"day_roles": "train", "eval_days_scored": "false"},
    {"wait_s": 300},
)
CONSTANT = ConstantExplainer("Tomcat01", "high CPU usage", TRAIN_DAYS, 1)


def asked(*unanswered, prompt: Prompt = LLM_V1) -> LlmExplainer:
    """An explainer asked at three times, without a usable answer at those of `unanswered`."""
    explainer = fixed_llm(
        lambda repeat, trigger: None if trigger in unanswered else RIGHT, prompt=prompt
    )
    for moment in (T2, T1, T3):  # the order their calls ended
        explainer.explain(moment, moment)
    return explainer


# One repeat.


def test_nothing_is_added_for_another_explainer():
    assert llm_tags(CONSTANT) == llm_metrics(CONSTANT) == llm_artifacts(CONSTANT) == {}
    assert repeat_params(CONSTANT) == {}
    assert (llm_lines(CONSTANT), repeat_name(CONSTANT)) == ([], "")
    assert not llm_result.is_repeat(CONSTANT)


@pytest.mark.parametrize(
    ("fields", "mode", "swapped"),
    [({}, "alone", "false"), ({"reviewer": True, "swap": True}, "reviewer", "true")],
)
def test_tags_say_the_mode_the_swap_and_the_days_the_prompt_is_chosen_on(fields, mode, swapped):
    assert llm_tags(fixed_llm(**fields)) == {
        "explainer_mode": mode,
        "components_swapped": swapped,
        "prompt_chosen_on": "train",
    }


def test_metrics_count_the_answers_the_faults_the_citations_and_the_cost_per_trigger():
    m = llm_metrics(asked(T2))

    assert (m["llm.triggers"], m["llm.valid_answers"], m["llm.unanswered"]) == (3, 2, 1)
    assert (m["llm.valid_at_first_try"], m["llm.invalid_answers"]) == (2, 2)
    assert (m["llm.invalid.off_schema"], m["llm.invalid.cut"]) == (2, 0)
    # Of the valid answers only: 3 cited each, 1 of no line, 2 candidates without their own.
    assert (m["llm.citations"], m["llm.citations_of_no_line"]) == (6, 2)
    assert m["llm.candidates_without_own_line"] == 4
    assert m["llm.alerts_doubted"] == 0
    # A trigger asked twice costs its two exchanges.
    assert (m["llm.prompt_tokens_median"], m["llm.prompt_tokens_max"]) == (9000, 18000)
    assert (m["llm.completion_tokens_median"], m["llm.completion_tokens_max"]) == (3200, 3200)
    assert (m["llm.latency_s_median"], m["llm.latency_s_max"]) == (2.0, 4.0)
    assert m["llm.latency_s_p90"] == pytest.approx(3.6)


def test_metrics_count_the_reasonings_cut_and_the_tokens_of_each_part():
    # The reasoning of a valid answer has 3,000 tokens here; that of each of two invalid, 500.
    explainer = asked(T1, T2, prompt=dataclasses.replace(LLM_V1, reasoning_cap=CUT))

    m = llm_metrics(explainer)

    assert (m["llm.reasonings_cut"], m["llm.reasonings"]) == (1, 5)
    assert (m["llm.reasoning_tokens_median"], m["llm.reasoning_tokens_max"]) == (1000, 3000)
    assert (m["llm.answer_tokens_median"], m["llm.answer_tokens_max"]) == (400, 400)
    assert llm_lines(explainer)[-1] == "reasonings cut at the cap of 3000 tokens: 1 of 5"
    assert llm_metrics(asked())["llm.reasonings_cut"] == 0  # under the 6,000 of llm-v1
    assert llm_lines(asked(prompt=LLM_V2))[-1].startswith("reasonings cut at the cap of 10000 ")


def test_metrics_count_the_alerts_the_model_doubts():
    explainer = asked()
    (first,) = explainer.calls[0]
    assert first.answer is not None
    doubt = dataclasses.replace(first.answer, doubt_alert=True)
    explainer.calls[0] = (dataclasses.replace(first, answer=doubt),)

    assert llm_metrics(explainer)["llm.alerts_doubted"] == 1


def test_metrics_of_a_model_never_asked_are_none():
    assert llm_metrics(fixed_llm()) == {}
    assert llm_lines(fixed_llm()) == []


def test_lines_say_an_unanswered_trigger_is_not_dismissed():
    text = "\n".join(llm_lines(asked(T2)))

    assert "answers: 2 valid over 3 trigger(s), 2 at the first try" in text
    assert "no candidate and not dismissed: 1; invalid answers: 2 (" in text
    assert "off_schema 2" in text
    assert "alerts doubted (not applied): 0" in text
    assert "seconds 2 median, 4 p90, 4 max" in text


def test_the_exchanges_are_kept_with_the_server_in_order_of_trigger_time():
    record = llm_artifacts(asked(T2))[EXCHANGES_ARTIFACT]

    assert record["server"]["model_root"].endswith("91bd022d5b49442a868bc35008f6c21e1860edfa")
    assert [(e["trigger_time"], e["attempt"]) for e in record["exchanges"]] == [
        (T1.isoformat(), 1),
        (T2.isoformat(), 1),
        (T2.isoformat(), 2),
        (T3.isoformat(), 1),
    ]


# The repeats.


def a_repeat(right: int, firsts: dict[str, Pair | None]) -> Repeat:
    metrics = {metric_name(e, k): float(right) for e in Element for k in TOP_K}
    return Repeat(
        "llm-v1 alone on train",
        {"stage": "invented"},
        {"wait_s": 300},
        {**metrics, "root_cause.incidents": 9.0},
        firsts,
        f"table of {right}",
    )


CPU, MEMORY = ("Tomcat01", "high CPU usage"), ("Tomcat01", "high memory usage")
OTHER = ("IG01", "high CPU usage")
DONE = [
    a_repeat(4, {"a": CPU, "b": CPU, "c": CPU, "d": None, "e": CPU}),
    a_repeat(6, {"a": CPU, "b": MEMORY, "c": OTHER, "d": None, "e": OTHER}),
    a_repeat(5, {"a": CPU, "b": CPU, "c": CPU, "d": None, "e": CPU}),
]


def test_summary_metrics_give_the_range_and_the_agreement_never_a_vote():
    m = summary_metrics(DONE)

    name = metric_name(Element.COMPONENT_REASON, 1)
    assert (m[f"range.{name}.min"], m[f"range.{name}.max"]) == (4, 6)
    assert name not in m  # no single number for the whole
    assert (m["repeats.count"], m["repeats.triggers"]) == (3, 5)
    # a agrees, b on the component only, c and e on the reason only; d has no candidate, which
    # is no agreement.
    assert m["repeats.same_first_component"] == 2
    assert m["repeats.same_first_component_reason"] == 1


def test_summary_metrics_leave_out_a_metric_a_repeat_does_not_have():
    undefined = dataclasses.replace(DONE[1], metrics={})

    assert not any(key.startswith("range.") for key in summary_metrics([DONE[0], undefined]))


def test_one_repeat_says_nothing_of_an_agreement():
    assert not any("same_first" in key for key in summary_metrics(DONE[:1]))
    assert "same first candidate" not in summary_table(DONE[:1])


def test_summary_table_gives_each_repeat_its_count_then_its_table():
    lines = summary_table(DONE).split("\n")

    assert lines[0] == "llm-v1 alone on train, 3 repeat(s): each repeat scored on its own, no vote"
    (row,) = [line for line in lines if line.startswith(Element.COMPONENT_REASON.value + " ")]
    assert "top-1: 4, 6, 5 of 9 (range 4 to 6)" in row
    assert (
        "same first candidate in every repeat: component on 2 of 5 trigger(s), component and "
        "reason on 1" in lines
    )
    assert lines[-5:] == ["=== Repeat 2 ===", "table of 6", "", "=== Repeat 3 ===", "table of 5"]


@pytest.fixture
def outer(monkeypatch) -> FakeMlflow:
    fake = FakeMlflow()
    monkeypatch.setattr(llm_result, "mlflow", fake)
    monkeypatch.setattr(llm_result, "log_run_provenance", fake.log_provenance)
    return fake


def scorer(seen: list[LlmExplainer]) -> Callable[[LlmExplainer], Repeat]:
    def score(one: LlmExplainer) -> Repeat:
        seen.append(one)
        one.explain(T1, T1)
        return DONE[one.repeat - 1]

    return score


def test_log_repeats_scores_each_repeat_with_its_own_seed_and_logs_the_whole(outer):
    seen: list[LlmExplainer] = []

    run_id, table = log_repeats(fixed_llm(), 3, scorer(seen), KNOWN)

    assert [one.repeat for one in seen] == [1, 2, 3]
    assert [len(one.calls) for one in seen] == [1, 1, 1]  # no repeat carries another's calls
    assert (run_id, table) == ("result-run", summary_table(DONE))
    assert (outer.experiment, outer.nested, outer.ended) == ("explainer-result", False, "FINISHED")
    assert outer.tags == {
        "day_roles": "train",
        "eval_days_scored": "false",
        "stage": "invented",
        "repeats": "3",
        "mlflow.runName": "llm-v1 alone on train, 3 repeat(s)",
    }
    assert outer.params == {
        "wait_s": 300,
        "explainer.llm.repeats": 3,
        "dataset_version": "bank-v1",
    }
    assert outer.metrics == summary_metrics(DONE)
    assert outer.artifacts == {
        SUMMARY_ARTIFACT: table,
        AGREEMENT_ARTIFACT: {
            "first_candidates": {
                "a": [CPU, CPU, CPU],
                "b": [CPU, MEMORY, CPU],
                "c": [CPU, OTHER, CPU],
                "d": [None, None, None],
                "e": [CPU, OTHER, CPU],
            }
        },
    }


def test_log_repeats_of_one_repeat_logs_its_range_and_its_table(outer):
    log_repeats(fixed_llm(), 1, scorer([]), KNOWN)

    assert outer.tags["repeats"] == "1"
    assert outer.metrics == summary_metrics(DONE[:1])
    assert outer.artifacts[SUMMARY_ARTIFACT] == summary_table(DONE[:1])


def test_log_repeats_checks_the_server_before_each_repeat(outer):
    model = fixed_llm()

    log_repeats(model, 3, scorer([]), KNOWN)

    assert type(model).checks == [1, 2, 3]  # type: ignore[attr-defined]


def test_log_repeats_of_a_server_that_changed_scores_no_further_repeat(outer, monkeypatch):
    model, seen = fixed_llm(), []

    def changed(one: LlmExplainer) -> None:
        if one.repeat == 2:
            raise ServerChangedError("invented")

    monkeypatch.setattr(type(model), "require_same_server", changed)

    with pytest.raises(ServerChangedError):
        log_repeats(model, 3, scorer(seen), KNOWN)

    assert [one.repeat for one in seen] == [1]
    assert (outer.ended, outer.metrics) == ("FAILED", {})


@pytest.mark.parametrize("error", [RuntimeError, OSError, KeyboardInterrupt])
def test_log_repeats_interrupted_keeps_the_exchanges_and_fails(outer, error):
    def score(one: LlmExplainer) -> Repeat:
        one.explain(T1, T1)
        if one.repeat == 2:
            raise error("invented: server lost")
        return DONE[0]

    with pytest.raises(error, match="server lost"):
        log_repeats(fixed_llm(), 3, score, KNOWN)

    assert outer.ended == "FAILED"
    assert list(outer.artifacts) == [INTERRUPTED_ARTIFACT]
    assert len(outer.artifacts[INTERRUPTED_ARTIFACT]["exchanges"]) == 1
    assert outer.metrics == {}  # no partial number of the whole
    # What it was on is there all the same.
    assert (outer.tags["day_roles"], outer.tags["eval_days_scored"]) == ("train", "false")
    assert outer.tags["repeats"] == "3"
    assert outer.params == {
        "wait_s": 300,
        "explainer.llm.repeats": 3,
        "dataset_version": "bank-v1",
    }


def test_log_repeats_refuses_no_repeat(outer):
    with pytest.raises(ValueError, match="0 repeat"):
        log_repeats(fixed_llm(), 0, scorer([]), KNOWN)
    assert outer.run_name is None
