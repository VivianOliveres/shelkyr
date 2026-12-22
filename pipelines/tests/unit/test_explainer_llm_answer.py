"""The answer of the LLM explainer (`explainer.llm_answer`): what makes it invalid, never
repaired, and the check of what it cites."""

import json

import pytest
from llm_server_fake import an_answer

from explainer.evidence import FIRST_MINUTE, Pack, Section
from explainer.llm_answer import (
    ANSWER_SCHEMA,
    MAX_CITED,
    MAX_REASON_CHARS,
    Answer,
    Citations,
    Fault,
    InvalidAnswerError,
    RankedCause,
    check_citations,
    parse_answer,
)
from scoring.root_cause import CANDIDATES, COMPONENTS, REASONS


def fault_of(content: str | None, finish_reason: str | None = "stop") -> Fault:
    with pytest.raises(InvalidAnswerError) as invalid:
        parse_answer(content, finish_reason)
    return invalid.value.fault


def changed(**fields) -> str:
    """The valid answer with `fields` of its second candidate changed, None: left out."""
    data = json.loads(an_answer())
    cause = {**data["candidates"][1], **fields}
    data["candidates"][1] = {key: value for key, value in cause.items() if value is not None}
    return json.dumps(data)


def test_parse_answer_keeps_the_order_and_every_field():
    content = an_answer(
        ("Redis02", "high memory usage"),
        ("Redis02", "high CPU usage"),
        ("IG01", "network latency"),
        start=-3,
        cited=("E4", "E12"),
    )

    found = parse_answer(content, "stop")

    assert found.causes[0] == RankedCause("Redis02", "high memory usage", -3, 50, ("E4", "E12"))
    assert [cause.component for cause in found.causes] == ["Redis02", "Redis02", "IG01"]
    assert (found.doubt_alert, found.doubt_reason) == (False, "It is clear.")


@pytest.mark.parametrize("finish_reason", ["length", None])
def test_an_answer_that_is_cut_is_invalid_even_when_it_parses(finish_reason):
    assert fault_of(an_answer(), finish_reason) is Fault.CUT


@pytest.mark.parametrize("content", [None, "", an_answer()[:-3], "The cause is Tomcat01."])
def test_an_answer_that_is_not_json_is_invalid(content):
    assert fault_of(content) is Fault.UNPARSABLE


@pytest.mark.parametrize(
    "content",
    [
        "[]",
        json.dumps({**json.loads(an_answer()), "more": 1}),
        json.dumps({**json.loads(an_answer()), "doubt_alert": "no"}),
        json.dumps({**json.loads(an_answer()), "doubt_reason": "x" * (MAX_REASON_CHARS + 1)}),
        json.dumps({**json.loads(an_answer()), "candidates": []}),
        an_answer(*[("IG01", reason) for reason in REASONS[: CANDIDATES + 1]]),
        changed(component="Tomcat05"),
        changed(component="tomcat01"),  # never mapped to the nearest value
        changed(reason="high cpu usage"),
        changed(start_minute=1),
        changed(start_minute=FIRST_MINUTE - 1),
        changed(start_minute=-1.5),
        changed(confidence=101),
        changed(confidence=True),
        changed(evidence=[]),
        changed(evidence=["E1"] * (MAX_CITED + 1)),
        changed(evidence=[1]),
        changed(confidence=None),
    ],
)
def test_an_answer_off_the_schema_is_invalid(content):
    assert fault_of(content) is Fault.OFF_SCHEMA


def test_the_bounds_of_the_schema_are_valid():
    for fields in (
        {"start_minute": FIRST_MINUTE, "confidence": 0},
        {"start_minute": 0, "confidence": 100},
        {"evidence": ["E1"] * MAX_CITED},
    ):
        assert len(parse_answer(changed(**fields), "stop").causes) == CANDIDATES


def test_a_pair_given_twice_is_invalid_and_the_same_component_twice_is_not():
    twice = [("IG01", REASONS[0]), ("IG02", REASONS[0]), ("IG01", REASONS[0])]

    assert fault_of(an_answer(*twice)) is Fault.REPEATED_PAIR
    assert parse_answer(an_answer(*twice[:2], ("IG01", REASONS[1])), "stop")


def test_the_schema_holds_the_closed_lists_and_the_count_of_candidates():
    candidates = ANSWER_SCHEMA["properties"]["candidates"]
    of = candidates["items"]["properties"]

    assert (candidates["minItems"], candidates["maxItems"]) == (CANDIDATES, CANDIDATES)
    assert of["component"]["enum"] == list(COMPONENTS)
    assert of["reason"]["enum"] == list(REASONS)
    assert (of["start_minute"]["minimum"], of["start_minute"]["maximum"]) == (-15, 0)
    for part, keys in (
        (ANSWER_SCHEMA, ["candidates", "doubt_alert", "doubt_reason"]),
        (candidates["items"], ["component", "reason", "start_minute", "confidence", "evidence"]),
    ):
        assert (part["type"], part["additionalProperties"]) == ("object", False)
        assert part["required"] == list(part["properties"]) == keys


PACK = Pack((), 5).with_lines(
    [
        (Section.FAMILIES, "Tomcat01", "a"),
        (Section.SERIES, "IG01", "b"),
        (Section.PROPOSALS, "Tomcat01", "proposal 1"),
    ]
)


@pytest.mark.parametrize(
    ("cited", "expected"),
    [
        (("E1", "E2"), Citations(2, 0, 0)),
        (("E2",), Citations(1, 0, 1)),  # a line of another component supports nothing alone
        (("E1", "E9"), Citations(2, 1, 0)),
        (("E3",), Citations(1, 0, 1)),  # a proposal is an opinion, not evidence
        (("E0", "X1"), Citations(2, 2, 1)),
    ],
)
def test_check_citations_counts_the_ids_of_no_line_and_the_causes_without_their_own(
    cited, expected
):
    answer = Answer((RankedCause("Tomcat01", REASONS[0], 0, 50, cited),), False, "")

    assert check_citations(answer, PACK) == expected
