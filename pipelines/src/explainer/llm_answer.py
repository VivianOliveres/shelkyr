"""The answer of the LLM explainer: its schema, and the checks code makes of it
(`llm-inference` rules 5, 10 and 11). It knows no server.

An answer that is cut, is not the JSON of the schema, or repeats a (component, reason) pair is
invalid (`InvalidAnswerError`, with its `Fault`): it is counted and never repaired. The ids of
the evidence it cites are checked against the pack (`check_citations`): a citation that fails is
counted, and the candidate stays (`.claude/decisions/architecture.md`, 2026-12-22, "Code checks
the citations and counts the ones that fail")."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from explainer.evidence import FIRST_MINUTE, Pack, Section
from scoring.root_cause import CANDIDATES, COMPONENTS, REASONS

MAX_CITED = 6
MAX_REASON_CHARS = 300


class Fault(StrEnum):
    CUT = "cut"
    UNPARSABLE = "unparsable"
    OFF_SCHEMA = "off_schema"
    REPEATED_PAIR = "repeated_pair"


class InvalidAnswerError(ValueError):
    def __init__(self, fault: Fault, detail: str) -> None:
        super().__init__(f"{fault.value}: {detail}")
        self.fault = fault


@dataclass(frozen=True)
class RankedCause:
    component: str
    reason: str
    start_minute: int
    confidence: int
    evidence: tuple[str, ...]


@dataclass(frozen=True)
class Answer:
    causes: tuple[RankedCause, ...]  # ranked
    doubt_alert: bool  # logged, never applied
    doubt_reason: str


@dataclass(frozen=True)
class Citations:
    """What failed in the citations of one answer."""

    cited: int
    unknown: int  # ids of no line of the pack
    unsupported: int  # causes that cite no evidence line of their own component


def _object(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(properties),
        "properties": properties,
    }


ANSWER_SCHEMA: dict[str, Any] = _object(
    {
        "candidates": {
            "type": "array",
            "minItems": CANDIDATES,
            "maxItems": CANDIDATES,
            "items": _object(
                {
                    "component": {"type": "string", "enum": list(COMPONENTS)},
                    "reason": {"type": "string", "enum": list(REASONS)},
                    "start_minute": {"type": "integer", "minimum": FIRST_MINUTE, "maximum": 0},
                    "confidence": {"type": "integer", "minimum": 0, "maximum": 100},
                    "evidence": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": MAX_CITED,
                        "items": {"type": "string", "pattern": "^E[0-9]{1,3}$"},
                    },
                }
            ),
        },
        "doubt_alert": {"type": "boolean"},
        "doubt_reason": {"type": "string", "maxLength": MAX_REASON_CHARS},
    }
)


SCHEMA_SHA256 = hashlib.sha256(json.dumps(ANSWER_SCHEMA).encode()).hexdigest()


def parse_answer(content: str | None, finish_reason: str | None) -> Answer:
    """The answer in `content`, complete when `finish_reason` is `stop`. Raises
    `InvalidAnswerError`."""
    if finish_reason != "stop":
        raise InvalidAnswerError(Fault.CUT, f"finish reason {finish_reason!r}, expected 'stop'")
    try:
        data = json.loads(content or "")
    except json.JSONDecodeError as error:
        raise InvalidAnswerError(Fault.UNPARSABLE, str(error)) from error
    _require(data, ANSWER_SCHEMA, "answer")
    causes = tuple(
        RankedCause(
            cause["component"],
            cause["reason"],
            cause["start_minute"],
            cause["confidence"],
            tuple(cause["evidence"]),
        )
        for cause in data["candidates"]
    )
    pairs = {(cause.component, cause.reason) for cause in causes}
    if len(pairs) < len(causes):
        raise InvalidAnswerError(Fault.REPEATED_PAIR, f"{len(pairs)} pair(s) of {len(causes)}")
    return Answer(causes, data["doubt_alert"], data["doubt_reason"])


_TYPES = {"object": dict, "array": list, "string": str, "integer": int, "boolean": bool}


def _require(found: object, schema: Mapping[str, Any], where: str) -> None:
    """Check `found` against the part of JSON Schema that `ANSWER_SCHEMA` uses, but for the
    pattern of an id, which `check_citations` judges."""

    def refuse(expected: str) -> InvalidAnswerError:
        return InvalidAnswerError(Fault.OFF_SCHEMA, f"{where}: expected {expected}")

    kind = schema["type"]
    # The exact type: a bool is an int in Python, not in JSON.
    if type(found) is not _TYPES[kind]:
        raise refuse(kind)
    value: Any = found
    if "enum" in schema and value not in schema["enum"]:
        raise refuse(f"one of the closed list, got {value!r}")
    if kind == "integer" and not schema["minimum"] <= value <= schema["maximum"]:
        raise refuse(f"{schema['minimum']} to {schema['maximum']}, got {value}")
    if kind == "string" and len(value) > schema.get("maxLength", len(value)):
        raise refuse(f"at most {schema['maxLength']} characters")
    if kind == "array":
        if not schema["minItems"] <= len(value) <= schema["maxItems"]:
            raise refuse(f"{schema['minItems']} to {schema['maxItems']} items, got {len(value)}")
        for rank, item in enumerate(value, start=1):
            _require(item, schema["items"], f"{where} {rank}")
    if kind == "object":
        if set(value) != set(schema["required"]):
            raise refuse(f"the keys {schema['required']}, got {sorted(value)}")
        for key, of in schema["properties"].items():
            _require(value[key], of, f"{where}.{key}")


def check_citations(answer: Answer, pack: Pack) -> Citations:
    """The citations of `answer` against the lines of `pack`, the one the model read. A line
    of `Section.PROPOSALS` is an opinion: it supports nothing."""
    known = pack.component_of
    evidence = {line.line_id for line in pack.lines if line.section is not Section.PROPOSALS}
    cited = [line_id for cause in answer.causes for line_id in cause.evidence]
    supported = [
        any(known[i] == cause.component for i in cause.evidence if i in evidence)
        for cause in answer.causes
    ]
    return Citations(len(cited), sum(i not in known for i in cited), supported.count(False))
