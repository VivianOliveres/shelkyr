"""The LLM explainer (`.claude/decisions/architecture.md`, 2026-12-22, "The LLM explainer is one
call over evidence that code selects, tried alone and as a reviewer of `rules-v3`"; the model
and its settings: `.claude/decisions/llm-policy.md`, same date), behind the `Explainer` contract
of `scoring.supplied_trigger`.

Asked at a trigger time T with a read limit R, it reads the telemetry the rules explainer reads,
`[T - LOOKBACK, R]`, writes the evidence pack (`explainer.evidence`), asks the model once under a
schema (`explainer.llm_prompt`, `explainer.llm_answer`) and maps the answer to `CANDIDATES`
candidates, each at T plus its start minute.

- **Two modes.** Alone: the pack only; no rule of the detector is computed. Reviewer: the pack,
  then the detector's rules that decided and the candidates of a rules explainer, `rules`, which
  is called (`RulesExplainer.explain_read`), never copied. The mode is whether it has `rules`.
- **No usable answer is not "no root cause".** An invalid answer is asked again once with
  another seed; a second one gives None, which the contract keeps apart from an empty answer:
  the trigger has no candidate, and end to end its detection is not dismissed. The model's own
  doubt of the alert is logged and dismisses nothing.
- **It keeps nothing between calls.** A call reads its fields, which never change, and its two
  instants. `calls` is written and never read by a call: what the scoring logs. So the calls
  can overlap (`workers`): one waits for the model while another reads. The reads are made one
  at a time, since each uses every core.
- **Components exchanged** (`swap`): the check that the answers follow the data and not a memory
  of this public dataset. The model reads each component under another name of its type, over the
  whole pack, and its answer is mapped back.
"""

import threading
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from enum import StrEnum
from typing import Any

import polars as pl

from explainer.calibration import Calibration
from explainer.evidence import (
    CHANGED_BY,
    FIRST_MINUTE,
    MAX_LINES,
    MAX_SERIES,
    MAX_SERIES_PER_FAMILY,
    MAX_TEMPLATES,
    ORDINARY_P,
    SLOWED_BY_MS,
    EvidenceVersion,
    Pack,
    Section,
    build_pack,
    require_no_date,
    swapped_components,
)
from explainer.llm_answer import (
    ANSWER_SCHEMA,
    SCHEMA_SHA256,
    Answer,
    Citations,
    InvalidAnswerError,
    check_citations,
    parse_answer,
)
from explainer.llm_prompt import Prompt
from explainer.rules import LOOKBACK, RulesExplainer, detector_decisions
from explainer.telemetry import Telemetry, instant, read_telemetry
from llm.client import ChatClient, ServerIdentity
from scoring.root_cause import Candidate
from storage.s3_client import S3Client

# The served name and the requests the server runs at once (`infra-local/docker-compose.yml`,
# service `llm`; a test holds them equal).
MODEL = "qwen3.8-27b-int4"
WORKERS = 8
# The model's own recommended sampling, sent in every request (`.claude/decisions/llm-policy.md`,
# 2026-12-22): its reasoning never ends at temperature 0. The cap of the reasoning is the
# prompt version's (`sampling_of`).
SAMPLING: dict[str, float | int] = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
}
ANSWER_TOKENS = 2000  # left for the answer after a reasoning at its cap
# The effort is a sentence the model's chat template adds before the instructions (`medium` adds
# none). Chosen by how often a reasoning ended before its cap, never by a score
# (`docs/scoring.md`, "The reasoning and its cap").
TEMPLATE_KWARGS: dict[str, Any] = {"enable_thinking": True, "reasoning_effort": "low"}
TRIES = 2  # an invalid answer is asked again once
_CUT_SLACK = 5
RETRY_SEED_STEP = 1000  # far over the seeds of the repeats, 1, 2, ...


def sampling_of(prompt: Prompt) -> dict[str, float | int]:
    """The sampling parameters sent with `prompt`."""
    return {
        **SAMPLING,
        "thinking_token_budget": prompt.reasoning_cap,
        "max_tokens": prompt.reasoning_cap + ANSWER_TOKENS,
    }


class Mode(StrEnum):
    ALONE = "alone"
    REVIEWER = "reviewer"


@dataclass(frozen=True)
class Exchange:
    """One request and its response, with what code made of it."""

    trigger_time: datetime
    read_until: datetime
    attempt: int  # from 1
    prompt_tokens: int
    latency_s: float
    request: dict[str, Any]
    response: dict[str, Any]
    answer: Answer | None  # None: invalid, `fault` says how
    citations: Citations | None
    fault: str | None
    reasoning_tokens: int  # of the reasoning text, counted by the server's tokenizer

    @property
    def completion_tokens(self) -> int:
        return self.response["usage"]["completion_tokens"]

    @property
    def answer_tokens(self) -> int:
        """What is not reasoning: the answer, and the few tokens that close the reasoning."""
        return self.completion_tokens - self.reasoning_tokens

    @property
    def reasoning_cut(self) -> bool:
        """The reasoning reached its cap: the server closed it, the model did not. `_CUT_SLACK`:
        the text counted again may give a token less than were generated."""
        return self.reasoning_tokens >= self.request["thinking_token_budget"] - _CUT_SLACK

    def record(self) -> dict[str, Any]:
        """As logged: its times are those of the scoring's records, never in the request."""
        return {
            **asdict(self),
            "trigger_time": self.trigger_time.isoformat(),
            "read_until": self.read_until.isoformat(),
            "reasoning_cut": self.reasoning_cut,
        }


@dataclass(frozen=True)
class LlmExplainer:
    s3: S3Client
    calibration: Calibration
    client: ChatClient
    server: ServerIdentity  # checked before the first call
    prompt: Prompt
    repeat: int = 1  # from 1; its seed
    rules: RulesExplainer | None = None  # the explainer reviewed; None: alone
    swap: bool = False
    # Per call, in the order they end, its exchanges: one, or two when the first was invalid.
    calls: list[tuple[Exchange, ...]] = field(
        init=False, repr=False, compare=False, default_factory=list
    )
    _reading: Any = field(init=False, repr=False, compare=False, default_factory=threading.Lock)

    workers = WORKERS  # calls that may overlap
    estimates_onset = True  # its candidates' time is the model's estimate, not the trigger's

    @property
    def name(self) -> str:
        return self.prompt.name

    @property
    def mode(self) -> Mode:
        return Mode.ALONE if self.rules is None else Mode.REVIEWER

    @property
    def title(self) -> str:
        """Of every repeat."""
        return f"{self.name} {self.mode.value}{' components swapped' if self.swap else ''}"

    @property
    def fitted_on(self) -> tuple[date, ...]:
        """The days its normal states were fitted on, sorted. A prompt written from the misses
        of the train days (`llm-v2`) adds none: the calibration is fitted on all of them."""
        rules = () if self.rules is None else self.rules.fitted_on
        return tuple(sorted({*self.calibration.fitted_on, *rules}))

    def explain(self, trigger_time: datetime, read_until: datetime) -> tuple[Candidate, ...] | None:
        """The candidates at `trigger_time`, from the telemetry available up to `read_until`;
        None without a valid answer (the module docstring). Raises `EvidenceTooLargeError`,
        `DateInPromptError`, or an `LlmServerError`."""
        with self._reading:
            telemetry = read_telemetry(self.s3, trigger_time - LOOKBACK, read_until)
            pack = self.pack(telemetry, trigger_time)
        exchanges: list[Exchange] = []
        try:
            answer = self._ask(pack, (trigger_time, read_until), exchanges)
        finally:  # a first exchange is kept when the second fails
            self.calls.append(tuple(exchanges))
        if answer is None:
            return None
        original = {name: name for name in swapped_components()}
        if self.swap:
            original = {shown: name for name, shown in swapped_components().items()}
        return tuple(
            Candidate(
                original[cause.component],
                cause.reason,
                trigger_time + timedelta(minutes=cause.start_minute),
            )
            for cause in answer.causes
        )

    def pack(self, telemetry: Telemetry, trigger_time: datetime) -> Pack:
        """What the model reads of `telemetry`, read up to its end, the read limit."""
        pack = build_pack(telemetry, trigger_time, self.calibration, self.prompt.evidence)
        if self.rules is not None:
            pack = pack.with_lines(_first_opinion(self.rules, telemetry, trigger_time))
        return pack.renamed(swapped_components()) if self.swap else pack

    def require_same_server(self) -> None:
        """Raises `ServerChangedError` when the server is no longer the one checked first."""
        self.client.require_same(self.server, TEMPLATE_KWARGS)

    def _ask(
        self, pack: Pack, asked: tuple[datetime, datetime], exchanges: list[Exchange]
    ) -> Answer | None:
        """The model's answer about `pack`, the first valid one of `TRIES`; each exchange is
        added to `exchanges`, under the instants `asked` for."""
        messages = self.prompt.messages(pack, reviewer=self.rules is not None)
        for message in messages:
            require_no_date(message["content"])
        answer_room = int(sampling_of(self.prompt)["max_tokens"])
        tokens = self.client.require_fits(messages, TEMPLATE_KWARGS, answer_room)
        for attempt in range(1, TRIES + 1):
            request = self._request(messages, attempt)
            started = time.perf_counter()
            response = self.client.complete(request)
            latency = time.perf_counter() - started
            judged = _judged(response, pack)
            reasoning = response["choices"][0]["message"].get("reasoning") or ""
            counted = self.client.count_tokens(reasoning) if reasoning else 0
            exchanges.append(
                Exchange(*asked, attempt, tokens, latency, request, response, *judged, counted)
            )
            answer = judged[0]
            if answer is not None:
                return answer
        return None

    def _request(self, messages: list[dict[str, str]], attempt: int) -> dict[str, Any]:
        return {
            "model": self.client.model,
            "messages": messages,
            **sampling_of(self.prompt),
            "seed": self.repeat + (attempt - 1) * RETRY_SEED_STEP,
            "chat_template_kwargs": TEMPLATE_KWARGS,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "root_cause", "schema": ANSWER_SCHEMA, "strict": True},
            },
        }

    def params(self) -> dict[str, Any]:
        """What it is, as MLflow params: the same for every repeat (`repeat_params` apart)."""
        rules = {} if self.rules is None else self.rules.params()
        named = self.prompt.evidence is not EvidenceVersion.V1
        ordinary = {"explainer.evidence.ordinary_p": ORDINARY_P} if named else {}
        return {
            "explainer.name": self.name,
            "explainer.mode": self.mode.value,
            "explainer.components_swapped": self.swap,
            "explainer.calibration_version": self.calibration.version_id,
            "explainer.calibration_days": _days(self.calibration.fitted_on),
            "explainer.fitted_on_days": _days(self.fitted_on),
            "explainer.lookback_s": LOOKBACK.total_seconds(),
            "explainer.reads_telemetry": True,
            **{f"explainer.prompt.{k}_sha256": v for k, v in self.prompt.hashes.items()},
            "explainer.answer_schema_sha256": SCHEMA_SHA256,
            "explainer.evidence.version": self.prompt.evidence.value,
            **ordinary,
            "explainer.evidence.first_minute": FIRST_MINUTE,
            "explainer.evidence.max_lines": MAX_LINES,
            "explainer.evidence.max_series": MAX_SERIES,
            "explainer.evidence.max_series_per_family": MAX_SERIES_PER_FAMILY,
            "explainer.evidence.max_templates": MAX_TEMPLATES,
            "explainer.evidence.slowed_by_ms": SLOWED_BY_MS,
            "explainer.evidence.changed_by": CHANGED_BY,
            **{f"explainer.llm.{key}": value for key, value in asdict(self.server).items()},
            **{f"explainer.llm.{key}": value for key, value in sampling_of(self.prompt).items()},
            **{f"explainer.llm.{key}": value for key, value in TEMPLATE_KWARGS.items()},
            "explainer.llm.tries": TRIES,
            "explainer.llm.workers": self.workers,
            **{f"reviewed.{key.removeprefix('explainer.')}": v for key, v in rules.items()},
        }

    def describe(self) -> str:
        """One line for the result table."""
        reviewed = f", reviewing {self.rules.title}" if self.rules is not None else ""
        swapped = ", component numbers exchanged in what the model reads" if self.swap else ""
        return (
            f"Explainer {self.name}, mode {self.mode.value}{reviewed}{swapped}: one call per "
            f"trigger to {self.server.model} over the evidence pack (families calibrated by "
            f"{self.calibration.version_id}, fitted on {_days(self.calibration.fitted_on)}); reads "
            f"the telemetry from {LOOKBACK.total_seconds() / 60:.0f} min before the trigger to "
            "its read limit"
        )


def _judged(
    response: dict[str, Any], pack: Pack
) -> tuple[Answer | None, Citations | None, str | None]:
    """The answer of `response` and its citations, or the fault that makes it invalid."""
    choice = response["choices"][0]
    try:
        answer = parse_answer(choice["message"]["content"], choice["finish_reason"])
    except InvalidAnswerError as error:
        return None, None, error.fault.value
    return answer, check_citations(answer, pack), None


def _first_opinion(
    rules: RulesExplainer, telemetry: Telemetry, trigger_time: datetime
) -> list[tuple[Section, str, str]]:
    """What a reviewer reads after the pack: per component and rule of the detector, when it
    decided from `FIRST_MINUTE` to the read limit, then the candidates of `rules`."""
    detector = rules.detector
    decided = detector_decisions(telemetry, detector.levels, detector.rules)
    since = trigger_time + timedelta(minutes=FIRST_MINUTE)
    at = pl.col("at")
    # A run already open: a decision less than the detector's quiet period before.
    earlier = decided.filter(at.is_between(instant(since - detector.quiet), instant(since), "left"))
    open_before = set(earlier.select("component", "rule").iter_rows())
    fired = (
        decided.filter(at >= instant(since))
        .group_by("component", "rule")
        .agg(at.min().alias("first"), at.max().alias("last"), at.n_unique().alias("times"))
        .sort("first", "component", "rule")
    )
    lines = []
    for component, rule, first, last, times in fired.iter_rows():
        standing = f", and before minute {FIRST_MINUTE}" if (component, rule) in open_before else ""
        text = (
            f"rule {rule} decided {times} time(s), first at {_instant(trigger_time, first)}, last "
            f"at {_instant(trigger_time, last)}{standing}"
        )
        lines.append((Section.RULES, component, text))
    for rank, candidate in enumerate(rules.explain_read(telemetry, trigger_time), start=1):
        start = _instant(trigger_time, candidate.time)
        text = f"proposal {rank}: {candidate.reason}, started at {start}"
        lines.append((Section.PROPOSALS, candidate.component, text))
    return lines


def _instant(trigger_time: datetime, moment: datetime) -> str:
    """`moment` in minutes after the trigger, to the second: whole minutes would move a proposal
    by up to a minute, the tolerance of the score."""
    return f"{(moment - trigger_time) / timedelta(minutes=1):.2f}"


def _days(days: Sequence[date]) -> str:
    return ",".join(str(day) for day in days)
