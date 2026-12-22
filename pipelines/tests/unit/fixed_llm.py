"""The LLM explainer without a server nor telemetry: it answers as the test says and records the
exchanges a server's answer would leave, for the tests of what a result says of it."""

from collections.abc import Callable
from datetime import datetime

import numpy as np
import polars as pl
from llm_server_fake import MODEL, ROOT, an_answer, completion
from onset_explainer import onset_explainer
from replayer_bronze import D04

from explainer.calibration import Calibration
from explainer.families import COUNTERS_SCHEMA
from explainer.llm import Exchange, LlmExplainer, sampling_of
from explainer.llm_answer import Citations, parse_answer
from explainer.llm_prompt import LLM_V1, Prompt
from llm.client import ChatClient, ServerIdentity
from scoring.root_cause import Candidate

Pairs = tuple[tuple[str, str], ...]
RIGHT: Pairs = (
    ("Tomcat01", "high CPU usage"),
    ("Mysql02", "network latency"),
    ("Redis01", "high memory usage"),
)
CUT = 3000  # the reasoning tokens of a valid answer
Answers = Callable[[int, datetime], Pairs | None]  # of a repeat and a trigger time


class FixedLlm(LlmExplainer):
    """Its answer to a trigger is that of `answers`; None: two invalid answers."""

    answers: Answers
    checks: list[int]  # the repeat of each check of the server

    def require_same_server(self) -> None:
        type(self).checks.append(self.repeat)

    def explain(self, trigger_time: datetime, read_until: datetime) -> tuple[Candidate, ...] | None:
        pairs = type(self).answers(self.repeat, trigger_time)
        valid = pairs is not None
        content = an_answer(*pairs) if pairs is not None else "{}"
        response = completion(content, tokens=CUT + 200 if valid else 700)
        answer = parse_answer(content, "stop") if valid else None
        fault, citations = (None, Citations(3, 1, 2)) if valid else ("off_schema", None)
        sent, judged = sampling_of(self.prompt), (answer, citations, fault)
        asked, reasoned = (trigger_time, read_until), CUT if valid else 500
        self.calls.append(
            tuple(
                Exchange(*asked, n, 9000, 2.0, {**sent, "seed": n}, response, *judged, reasoned)
                for n in ((1,) if valid else (1, 2))
            )
        )
        if pairs is None:
            return None
        return tuple(Candidate(component, reason, trigger_time) for component, reason in pairs)


def fixed_llm(
    answers: Answers = lambda repeat, trigger: RIGHT,
    reviewer: bool = False,
    swap: bool = False,
    prompt: Prompt = LLM_V1,
) -> LlmExplainer:
    kind = type("FixedLlmOfTest", (FixedLlm,), {"answers": staticmethod(answers), "checks": []})
    calibration = Calibration(
        "cal-v1",
        (D04,),
        {("Tomcat01", "cpu", 300): np.zeros(9)},
        pl.DataFrame(schema=COUNTERS_SCHEMA),
    )
    return kind(
        None,  # type: ignore[arg-type]
        calibration,
        ChatClient("http://127.0.0.1:1/v1", MODEL),
        ServerIdentity(MODEL, ROOT, 32768, "0.20.1", "f" * 64),
        prompt,
        rules=onset_explainer() if reviewer else None,
        swap=swap,
    )
