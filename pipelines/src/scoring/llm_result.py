"""What a result adds when the explainer is a model (`explainer.llm`): how its answers went, every
request and response, and the repeats with their spread (`llm-inference` rules 1, 5, 11 and 14).
Nothing for another explainer: its params, tags, metrics and tables are unchanged.

A model samples, so a result is a number of repeats, each with its own seed and scored on its own
exactly as another explainer's result is: no vote is taken between them. A seed tells the
repeats apart and does not reproduce one: the server batches the requests that overlap, and the
same request with the same seed was seen to give another answer in another batch (2026-12-22).
The exchanges are the record of a repeat. `log_repeats` makes
one MLflow run for the whole, holding the range of every metric over the repeats and how often
they agree on the first candidate, and inside it one run per repeat, the result as the stage
logs it, with its exchanges (`EXCHANGES_ARTIFACT`). What the result is on is logged when the
outer run opens (`Known`): interrupted, by an error or by hand, it still says its day roles, its
eval marking and its caveats. A repeat is logged when it ends: a server lost later leaves it, and
the exchanges of the repeat it stopped are kept on the outer run. The server is checked again
before each repeat: a result is of one annotator.
"""

import dataclasses
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import mlflow
import numpy as np

from explainer.llm import SAMPLING, Exchange, LlmExplainer
from explainer.llm_answer import Fault
from ml.reproducibility import log_run_provenance
from scoring.day_roles import DayRole
from scoring.root_cause import TOP_K, Element, metric_name

EXCHANGES_ARTIFACT = "llm/exchanges.json"
INTERRUPTED_ARTIFACT = "llm/exchanges-interrupted.json"
SUMMARY_ARTIFACT = "result/repeats.txt"
AGREEMENT_ARTIFACT = "result/first_candidates.json"
# The days a version of the prompt, of the evidence and of the settings is chosen on
# (`.claude/decisions/architecture.md`, 2026-12-22, "At most three prompt versions, chosen on
# train"): its number on a tuning day is not a chosen one.
PROMPT_CHOSEN_ON = DayRole.TRAIN

Pair = tuple[str, str]  # the component and the reason of a candidate


# --- One repeat -------------------------------------------------------------------------------


def llm_tags(explainer: Any) -> dict[str, str]:
    """The tags of a result of a model, the same for every repeat; none for another explainer."""
    if not isinstance(explainer, LlmExplainer):
        return {}
    return {
        "explainer_mode": explainer.mode.value,
        "components_swapped": str(explainer.swap).lower(),
        "prompt_chosen_on": PROMPT_CHOSEN_ON.value,
    }


def repeat_name(explainer: Any) -> str:
    """What a run's name adds: which repeat it is."""
    return f", repeat {explainer.repeat}" if isinstance(explainer, LlmExplainer) else ""


def is_repeat(explainer: Any) -> bool:
    """Its MLflow run is a repeat's, inside the run of `log_repeats`."""
    return isinstance(explainer, LlmExplainer)


def repeat_params(explainer: Any) -> dict[str, Any]:
    if not isinstance(explainer, LlmExplainer):
        return {}
    return {"explainer.llm.repeat": explainer.repeat}


def llm_artifacts(explainer: Any) -> dict[str, dict[str, Any]]:
    """Every request and response with the identity of the server, by artifact path."""
    if not isinstance(explainer, LlmExplainer):
        return {}
    return {EXCHANGES_ARTIFACT: _exchanges_record(explainer)}


def _exchanges_record(explainer: LlmExplainer) -> dict[str, Any]:
    exchanges = [exchange for call in explainer.calls for exchange in call]
    in_order = sorted(exchanges, key=lambda e: (e.trigger_time, e.attempt))
    return {
        "server": asdict(explainer.server),
        "exchanges": [exchange.record() for exchange in in_order],
    }


def llm_metrics(explainer: Any) -> dict[str, float]:
    """How the answers of a model went, over the triggers it was asked about: the tokens and
    the seconds of a trigger are those of its two exchanges when the first was invalid."""
    if not isinstance(explainer, LlmExplainer) or not explainer.calls:
        return {}
    calls = explainer.calls
    exchanges = [exchange for call in calls for exchange in call]
    faults = Counter(exchange.fault for exchange in exchanges if exchange.fault is not None)
    answered = [call[-1] for call in calls if call[-1].answer is not None]
    return {
        "llm.triggers": len(calls),
        "llm.valid_answers": len(answered),
        "llm.valid_at_first_try": sum(call[0].answer is not None for call in calls),
        "llm.unanswered": len(calls) - len(answered),
        "llm.invalid_answers": faults.total(),
        **{f"llm.invalid.{fault.value}": faults[fault.value] for fault in Fault},
        "llm.reasonings_cut": sum(exchange.reasoning_cut for exchange in exchanges),
        "llm.reasonings": len(exchanges),
        **_citation_metrics(answered),
        **_spread("prompt_tokens", [sum(e.prompt_tokens for e in call) for call in calls]),
        **_spread("completion_tokens", [sum(e.completion_tokens for e in call) for call in calls]),
        **_spread("reasoning_tokens", [sum(e.reasoning_tokens for e in call) for call in calls]),
        **_spread("answer_tokens", [sum(e.answer_tokens for e in call) for call in calls]),
        **_spread("latency_s", [sum(e.latency_s for e in call) for call in calls]),
    }


def _citation_metrics(answered: Sequence[Exchange]) -> dict[str, float]:
    citations = [exchange.citations for exchange in answered if exchange.citations is not None]
    return {
        "llm.citations": sum(c.cited for c in citations),
        "llm.citations_of_no_line": sum(c.unknown for c in citations),
        "llm.candidates_without_own_line": sum(c.unsupported for c in citations),
        "llm.alerts_doubted": sum(
            exchange.answer is not None and exchange.answer.doubt_alert for exchange in answered
        ),
    }


def _spread(name: str, values: Sequence[float]) -> dict[str, float]:
    return {
        f"llm.{name}_median": float(np.median(values)),
        f"llm.{name}_p90": float(np.quantile(values, 0.9)),
        f"llm.{name}_max": float(max(values)),
    }


def llm_lines(explainer: Any) -> list[str]:
    """The same, as the lines of a table after an empty one; none for another explainer."""
    m = llm_metrics(explainer)
    if not m:
        return []
    faults = ", ".join(f"{fault.value} {m[f'llm.invalid.{fault.value}']:.0f}" for fault in Fault)
    spreads = "; ".join(
        f"{label} {m[f'llm.{name}_median']:.0f} median, {m[f'llm.{name}_p90']:.0f} p90, "
        f"{m[f'llm.{name}_max']:.0f} max"
        for label, name in (
            ("prompt tokens", "prompt_tokens"),
            ("reasoning tokens", "reasoning_tokens"),
            ("answer tokens", "answer_tokens"),
            ("seconds", "latency_s"),
        )
    )
    return [
        "",
        f"answers: {m['llm.valid_answers']:.0f} valid over {m['llm.triggers']:.0f} trigger(s), "
        f"{m['llm.valid_at_first_try']:.0f} at the first try; without a usable answer, no "
        f"candidate and not dismissed: {m['llm.unanswered']:.0f}; invalid answers: "
        f"{m['llm.invalid_answers']:.0f} ({faults})",
        f"citations: {m['llm.citations']:.0f}, of no line {m['llm.citations_of_no_line']:.0f}; "
        f"candidates citing no line of their component: "
        f"{m['llm.candidates_without_own_line']:.0f}; alerts doubted (not applied): "
        f"{m['llm.alerts_doubted']:.0f}",
        f"per trigger: {spreads}",
        f"reasonings cut at the cap of {SAMPLING['thinking_token_budget']} tokens: "
        f"{m['llm.reasonings_cut']:.0f} of {m['llm.reasonings']:.0f}",
    ]


# --- The repeats --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Repeat:
    """What the summary reads of one repeat's result, already logged."""

    run_name: str  # of the stage's result, the repeat left out
    tags: Mapping[str, str]
    params: Mapping[str, Any]
    metrics: Mapping[str, float]  # as logged
    firsts: Mapping[str, Pair | None]  # per trigger id, its first candidate
    table: str


@dataclass(frozen=True)
class Known:
    """What is known of a result before anything is scored."""

    experiment: str  # of MLflow
    dataset_version: str
    tags: Mapping[str, str]
    params: Mapping[str, Any]


def log_repeats(
    explainer: LlmExplainer,
    repeats: int,
    score: Callable[[LlmExplainer], Repeat],
    known: Known,
) -> tuple[str, str]:
    """`explainer` scored `repeats` times by `score`, which computes and logs one repeat's
    result; the run of the whole and its table. Raises `ValueError` for no repeat,
    `ServerChangedError` when the server changed between two."""
    if repeats < 1:
        raise ValueError(f"{repeats} repeat(s): expected at least 1")
    mlflow.set_experiment(known.experiment)
    done: list[Repeat] = []
    name = f"{explainer.title}, {repeats} repeat(s)"
    with mlflow.start_run(run_name=name, tags={**known.tags, "repeats": str(repeats)}) as run:
        mlflow.log_params({**known.params, "explainer.llm.repeats": repeats})
        log_run_provenance(known.dataset_version)
        for rank in range(1, repeats + 1):
            one = dataclasses.replace(explainer, repeat=rank)
            one.require_same_server()
            try:
                done.append(score(one))
            except BaseException:  # an interruption by hand too: it is raised again
                mlflow.log_dict(_exchanges_record(one), INTERRUPTED_ARTIFACT)
                raise
        table = summary_table(done)
        mlflow.set_tags({**done[0].tags, "mlflow.runName": _name(done)})
        mlflow.log_params(dict(done[0].params))
        mlflow.log_metrics(summary_metrics(done))
        mlflow.log_dict({"first_candidates": _firsts_record(done)}, AGREEMENT_ARTIFACT)
        mlflow.log_text(table, SUMMARY_ARTIFACT)
    return run.info.run_id, table


def _name(done: Sequence[Repeat]) -> str:
    return f"{done[0].run_name}, {len(done)} repeat(s)"


def summary_metrics(done: Sequence[Repeat]) -> dict[str, float]:
    """The range over the repeats of each metric every one of them has, and from two repeats on
    the triggers on which they all give the same first candidate. A trigger without a candidate
    in some repeat is no agreement."""
    shared = [key for key in done[0].metrics if all(key in repeat.metrics for repeat in done)]
    ranges = {}
    for key in shared:
        values = [repeat.metrics[key] for repeat in done]
        ranges |= {f"range.{key}.min": min(values), f"range.{key}.max": max(values)}
    counts = {"repeats.count": len(done), "repeats.triggers": len(done[0].firsts)}
    if len(done) < 2:
        return {**ranges, **counts}
    triggers = list(done[0].firsts)
    pairs = [{repeat.firsts[trigger] for repeat in done} for trigger in triggers]
    components = [{None if p is None else p[0] for p in of} for of in pairs]
    return {
        **ranges,
        **counts,
        "repeats.same_first_component": sum(len(of) == 1 and None not in of for of in components),
        "repeats.same_first_component_reason": sum(len(of) == 1 and None not in of for of in pairs),
    }


def _firsts_record(done: Sequence[Repeat]) -> dict[str, list[Pair | None]]:
    """Per trigger id, the first candidate of each repeat, in order."""
    return {trigger: [repeat.firsts[trigger] for repeat in done] for trigger in done[0].firsts}


def summary_table(done: Sequence[Repeat]) -> str:
    """The counts of each element per repeat with their range, the agreement, then the table
    of each repeat."""
    m = summary_metrics(done)
    incidents = f"{done[0].metrics['root_cause.incidents']:.0f}"
    lines = [f"{_name(done)}: each repeat scored on its own, no vote", ""]
    for element in Element:
        cells = []
        for k in TOP_K:
            name = metric_name(element, k)
            each = ", ".join(f"{repeat.metrics[name]:.0f}" for repeat in done)
            low, high = m[f"range.{name}.min"], m[f"range.{name}.max"]
            cells.append(f"top-{k}: {each} of {incidents} (range {low:.0f} to {high:.0f})")
        lines.append(f"{element.value:<18}" + "   ".join(f"{cell:<40}" for cell in cells).rstrip())
    if len(done) > 1:
        lines += [
            "",
            f"same first candidate in every repeat: component on "
            f"{m['repeats.same_first_component']:.0f} of {m['repeats.triggers']:.0f} trigger(s), "
            f"component and reason on {m['repeats.same_first_component_reason']:.0f}",
        ]
    for rank, repeat in enumerate(done, start=1):
        lines += ["", f"=== Repeat {rank} ===", repeat.table]
    return "\n".join(lines)
