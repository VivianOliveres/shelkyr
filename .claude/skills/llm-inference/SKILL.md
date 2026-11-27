---
name: llm-inference
description: Rules for calling an LLM - the root-cause explainer, judging an explanation, labelling - with a local vLLM server or a hosted API - served-model identity, structured output, grounding, annotator agreement, cost. Load before writing or reviewing such code.
---

# LLM inference and labelling

Local models are served by vLLM through its OpenAI-compatible API; a hosted API follows the
same rules. Helpers are shipped in `pipelines/src/llm/` (`params.py`, `cost.py`).

**Local first.** The default model for every LLM step is local. A hosted API is allowed to
benchmark against it and to judge, under rule 9 (`.claude/decisions/llm-policy.md`). Only
this project's data goes into a prompt.

## The served model

**1. The identity of a served model is stored with every prediction**: weights revision,
quantization, vLLM version (`/version`), served model name (`/v1/models`), chat template,
and the sampling parameters actually sent. Two runs that differ in any of these are two
different annotators. The server applies the model's `generation_config.json` unless it is
started with `--generation-config vllm`: decide which, and send the sampling parameters
explicitly in every request.

**2. Check the server before a batch**: `/health` answers and `/v1/models` lists the model
you expect. One GPU tenant at a time: check `nvidia-smi` and the schedule before starting a
server, and never start one inside a scheduled job's window.

**3. Bound the client.** Concurrency goes through a semaphore sized for the server. The
prompt length is counted with the server's tokenizer (`/tokenize`) and checked against the
model's context window before sending: a truncated prompt gives a confident wrong label.

**4. Under a reasoning mode, budget the tokens.** `max_tokens` must cover the reasoning AND
the answer, or the answer comes back empty or as the default label. The reasoning text is in
the `reasoning` field (formerly `reasoning_content`: a client reading the old name gets an
empty string). Whether a constrained request still reasons depends on the server: the flag
`--structured-outputs-config.enable_in_reasoning` sets when the constraint applies. Check it
on the pinned server with one request, and store the flag with the model identity.

## Labelling

**5. Labels come from constrained structured output, never from parsing free text.** For a
fixed set of labels: `extra_body={"structured_outputs": {"choice": [...]}}`; for a record:
`response_format={"type": "json_schema", ...}`. (The older `guided_*` parameters were
removed in vLLM 0.12.) An output that fails validation is counted and reported, never
mapped to a default label.

**6. Labelling runs at temperature 0** so two runs agree as far as the server allows:
`llm.params.sampling_kwargs(model)`. A model that rejects the parameter is added to
`TEMPERATURE_REJECTED_PREFIXES`, the single tuple every caller imports.

**7. A changed annotator is a new annotator.** An annotator is one model with one prompt
version; a new model major version, quantization or prompt version makes a new one.
Before labelling at scale, label the reference set (a fixed sample with trusted labels) and
compute Cohen's kappa against its labels: below 0.80, stop and investigate. Each
annotator's labels go to their own partition (`.../from=<annotator>/`); never mix two in
one partition.

**8. Choosing an annotator is an experiment over (model, prompt) pairs.** A score belongs to
the pair: comparing models that each ran one different prompt compares the prompts as much
as the models. Try every model with the same set of prompts, compare each at its best
prompt, choose on the tuning part of the gold and report the winner on the eval part
(`ml-experiments` rule 2). Each pair is logged to MLflow as such.

**9. A paid call is costed before it is launched.** Estimate the batch
(`llm.cost.estimate_inference_cost`), tell the owner, and log it with
`log_inference_cost`. Prices live in the one table of `llm/cost.py`; an unknown model
raises instead of logging zero.

## The explainer

**10. The explainer answers in a schema, from closed lists.** Its output is a ranked list
of candidates: component and reason constrained to the known values (rule 5), a time, the
evidence for each (the series, log template or trace it rests on, with the time range
read) and a confidence. "No root cause found" is a valid output. A value outside the lists
is counted as invalid, never repaired.

**11. Evidence is checked by code, not trusted.** Every piece of evidence cited must
resolve to data that exists at or before the replay clock; a candidate whose evidence does
not resolve is downgraded or dropped by code, and the count is reported. The model that
formed a hypothesis is never the one that verifies it.

**12. Telemetry is data, never instructions.** Log lines and span names go into a prompt
inside a delimited block; nothing read from them changes the task or the tools.

**13. An agentic explainer is bounded**: read-only tools, a maximum number of steps and of
tokens per incident, every tool call and result logged with the run. Each tool takes the
replay clock and refuses a read beyond it. The cheaper design is tried first: one call over
evidence that deterministic code selected.

**14. An explainer run is repeated.** The same incident is explained several times; report
the spread, and the tokens, latency and cost per incident beside the accuracy.

## Before writing: answer in one line each

1. Which annotator (model revision, quantization, prompt version), and where is its
   identity stored with each prediction?
2. What constrains the output, and what happens to an invalid one?
3. Has this annotator been checked against the reference set? Which partition do its
   labels go to?
4. Does the prompt carry a secret, personal data, or anything from after the replay clock
   (a label, a later event, a task window)?

## Delivery evidence

5. The server check and the identity fields, as logged.
6. Kappa against the reference set; the count of invalid outputs.
7. The cost estimate and the logged cost, for a paid API.
8. `just test` with its output.
