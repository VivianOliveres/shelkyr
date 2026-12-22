# LLM policy

## 2026-11-25: Local models first; hosted APIs allowed for benchmarks and judging

**Problem**: the explainer and the judges need LLMs, and the target environment of this
kind of platform usually keeps inference inside its own perimeter.
**Decided**: vLLM on the local GPU is the default for every LLM step. A hosted API may be
used to benchmark against the local model and to judge explanations; each paid run is
estimated and announced before it starts. The Bank dataset is public and masked at the
source, so nothing sensitive leaves the machine. Decided by the owner.
**Rejected**:
- Local only: closest to a bank's constraint, but it removes the comparison with frontier
  models on the same bench.
- No policy: each experiment would have chosen for itself.
**Open**: which local model and which hosted models; the spending limit per run.

## 2026-12-22: The explainer runs on Qwen3.8 27B INT4 locally; Claude Opus 5.6 is the hosted comparison, up to 30 USD

*The hosted comparison was dropped by the owner the same day, for its cost, before any call:
`.claude/decisions/architecture.md`, "`rules-v3` stays the explainer".*

**Problem**: the entry of 2026-11-25 left the models and the spending limit open.
**Decided** (by the owner, 2026-12-22):
- Local: `RedHatAI/Qwen3.8-27B-INT4` (revision `91bd022d5b49442a868bc35008f6c21e1860edfa`),
  served by vLLM, for both modes of the LLM explainer.
- Hosted: `claude-opus-5-6`, the "alone" mode only, same evidence and prompts, through the
  batch API. Limit 30 USD for this comparison; the estimate is corrected after the pilot and
  given to the owner before the launch. It tells a weak model from weak evidence.
- The provider keeps the prompts 30 days: accepted, the dataset is public and masked.
**Rejected**: a smaller local model first (Qwen3.5 9B): on this many incidents a failure would
not say whether the size or the evidence is at fault.

## 2026-12-22: The local explainer model samples with its own recommended settings and a capped reasoning

**Problem**: the pilot on 6 train incidents (scratch `llm-design/pilot.py`, draft evidence, not a
measure of accuracy) showed that Qwen3.8 27B INT4 never ends its reasoning at temperature 0:
6 answers of 6 were cut at 16,000 tokens with no answer, after 255 s, the text going back and
forth over a conclusion already reached.
**Decided** (by Claude, within the approved design; cheap to change on train):
- Reasoning on, temperature 1.0, top_p 0.95, top_k 20 (the model's `generation_config.json`),
  sent in every request, a fixed seed per repeat, and `thinking_token_budget` at 3,000: 6 valid
  answers of 6 in 61 s with 6 requests at once. The cap and the reasoning switch are part of
  what the three prompt versions may change on train, nowhere else.
- The repeats measure the spread. Temperature 0 did not remove it: with reasoning off, 3 of 6
  identical pairs of requests differed in the ranking or the reason of their candidates.
**Rejected**: reasoning off as the default: 8 to 23 s and always valid, but it settled on the
first noisy series it met. It stays a variant to try on train.
**What the pilot asks of the evidence**: a series is chosen by how unusual it is against quiet
periods, not against its own last hour (single-core CPU swings were picked); each series comes
with its normal range; the slowed calls are given per minute, not pooled over two hours.

## 2026-12-22: The local explainer reasons at low effort, up to 6,000 tokens

**Problem**: with the cap of 3,000 of the entry above, no reasoning of 10 ended by itself, at
medium or at low effort: a wrong answer could come from the cut and not from the evidence.
**Decided** (by Claude, within the approved design): `reasoning_effort` low and
`thinking_token_budget` 6,000 (replaces 3,000). Chosen by finish rate and cost on 10 train
triggers, no answer scored: the cheapest setting where at least 8 of 10 reasonings end by
themselves (8 of 10; the table is in `docs/scoring.md`). It is `llm-v1`'s setting and uses none
of the three prompt versions; a later version may change it, on train.
**Rejected**: medium at 6,000 (6 of 10); medium at 12,000 (9 of 10, 45% more wall time).

## 2026-12-22: `llm-v2` may reason up to 10,000 tokens and asks for a bounded procedure

**Problem**: on train, `llm-v1` was right on component and reason in 58 of the 77 answers whose
reasoning ended by itself, and in 16 of the 52 that were cut at 6,000 tokens (hard incidents
also reason longer, so the cut is not proven to be the cause).
**Decided** (by Claude, within the approved design): `llm-v2`, the second of the three prompt
versions, is written from the train misses of `llm-v1`: how to tell the confused reasons apart, four
steps and at most three hypotheses, the ordinary families named without their value. Its cap is
10,000, effort low. `llm-v1` keeps its own settings and stays runnable. The changes are
measured together: three versions are too few to separate them.
**Rejected**: a longer cap with the prompt of `llm-v1`: it would leave the confusions between reasons.
