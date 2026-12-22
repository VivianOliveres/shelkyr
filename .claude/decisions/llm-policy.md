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
