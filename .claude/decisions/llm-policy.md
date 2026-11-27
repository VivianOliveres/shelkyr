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
