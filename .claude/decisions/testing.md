# Testing

## 2026-11-30: The mutation run is a report, not a gate

**Problem**: `just mutate` had to end with every mutant of the changed lines killed before a
commit. Holding that bar took a growing set of workarounds: 72 `# pragma: no mutate` lines
(58 of them on log, error or help wording), a 230-line driver around mutmut, a forkserver
setting for Polars, a cache deleted before each run, tests rewritten because parallel
workers shared TCP ports, and six Rust survivors in code that only runs against a broker.
Each workaround answered a documented limit of the tools (mutmut issues 545, 597, 626 and
641; the hermetic-test requirement of cargo-mutants), so the list could only grow.

**Decided** (by the owner, on Claude's proposal, after a review of published practice):
- The rule that holds is the manual one: a new test is seen failing, on the unfixed code
  for a bug fix, or by breaking by hand the line it claims to cover.
- `just mutate` stays, once per delivery, as a report. It exits 0 when the tools ran,
  whatever survived, and 2 when a tool failed. A survivor that shows a behaviour no test
  checks gets a test; the others are named in the delivery and left.
- Code with nothing to assert is excluded by setting rather than line by line: log calls
  in Python (`[tool.mutmut]` in `pipelines/pyproject.toml`), the start-up and broker wiring
  of a Rust crate (its `.cargo/mutants.toml`). This supersedes the owner's choice of
  2026-11-27 (kept in no entry) to keep the logged values mutated: the cost, a wrong
  logged value going unseen by the run, is accepted now that the run decides nothing.
- A dismissal elsewhere is a line pragma or `#[mutants::skip]` with its reason, the form
  the tools document.
- mutmut is upgraded to 3.9.0, which fixes the stale results after a test is edited.

**Rejected**:
- Keeping the clean-exit gate: Google and Meta show survivors as review hints on the diff
  and do not block on them; Stryker's failing threshold is off by default; cargo-mutants
  presents its failing exit code for trees that are already thoroughly tested.
- A committed file of accepted survivors (Claude's proposal): no tool has one, so it would
  be one more home-made mechanism to maintain.
- Dropping the tools and keeping only the manual proof: the manual proof checks the lines
  the author thought of, and the run is what found the six gaps hidden by the shared ports.
- Running it in pre-commit or on every commit: no source recommends it, and a run takes
  minutes.

**Open**: a full (not diff) run from time to time, which both cargo-mutants and PIT advise
because a diff run cannot see a test weakened elsewhere. Not scheduled; the owner's call.
