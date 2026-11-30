# Testing

## A test proves nothing until it has been seen failing

- Bug fix: write the test first and watch it fail on the unfixed code for the right reason
  (an assertion, not an import or compile error).
- New behaviour, or a test added to code already written: break by hand the line the test
  claims to cover (invert the condition, delete the statement, return early), watch THAT
  test fail, restore. A test that stays green is rewritten, never shipped.
- Fixtures have production shape with synthetic values: same columns and types, optional
  fields absent where production leaves them absent. A tidy fixture exercises a branch
  production never takes.
- A guard nothing calls guards nothing: after writing an assertion helper, a lint or a
  validator, grep its call sites.
- A test never signals a process it did not start, never sleeps a fixed time, never depends
  on another test.

## One mutation run per delivery, as a report

`scripts/mutate-diff.sh [<base-ref>]` (`just mutate`) mutates only the lines changed since
the base ref, on a copy of the tree. It is a report, not a gate: it exits 0 when the tools
ran, whatever survived (`.claude/decisions/testing.md`).

- Read the survivors. One that shows a behaviour no test checks gets a test. The others (an
  equivalent mutant, wording, wiring that only runs against the stack) are left.
- Code with nothing to assert is excluded by setting: log calls in `[tool.mutmut]`, the
  start-up and broker wiring of a crate in its `.cargo/mutants.toml`. Elsewhere a dismissal
  is a line pragma or `#[mutants::skip]` with its reason.
- Counts that differ between two runs on the same code mean a test is not hermetic (a
  shared port, the real clock): fix the test before reading the report.

## Before writing: answer in one line each

1. Which behaviours change, and which named test covers each?
2. Which existing behaviour could this break, and which test would show it?
3. Which public functions or handlers in the files you will touch have no test? Report them;
   do not fix them unasked.

## Delivery evidence

- The full suite of the part you touched: the command and its counts as printed. A failing,
  skipped or flaky test is reported as such, never as passing.
- The mutation run: the command, the killed and surviving counts, and one line per survivor
  saying whether it got a test or why it is left.
