# Testing

## A test proves nothing until it has been seen failing

- Bug fix: write the test first and watch it fail on the unfixed code for the right reason
  (an assertion, not an import or compile error).
- Fixtures have production shape with synthetic values: same columns and types, optional
  fields absent where production leaves them absent. A tidy fixture exercises a branch
  production never takes.
- A guard nothing calls guards nothing: after writing an assertion helper, a lint or a
  validator, grep its call sites.
- A test never signals a process it did not start, never sleeps a fixed time, never depends
  on another test.

## One mutation run per delivery

`scripts/mutate-diff.sh [<base-ref>]` (`just mutate`) mutates only the lines changed since
the base ref, on a copy of the tree. Each survivor in changed code gets a new test or a
one-line justification.

## Before writing: answer in one line each

1. Which behaviours change, and which named test covers each?
2. Which existing behaviour could this break, and which test would show it?
3. Which public functions or handlers in the files you will touch have no test? Report them;
   do not fix them unasked.

## Delivery evidence

- The full suite of the part you touched: the command and its counts as printed. A failing,
  skipped or flaky test is reported as such, never as passing.
- The mutation run: the command, the killed and surviving counts, and one line per survivor.
