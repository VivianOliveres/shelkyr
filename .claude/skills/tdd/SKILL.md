---
name: tdd
description: Implement a feature or a bug fix test-first with the RED, GREEN, REFACTOR cycle. Use when the user asks for TDD or a test-first implementation.
argument-hint: "<feature or bug description>"
---

# TDD

1. **RED**: write the minimal test for ONE behaviour before the implementation. A missing
   function fails with an import or compile error, which is not yet the right reason: add an
   empty stub, run again, and watch the ASSERTION fail.
2. **GREEN**: the minimum code that passes. No extra feature, no optimisation.
3. **REFACTOR** with the tests green, running them after each change.
4. Repeat from 1 for the next behaviour. Test the behaviour, not the implementation.
5. Finish with `just mutate` and the delivery evidence of the testing rule.

Test-first is skipped for throwaway code and configuration changes; the tests are still
written before the work is called done.
