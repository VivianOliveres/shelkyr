#!/usr/bin/env bash
# Test bench for the PreToolUse guard; the cases live in test_guard.py. Runs from any directory.
exec python3 -I "$(dirname "${BASH_SOURCE[0]}")/test_guard.py" "$@"
