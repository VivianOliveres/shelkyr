import logging
from unittest.mock import patch

import polars as pl

from steps.gate_example import apply_gate

ROWS = pl.DataFrame({"id": ["1", "2", "3", "4", "5", "6"]})


def test_apply_gate_with_usable_scores_keeps_rows_at_or_above_threshold():
    scores = pl.Series([0.9, 0.1, 0.5, 0.49, 0.7, 0.0])

    with patch("steps.gate_example.score_rows", return_value=scores):
        kept, n_ungated = apply_gate(ROWS, threshold=0.5)

    assert kept["id"].to_list() == ["1", "3", "5"]
    assert n_ungated == 0


def test_apply_gate_with_unusable_scores_keeps_those_rows_and_counts_them(caplog):
    scores = pl.Series([0.9, 0.1, float("nan"), None, float("-inf"), float("inf")])

    with (
        patch("steps.gate_example.score_rows", return_value=scores),
        caplog.at_level(logging.ERROR, logger="steps.gate_example"),
    ):
        kept, n_ungated = apply_gate(ROWS, threshold=0.5)

    assert kept["id"].to_list() == ["1", "3", "4", "5", "6"]  # only the low score is dropped
    assert n_ungated == 4
    assert "ANOMALY: 4 unusable scores" in caplog.text


def test_apply_gate_when_scoring_raises_keeps_every_row_loudly(caplog):
    with (
        patch("steps.gate_example.score_rows", side_effect=RuntimeError("model crashed")),
        caplog.at_level(logging.ERROR, logger="steps.gate_example"),
    ):
        kept, n_ungated = apply_gate(ROWS, threshold=0.5)

    assert kept.equals(ROWS)
    assert n_ungated == len(ROWS)
    assert "ANOMALY: gate failed" in caplog.text


def test_apply_gate_when_scores_do_not_match_rows_keeps_every_row():
    with patch("steps.gate_example.score_rows", return_value=pl.Series([0.9])):
        kept, n_ungated = apply_gate(ROWS, threshold=0.5)

    assert kept.equals(ROWS)
    assert n_ungated == len(ROWS)
