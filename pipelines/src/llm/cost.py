"""Estimated cost of paid model calls, logged to MLflow so an increase shows in the run history."""

import re

from utils.logging import get_logger

logger = get_logger(__name__)

# Empty on purpose: the project fills it, one entry per model ID it calls, as
# `"<model id>": (USD per million input tokens, USD per million output tokens)`.
PRICE_PER_MILLION_TOKENS_USD: dict[str, tuple[float, float]] = {}

_TOKENS_PER_PRICE_UNIT = 1_000_000


def estimate_inference_cost(
    n_calls: int, model: str, avg_input_tokens: float, avg_output_tokens: float
) -> float:
    """Estimated USD cost of `n_calls`; raises `KeyError` for a model with no price."""
    if n_calls < 0:
        raise ValueError(f"n_calls must be >= 0, got {n_calls}")
    if model not in PRICE_PER_MILLION_TOKENS_USD:
        # A default price would log a plausible number for a model nobody priced.
        raise KeyError(
            f"No price for model '{model}'. Add it to PRICE_PER_MILLION_TOKENS_USD in "
            "llm/cost.py (the only price table) before calling it."
        )
    input_price, output_price = PRICE_PER_MILLION_TOKENS_USD[model]
    tokens_cost = avg_input_tokens * input_price + avg_output_tokens * output_price
    return n_calls * tokens_cost / _TOKENS_PER_PRICE_UNIT


def log_inference_cost(  # noqa: PLR0913 - signature named by the ML rules
    n_calls: int, model: str, avg_input_tokens: float, avg_output_tokens: float, step_name: str
) -> float:
    """Log the estimated cost of a step to the active MLflow run and return it.

    Metrics `cost/<step_name>/estimated_usd` and `cost/<step_name>/n_calls`, param
    `cost/<step_name>/model`. An estimate from average token counts, not the invoice.
    """
    import mlflow

    cost = estimate_inference_cost(n_calls, model, avg_input_tokens, avg_output_tokens)
    key = f"cost/{re.sub(r'[^A-Za-z0-9_.-]', '_', step_name)}"
    mlflow.log_metrics({f"{key}/estimated_usd": cost, f"{key}/n_calls": float(n_calls)})
    mlflow.log_param(f"{key}/model", model)
    logger.info("[%s] estimated cost $%.4f (%d calls, model=%s)", step_name, cost, n_calls, model)
    return cost
