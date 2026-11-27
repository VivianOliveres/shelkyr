"""Sampling parameters for LLM calls that produce labels or decisions."""

# Empty on purpose: the project adds the model-ID prefixes whose API rejects `temperature`.
# Add, never replace: an older model that is still served still rejects the parameter.
TEMPERATURE_REJECTED_PREFIXES: tuple[str, ...] = ()


def model_rejects_temperature(model: str) -> bool:
    return model.startswith(TEMPERATURE_REJECTED_PREFIXES)


def sampling_kwargs(model: str) -> dict[str, float]:
    """`{"temperature": 0}`, or `{}` for a model that rejects the parameter.

    Spread into the request: `client.create(model=model, **sampling_kwargs(model), ...)`.
    """
    return {} if model_rejects_temperature(model) else {"temperature": 0}
