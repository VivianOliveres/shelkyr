from llm import params


def test_temperature_rejected_prefixes_ships_empty():
    assert params.TEMPERATURE_REJECTED_PREFIXES == ()


def test_sampling_kwargs_with_ordinary_model_sets_temperature_zero():
    assert params.sampling_kwargs("example-model-1") == {"temperature": 0}


def test_sampling_kwargs_with_rejecting_prefix_omits_temperature(monkeypatch):
    monkeypatch.setattr(params, "TEMPERATURE_REJECTED_PREFIXES", ("example-model-2",))

    assert params.sampling_kwargs("example-model-2-20250101") == {}


def test_sampling_kwargs_with_other_model_keeps_temperature_when_tuple_is_filled(monkeypatch):
    monkeypatch.setattr(params, "TEMPERATURE_REJECTED_PREFIXES", ("example-model-2",))

    assert params.sampling_kwargs("example-model-1") == {"temperature": 0}
