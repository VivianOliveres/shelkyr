import mlflow
import pytest

from llm import cost

MODEL = "example-model-1"


@pytest.fixture
def priced_model(monkeypatch):
    monkeypatch.setitem(cost.PRICE_PER_MILLION_TOKENS_USD, MODEL, (2.0, 10.0))


@pytest.fixture
def mlflow_run(tmp_path):
    # MLflow 3 refuses the plain-directory store; SQLite is its local backend.
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    with mlflow.start_run() as run:
        yield run


def test_price_table_ships_empty():
    assert cost.PRICE_PER_MILLION_TOKENS_USD == {}


def test_estimate_inference_cost_with_priced_model_multiplies_tokens_by_price(priced_model):
    estimate = cost.estimate_inference_cost(1000, MODEL, 1200, 150)

    assert estimate == pytest.approx(1000 * (1200 * 2.0 + 150 * 10.0) / 1_000_000)


def test_estimate_inference_cost_with_unknown_model_raises(priced_model):
    with pytest.raises(KeyError, match="No price for model 'other-model'"):
        cost.estimate_inference_cost(10, "other-model", 100, 10)


def test_estimate_inference_cost_with_negative_calls_raises(priced_model):
    with pytest.raises(ValueError, match="n_calls"):
        cost.estimate_inference_cost(-1, MODEL, 100, 10)


def test_log_inference_cost_logs_estimate_calls_and_model_to_mlflow(priced_model, mlflow_run):
    estimate = cost.log_inference_cost(1000, MODEL, 1200, 150, "label step")

    data = mlflow.get_run(mlflow_run.info.run_id).data
    assert estimate == pytest.approx(3.9)
    assert data.metrics == {
        "cost/label_step/estimated_usd": pytest.approx(3.9),
        "cost/label_step/n_calls": 1000.0,
    }
    assert data.params == {"cost/label_step/model": MODEL}


def test_log_inference_cost_with_unknown_model_logs_nothing(mlflow_run):
    with pytest.raises(KeyError):
        cost.log_inference_cost(10, "other-model", 100, 10, "step")

    assert mlflow.get_run(mlflow_run.info.run_id).data.metrics == {}
