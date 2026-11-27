import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from ml.evaluation import (
    bootstrap_ci,
    evaluate_classifier,
    evaluate_constant_baselines,
    expected_calibration_error,
    reliability_table,
    sweep_thresholds,
)


def worked_example() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """1,000 positives (800 found), 3,000 of 49,000 negatives (60 false positives)."""
    labels = np.array([True] * 1000 + [False] * 3000)
    scores = np.array([0.9] * 800 + [0.1] * 200 + [0.9] * 60 + [0.1] * 2940)
    weights = np.where(labels, 1.0, 49_000 / 3_000)
    return labels, scores, weights


def test_evaluate_classifier_unweighted_on_worked_example_gives_inflated_precision():
    labels, scores, _ = worked_example()

    metrics = evaluate_classifier(labels, scores, 0.5)

    assert metrics["precision"] == pytest.approx(800 / 860)
    assert round(metrics["precision"], 3) == 0.930
    assert metrics["recall"] == pytest.approx(0.8)
    assert metrics["predicted_positive_rate"] == pytest.approx(860 / 4000)


def test_evaluate_classifier_weighted_on_worked_example_gives_production_precision():
    labels, scores, weights = worked_example()

    metrics = evaluate_classifier(labels, scores, 0.5, sample_weight=weights)

    assert metrics["precision"] == pytest.approx(800 / (800 + 60 * 49 / 3))
    assert round(metrics["precision"], 3) == 0.449
    assert metrics["recall"] == pytest.approx(0.8)
    assert metrics["predicted_positive_rate"] == pytest.approx(1780 / 50_000)


def test_evaluate_classifier_supports_are_unweighted_row_counts():
    labels, scores, weights = worked_example()

    metrics = evaluate_classifier(labels, scores, 0.5, sample_weight=weights)

    assert (metrics["support_positive"], metrics["support_total"]) == (1000, 4000)


def test_evaluate_classifier_returns_only_plain_numbers():
    labels, scores, weights = worked_example()

    metrics = evaluate_classifier(labels, scores, 0.5, sample_weight=weights)

    assert all(type(value) in (int, float) for value in metrics.values())


def test_evaluate_classifier_score_equal_to_threshold_is_predicted_positive():
    metrics = evaluate_classifier([1, 0], [0.5, 0.4], 0.5)

    assert metrics["recall"] == 1.0


def test_evaluate_classifier_with_no_predicted_positive_returns_zero_precision():
    metrics = evaluate_classifier([1, 0], [0.1, 0.1], 0.5)

    assert (metrics["precision"], metrics["f1"]) == (0.0, 0.0)


def test_sweep_thresholds_covers_the_range_where_scores_fall():
    scores = np.linspace(0.02, 0.12, 1000)

    thresholds = sweep_thresholds(scores)

    assert len(thresholds) == 7
    assert thresholds == sorted(thresholds)
    assert 0.02 <= thresholds[0] < 0.03 and 0.11 < thresholds[-1] <= 0.12


def test_evaluate_constant_baselines_with_rare_positives_majority_finds_nothing():
    labels, _, weights = worked_example()

    baselines = evaluate_constant_baselines(labels, weights)

    assert baselines["baseline_majority_recall"] == 0.0
    assert baselines["baseline_majority_f1"] == 0.0
    assert baselines["baseline_always_positive_recall"] == 1.0
    assert baselines["baseline_always_positive_precision"] == pytest.approx(0.02)


def test_evaluate_constant_baselines_with_majority_positive_predicts_positive():
    baselines = evaluate_constant_baselines([1, 1, 1, 0])

    assert baselines["baseline_majority_precision"] == pytest.approx(0.75)
    assert baselines["baseline_majority_recall"] == 1.0


def _precision_at_half(y_true, y_scores, sample_weight=None) -> float:
    return evaluate_classifier(y_true, y_scores, 0.5, sample_weight)["precision"]


def test_bootstrap_ci_brackets_the_point_estimate():
    labels, scores, _ = worked_example()

    low, high = bootstrap_ci(_precision_at_half, labels, scores, n_resamples=200)

    assert low < 800 / 860 < high
    assert high - low < 0.05


def test_bootstrap_ci_passes_resampled_weights_to_the_metric():
    labels, scores, weights = worked_example()

    low, high = bootstrap_ci(
        _precision_at_half, labels, scores, sample_weight=weights, n_resamples=200
    )

    assert low < 0.449 < high


def test_bootstrap_ci_with_same_seed_is_reproducible():
    labels, scores, _ = worked_example()

    first = bootstrap_ci(_precision_at_half, labels, scores, n_resamples=50, seed=3)
    second = bootstrap_ci(_precision_at_half, labels, scores, n_resamples=50, seed=3)

    assert first == second


def test_bootstrap_ci_with_two_positives_never_draws_a_resample_without_positives():
    rng = np.random.default_rng(0)
    labels = np.array([1, 1] + [0] * 500)
    scores = np.concatenate([[0.9, 0.8], rng.uniform(0, 0.7, 500)])
    positives_seen = []

    def metric(y_true, y_scores):
        positives_seen.append(int(y_true.sum()))
        return average_precision_score(y_true, y_scores)

    bootstrap_ci(metric, labels, scores, n_resamples=100)

    assert set(positives_seen) == {2}


def test_bootstrap_ci_with_wider_confidence_gives_wider_interval():
    labels, scores, _ = worked_example()

    narrow = bootstrap_ci(_precision_at_half, labels, scores, n_resamples=200, confidence=0.5)
    wide = bootstrap_ci(_precision_at_half, labels, scores, n_resamples=200, confidence=0.99)

    assert wide[0] < narrow[0] and narrow[1] < wide[1]


def test_bootstrap_ci_with_empty_input_raises():
    with pytest.raises(ValueError, match="non-empty"):
        bootstrap_ci(_precision_at_half, [], [])


def test_expected_calibration_error_with_calibrated_probabilities_is_zero():
    labels = [1] * 8 + [0] * 2 + [1] * 2 + [0] * 8
    probabilities = [0.8] * 10 + [0.2] * 10

    assert expected_calibration_error(labels, probabilities) == pytest.approx(0.0)


def test_expected_calibration_error_with_overconfident_probabilities_is_the_gap():
    labels = [1] * 5 + [0] * 5
    probabilities = [0.9] * 10

    assert expected_calibration_error(labels, probabilities) == pytest.approx(0.4)


def test_expected_calibration_error_uses_sample_weight():
    labels = [1, 0]
    probabilities = [0.95, 0.95]

    error = expected_calibration_error(labels, probabilities, sample_weight=[1.0, 3.0])

    assert error == pytest.approx(0.95 - 0.25)


def test_reliability_table_puts_probability_one_in_the_last_bin():
    table = reliability_table([1, 1, 0], [1.0, 0.95, 0.05], n_bins=10)

    assert [(row["bin_low"], row["count"]) for row in table] == [(0.0, 1), (0.9, 2)]


def test_reliability_table_with_raw_scores_outside_unit_interval_raises():
    with pytest.raises(ValueError, match="not raw scores"):
        reliability_table([1, 0], [3.2, -1.0])
