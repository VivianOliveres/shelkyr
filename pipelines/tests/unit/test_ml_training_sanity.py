"""Each guard passes on clean input and aborts on a planted bug."""

import logging
import math

import numpy as np
import pytest
import torch

from ml.training_sanity import (
    SanityCheckError,
    assert_base_rate_matches_production,
    assert_comparison_operating_point,
    assert_metric_consistency,
    assert_score_separates_classes,
    assert_step100_loss_drop,
    assert_train_eval_disjoint,
    binary_entropy,
    load_training_custom_ids,
    marginal_prediction_floor,
    random_init_expected_loss,
    sanity_check_dataloader,
    write_training_custom_ids,
)

CLS, SEP, PAD = 1, 2, 0


class FakeTokenizer:
    cls_token_id, sep_token_id, pad_token_id = CLS, SEP, PAD

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(str(token) for token in ids)


class FakeModel(torch.nn.Module):
    """One logit per example, equal to `bias`: 0 imitates an untrained model."""

    def __init__(self, bias: float = 0.0):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor(bias))

    def forward(self, input_ids, attention_mask):
        return self.bias.expand(input_ids.shape[0])


def make_loader(rows=None, labels=None, n_batches=1):
    rows = rows or [[CLS, 7, 8, SEP, PAD], [CLS, 9, SEP, PAD, PAD]]
    labels = labels or [1.0, 0.0]
    ids = torch.tensor(rows)
    batch = {
        "input_ids": ids,
        "attention_mask": (ids != PAD).long(),
        "labels": torch.tensor(labels),
    }
    return [batch] * n_batches


def linear_losses(start: float, end: float, steps: int = 120) -> list[float]:
    return [float(value) for value in np.linspace(start, end, steps)]


# ------------------------------------------------------------------ sanity_check_dataloader


def test_sanity_check_dataloader_with_clean_batches_returns_decoded_examples():
    report = sanity_check_dataloader(make_loader(), FakeTokenizer())

    assert report.n_examples == 2
    assert report.decoded[0] == "1 7 8 2 0"


def test_sanity_check_dataloader_with_tokenizer_without_special_tokens_aborts():
    loader = make_loader(rows=[[7, 8, 9, PAD, PAD], [9, 7, 8, 9, PAD]])

    with pytest.raises(SanityCheckError, match="classification token"):
        sanity_check_dataloader(loader, FakeTokenizer())


def test_sanity_check_dataloader_without_separator_aborts():
    loader = make_loader(rows=[[CLS, 7, 8, PAD, PAD]], labels=[1.0])

    with pytest.raises(SanityCheckError, match="separator"):
        sanity_check_dataloader(loader, FakeTokenizer())


def test_sanity_check_dataloader_with_mask_off_by_one_aborts():
    loader = make_loader()
    loader[0]["attention_mask"][0, 3] = 0

    with pytest.raises(SanityCheckError, match="attention_mask"):
        sanity_check_dataloader(loader, FakeTokenizer())


def test_sanity_check_dataloader_with_tokenizer_lacking_pad_id_aborts():
    tokenizer = FakeTokenizer()
    tokenizer.pad_token_id = None

    with pytest.raises(SanityCheckError, match="pad_token_id"):
        sanity_check_dataloader(make_loader(), tokenizer)


def test_sanity_check_dataloader_with_empty_loader_aborts():
    with pytest.raises(SanityCheckError, match="no batch"):
        sanity_check_dataloader([], FakeTokenizer())


def test_sanity_check_dataloader_reads_only_n_examples():
    report = sanity_check_dataloader(make_loader(n_batches=10), FakeTokenizer(), n=3)

    assert report.n_examples == 3


def test_sanity_check_dataloader_with_expected_positive_rate_passes():
    loader = make_loader(n_batches=30)

    report = sanity_check_dataloader(loader, FakeTokenizer(), n=60, expected_pos_rate=0.5)

    assert report.positive_rate_observed == 0.5


def test_sanity_check_dataloader_with_wrong_label_column_aborts():
    loader = make_loader(labels=[1.0, 1.0], n_batches=30)

    with pytest.raises(SanityCheckError, match="positive rate"):
        sanity_check_dataloader(loader, FakeTokenizer(), n=60, expected_pos_rate=0.5)


def test_sanity_check_dataloader_with_wrong_rate_on_few_labels_only_warns():
    records = []
    log = logging.getLogger("test_few_labels")
    handler = logging.Handler()
    handler.emit = records.append
    log.addHandler(handler)

    sanity_check_dataloader(
        make_loader(labels=[1.0, 1.0]), FakeTokenizer(), expected_pos_rate=0.5, logger=log
    )

    assert any(record.levelno == logging.WARNING for record in records)


def test_sanity_check_dataloader_with_untrained_model_passes_step0_loss():
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(3.0))

    report = sanity_check_dataloader(
        make_loader(), FakeTokenizer(), model=FakeModel(), loss_fn=loss_fn
    )

    assert report.step0_loss_observed == pytest.approx(math.log(2) * 2.0)
    assert report.step0_loss_expected == pytest.approx(math.log(2) * 2.0)


def test_sanity_check_dataloader_with_saturated_logits_aborts_on_step0_loss():
    with pytest.raises(SanityCheckError, match="Step-0 loss"):
        sanity_check_dataloader(
            make_loader(),
            FakeTokenizer(),
            model=FakeModel(bias=8.0),
            loss_fn=torch.nn.BCEWithLogitsLoss(),
        )


def test_sanity_check_dataloader_restores_training_mode():
    model = FakeModel()
    model.train()

    sanity_check_dataloader(
        make_loader(), FakeTokenizer(), model=model, loss_fn=torch.nn.BCEWithLogitsLoss()
    )

    assert model.training


def test_sanity_check_dataloader_with_unmodelled_loss_skips_step0_check():
    report = sanity_check_dataloader(
        make_loader(), FakeTokenizer(), model=FakeModel(bias=8.0), loss_fn=torch.nn.MSELoss()
    )

    assert report.step0_loss_expected is None


# ------------------------------------------------------------------------- loss baselines


def test_random_init_expected_loss_without_weight_is_log2():
    assert random_init_expected_loss(torch.nn.BCEWithLogitsLoss(), 0.1) == pytest.approx(
        math.log(2)
    )


@pytest.mark.parametrize(("pos_rate", "weight"), [(0.2, 4.0), (0.05, 19.0), (0.5, 0.25)])
def test_random_init_expected_loss_with_pos_weight_matches_torch(pos_rate, weight):
    labels = (torch.arange(1000) < 1000 * pos_rate).float()
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight))

    expected = random_init_expected_loss(loss_fn, pos_rate)

    assert expected == pytest.approx(loss_fn(torch.zeros(1000), labels).item(), rel=1e-5)


def test_random_init_expected_loss_with_weighted_cross_entropy_is_log_k():
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, 5.0, 2.0]))
    labels = torch.tensor([0, 1, 2, 1, 1, 0])

    expected = random_init_expected_loss(loss_fn, 0.5, num_classes=3)

    assert expected == pytest.approx(loss_fn(torch.zeros(6, 3), labels).item(), rel=1e-5)


def test_random_init_expected_loss_with_sum_reduction_returns_none():
    assert random_init_expected_loss(torch.nn.BCEWithLogitsLoss(reduction="sum"), 0.5) is None


def test_binary_entropy_outside_unit_interval_raises():
    with pytest.raises(ValueError, match="p must be in"):
        binary_entropy(1.2)


def _best_constant_loss(loss_fn, labels: torch.Tensor, two_logits: bool) -> float:
    """Minimum over a grid of the loss of a model that outputs the same logit for every row."""
    best = math.inf
    for logit in torch.linspace(-6, 6, 2401):
        constant = logit.expand(len(labels))
        if two_logits:
            constant = torch.stack([torch.zeros(len(labels)), constant], dim=1)
        best = min(best, loss_fn(constant, labels).item())
    return best


@pytest.mark.parametrize(("pos_rate", "weight"), [(0.2, 4.0), (0.05, 19.0), (0.5, 0.25), (0.3, 1)])
def test_marginal_prediction_floor_with_pos_weight_matches_best_constant_model(pos_rate, weight):
    labels = (torch.arange(2000) < 2000 * pos_rate).float()
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(weight)))

    floor = marginal_prediction_floor(loss_fn, pos_rate)

    assert floor == pytest.approx(_best_constant_loss(loss_fn, labels, False), abs=1e-4)


@pytest.mark.parametrize(("pos_rate", "weight"), [(0.2, 4.0), (0.5, 0.25)])
def test_marginal_prediction_floor_with_class_weights_matches_best_constant_model(pos_rate, weight):
    labels = (torch.arange(2000) < 2000 * pos_rate).long()
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, weight]))

    floor = marginal_prediction_floor(loss_fn, pos_rate)

    assert floor == pytest.approx(_best_constant_loss(loss_fn, labels, True), abs=1e-4)


def test_marginal_prediction_floor_without_loss_is_binary_entropy():
    assert marginal_prediction_floor(None, 0.3) == pytest.approx(binary_entropy(0.3))


def test_marginal_prediction_floor_with_unmodelled_loss_returns_none():
    assert marginal_prediction_floor(torch.nn.MSELoss(), 0.3) is None


# --------------------------------------------------------------- assert_step100_loss_drop


def test_assert_step100_loss_drop_with_learning_curve_passes():
    assert_step100_loss_drop(linear_losses(0.69, 0.30), pos_rate=0.3)


def test_assert_step100_loss_drop_with_flat_curve_aborts():
    with pytest.raises(SanityCheckError, match="marginal-prediction floor"):
        assert_step100_loss_drop([0.70] * 120, pos_rate=0.5)


def test_assert_step100_loss_drop_with_too_few_losses_raises_value_error():
    with pytest.raises(ValueError, match=">= 100"):
        assert_step100_loss_drop([0.5] * 99, pos_rate=0.5)


def test_assert_step100_loss_drop_with_nan_loss_aborts():
    with pytest.raises(SanityCheckError, match="not finite"):
        assert_step100_loss_drop([0.7] * 119 + [math.nan], pos_rate=0.5)


def test_assert_step100_loss_drop_under_heavy_imbalance_with_dropping_loss_passes():
    assert_step100_loss_drop(linear_losses(0.70, 0.40), pos_rate=0.01)


def test_assert_step100_loss_drop_under_heavy_imbalance_with_flat_loss_aborts():
    with pytest.raises(SanityCheckError, match="has not dropped"):
        assert_step100_loss_drop([0.70] * 120, pos_rate=0.01)


def test_assert_step100_loss_drop_with_pos_weight_accepts_loss_between_entropy_and_floor():
    # Floor of this loss is 1.109 while H(0.2) is 0.500: 0.90 is a model that learns.
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(4.0))

    assert_step100_loss_drop(linear_losses(1.11, 0.90), pos_rate=0.2, loss_fn=loss_fn)


def test_assert_step100_loss_drop_with_pos_weight_but_no_loss_fn_aborts_a_healthy_run():
    """The limitation the `loss_fn` argument removes: H(p) is not the floor of a weighted loss."""
    with pytest.raises(SanityCheckError):
        assert_step100_loss_drop(linear_losses(1.11, 0.90), pos_rate=0.2)


def test_assert_step100_loss_drop_with_pos_weight_stuck_at_floor_aborts():
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(4.0))

    with pytest.raises(SanityCheckError, match="marginal-prediction floor"):
        assert_step100_loss_drop([1.12] * 120, pos_rate=0.2, loss_fn=loss_fn)


def test_assert_step100_loss_drop_with_weight_below_one_stuck_at_floor_aborts():
    # Floor 0.313 is BELOW H(0.5) = 0.693: comparing with H would pass this stuck run.
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(0.25))

    with pytest.raises(SanityCheckError, match="marginal-prediction floor"):
        assert_step100_loss_drop([0.32] * 120, pos_rate=0.5, loss_fn=loss_fn)


def test_assert_step100_loss_drop_with_unmodelled_loss_uses_relative_drop():
    with pytest.raises(SanityCheckError, match="has not dropped"):
        assert_step100_loss_drop([0.10] * 120, pos_rate=0.5, loss_fn=torch.nn.MSELoss())


# ------------------------------------------------------------------------- train/eval ids


def test_write_training_custom_ids_twice_gives_identical_sorted_unique_file(tmp_path):
    first = write_training_custom_ids(tmp_path, ["b", "a", "b"]).read_text()
    second = write_training_custom_ids(tmp_path, ["a", "b"]).read_text()

    assert first == second
    assert load_training_custom_ids(tmp_path) == ["a", "b"]


def test_load_training_custom_ids_without_file_aborts(tmp_path):
    with pytest.raises(SanityCheckError, match="training_custom_ids.json"):
        load_training_custom_ids(tmp_path)


def test_load_training_custom_ids_with_malformed_file_aborts(tmp_path):
    (tmp_path / "training_custom_ids.json").write_text('["a", "b"]')

    with pytest.raises(SanityCheckError, match="malformed"):
        load_training_custom_ids(tmp_path)


def test_assert_train_eval_disjoint_with_disjoint_ids_passes(tmp_path):
    write_training_custom_ids(tmp_path, ["a", "b"])

    assert_train_eval_disjoint(model_dir=tmp_path, eval_custom_ids=["c", "d"], eval_name="eval")


def test_assert_train_eval_disjoint_with_overlapping_ids_aborts(tmp_path):
    write_training_custom_ids(tmp_path, ["a", "b", "c"])

    with pytest.raises(SanityCheckError, match=r"2 of 3 eval ids.*\['b', 'c'\]"):
        assert_train_eval_disjoint(
            model_dir=tmp_path, eval_custom_ids=["b", "c", "d"], eval_name="eval"
        )


def test_assert_train_eval_disjoint_with_empty_eval_ids_aborts(tmp_path):
    write_training_custom_ids(tmp_path, ["a"])

    with pytest.raises(SanityCheckError, match="empty"):
        assert_train_eval_disjoint(model_dir=tmp_path, eval_custom_ids=[], eval_name="eval")


# ------------------------------------------------------------------------ result validity


def _separated_scores() -> tuple[np.ndarray, np.ndarray]:
    labels = np.array([1] * 50 + [0] * 150)
    scores = np.concatenate([np.linspace(0.5, 0.9, 50), np.linspace(0.1, 0.6, 150)])
    return scores, labels


def test_assert_score_separates_classes_with_good_score_passes():
    scores, labels = _separated_scores()

    assert_score_separates_classes(scores, labels.astype(bool))


def test_assert_score_separates_classes_with_inverted_score_aborts():
    scores, labels = _separated_scores()

    with pytest.raises(SanityCheckError, match="does not separate"):
        assert_score_separates_classes(1 - scores, labels)


def test_assert_score_separates_classes_with_auc_below_minimum_aborts():
    scores, labels = _separated_scores()

    with pytest.raises(SanityCheckError, match="does not separate"):
        assert_score_separates_classes(scores, labels, min_auc=0.999)


def test_assert_score_separates_classes_with_nan_score_aborts():
    scores, labels = _separated_scores()
    scores[3] = np.nan

    with pytest.raises(SanityCheckError, match="NaN"):
        assert_score_separates_classes(scores, labels)


def test_assert_score_separates_classes_with_one_class_aborts():
    with pytest.raises(SanityCheckError, match="both classes"):
        assert_score_separates_classes([0.1, 0.9], [1, 1])


def test_assert_score_separates_classes_with_length_mismatch_aborts():
    with pytest.raises(SanityCheckError, match="2 scores for 3 labels"):
        assert_score_separates_classes([0.1, 0.9], [0, 1, 1])


def test_assert_metric_consistency_with_coherent_metrics_passes():
    assert_metric_consistency(native_precision=0.8, kappa=0.6, pr_auc=0.7, base_rate=0.05)


@pytest.mark.parametrize(
    ("metrics", "message"),
    [
        ({"native_precision": 0.8, "kappa": 0.0, "pr_auc": 0.7}, "at or below chance"),
        ({"native_precision": 0.8, "kappa": 0.6, "pr_auc": 0.04}, "does not rank"),
        ({"native_precision": 0.55, "kappa": -0.1, "pr_auc": 0.7}, "misplaced"),
    ],
)
def test_assert_metric_consistency_with_contradictory_metrics_aborts(metrics, message):
    with pytest.raises(SanityCheckError, match=message):
        assert_metric_consistency(**metrics, base_rate=0.05)


def test_assert_metric_consistency_not_strict_does_not_raise():
    assert_metric_consistency(
        native_precision=0.8, kappa=-0.2, pr_auc=0.7, base_rate=0.05, strict=False
    )


def test_assert_comparison_operating_point_with_pr_auc_passes():
    assert_comparison_operating_point(None, compared_via="pr_auc")


def test_assert_comparison_operating_point_with_matched_thresholds_passes():
    assert_comparison_operating_point({"a": 0.31, "b": 0.62}, compared_via="matched_recall")


def test_assert_comparison_operating_point_with_shared_threshold_aborts():
    with pytest.raises(SanityCheckError, match="same threshold"):
        assert_comparison_operating_point({"a": 0.5, "b": 0.5}, compared_via="matched_recall")


def test_assert_comparison_operating_point_with_fixed_threshold_mode_aborts():
    with pytest.raises(SanityCheckError, match="not a valid comparison"):
        assert_comparison_operating_point({"a": 0.3, "b": 0.6}, compared_via="threshold_0.5")


def test_assert_comparison_operating_point_with_single_model_aborts():
    with pytest.raises(SanityCheckError, match="at least 2 models"):
        assert_comparison_operating_point({"a": 0.3}, compared_via="matched_precision")


def _subsampled_set() -> tuple[np.ndarray, np.ndarray]:
    """1,000 positives and 3,000 of 49,000 negatives: production is 2% positive."""
    labels = np.array([True] * 1000 + [False] * 3000)
    weights = np.where(labels, 1.0, 49_000 / 3_000)
    return labels, weights


def test_assert_base_rate_matches_production_with_correcting_weights_passes():
    labels, weights = _subsampled_set()

    assert_base_rate_matches_production(labels, weights, expected_base_rate=0.02, name="eval")


def test_assert_base_rate_matches_production_with_missing_weight_aborts():
    labels, _ = _subsampled_set()

    with pytest.raises(SanityCheckError, match="weighted positive rate 25.000%"):
        assert_base_rate_matches_production(labels, expected_base_rate=0.02, name="eval")


def test_assert_base_rate_matches_production_with_uniform_weight_aborts():
    labels, _ = _subsampled_set()

    with pytest.raises(SanityCheckError, match="sample_weight 1/k"):
        assert_base_rate_matches_production(
            labels, np.ones(len(labels)), expected_base_rate=0.02, name="eval"
        )


def test_assert_base_rate_matches_production_within_relative_tolerance_passes():
    labels = np.array([1] * 24 + [0] * 976)

    assert_base_rate_matches_production(labels, expected_base_rate=0.02, name="eval")


def test_assert_base_rate_matches_production_with_weights_of_other_length_aborts():
    with pytest.raises(SanityCheckError, match="different length"):
        assert_base_rate_matches_production([1, 0], [1.0], expected_base_rate=0.5, name="eval")
