"""Guards that abort a training or an evaluation before it produces a misleading result.

Training side: `sanity_check_dataloader` (before the loop), `assert_step100_loss_drop`
(after ~100 steps), `write_training_custom_ids` (beside the checkpoint).
Evaluation side: `assert_train_eval_disjoint`, `assert_base_rate_matches_production`,
`assert_score_separates_classes`, `assert_metric_consistency`,
`assert_comparison_operating_point`, in that order, before any number is reported.

Every guard raises `SanityCheckError`. Framework imports stay inside the functions so the
module is importable where torch or scikit-learn are not needed.
"""

import json
import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from utils.logging import get_logger

_logger = get_logger(__name__)

TRAINING_IDS_FILENAME = "training_custom_ids.json"
COMPARISON_MODES = ("pr_auc", "matched_recall", "matched_precision")

_SMOOTHING_WINDOW = 20
# Below this floor the absolute comparison is dominated by batch noise.
_MIN_INFORMATIVE_FLOOR = 0.20
_MIN_RELATIVE_DROP = 0.05
# A rate observed on fewer labels is too noisy to abort on.
_MIN_LABELS_FOR_RATE_CHECK = 50
_DECODED_PREVIEW_CHARS = 240


class SanityCheckError(AssertionError):
    """A precondition of a training or an evaluation failed: abort the run."""


@dataclass(frozen=True)
class SanityCheckReport:
    """What `sanity_check_dataloader` observed; `None` means the check did not run."""

    n_examples: int
    decoded: list[str] = field(default_factory=list)
    positive_rate_observed: float | None = None
    step0_loss_observed: float | None = None
    step0_loss_expected: float | None = None


# --------------------------------------------------------------------------- loss baselines


def binary_entropy(p: float) -> float:
    """H(p) in nats: the best unweighted loss of a model that ignores its input."""
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must be in [0, 1], got {p}")
    if p in (0.0, 1.0):
        return 0.0
    return -p * math.log(p) - (1 - p) * math.log(1 - p)


def _loss_kind(loss_fn: Any) -> str | None:
    """The loss class name when its baselines are modelled here, else None."""
    name = type(loss_fn).__name__
    if name not in ("BCEWithLogitsLoss", "BCELoss", "CrossEntropyLoss"):
        return None
    # The formulas below are per-example means; `sum` and `none` scale with the batch.
    if getattr(loss_fn, "reduction", "mean") != "mean":
        return None
    if name != "CrossEntropyLoss" and getattr(loss_fn, "weight", None) is not None:
        return None
    return name


def _weights(value: Any) -> list[float] | None:
    if value is None:
        return None
    flat = value.reshape(-1).tolist() if hasattr(value, "reshape") else value
    return [float(w) for w in (flat if isinstance(flat, list | tuple) else [flat])]


def random_init_expected_loss(loss_fn: Any, pos_rate: float, num_classes: int = 2) -> float | None:
    """Expected loss of an untrained model (logits near zero), or None if not modelled.

    `BCEWithLogitsLoss(pos_weight=w)`: `log(2) * (1 + (w - 1) * p)`. `CrossEntropyLoss`
    over K classes: `log(K)`, class weights included, because the `mean` reduction
    divides by the sum of the weights.
    """
    if not 0.0 <= pos_rate <= 1.0:
        raise ValueError(f"pos_rate must be in [0, 1], got {pos_rate}")
    kind = _loss_kind(loss_fn)
    if kind is None:
        return None
    if kind == "CrossEntropyLoss":
        return math.log(max(num_classes, 2))
    pos_weight = _weights(getattr(loss_fn, "pos_weight", None)) or [1.0]
    if len(pos_weight) != 1:
        return None
    return math.log(2.0) * (1.0 + (pos_weight[0] - 1.0) * pos_rate)


def marginal_prediction_floor(loss_fn: Any | None, pos_rate: float) -> float | None:
    """Best loss of a binary model that ignores its input, for THIS loss; None if unknown.

    A constant prediction q minimises the expected loss at the weighted prior
    `q* = w1*p / (w1*p + w0*(1-p))`:

    - unweighted (or `loss_fn=None`): `H(p)`;
    - `BCEWithLogitsLoss(pos_weight=w)`: `(w*p + 1 - p) * H(q*)` with `w0=1, w1=w`;
    - `CrossEntropyLoss(weight=[w0, w1])`: `H(q*)` (the `mean` reduction normalises).

    With a balancing weight (`w = (1-p)/p`) the floor equals the untrained loss, so
    "below the floor" means "below where the run started".
    """
    if loss_fn is None:
        return binary_entropy(pos_rate)
    kind = _loss_kind(loss_fn)
    if kind is None or getattr(loss_fn, "label_smoothing", 0.0):
        return None
    is_cross_entropy = kind == "CrossEntropyLoss"
    raw = getattr(loss_fn, "weight" if is_cross_entropy else "pos_weight", None)
    weights = _weights(raw) or [1.0, 1.0]
    if not is_cross_entropy:
        weights = [1.0, *weights]
    if len(weights) != 2:
        return None
    mass_neg, mass_pos = weights[0] * (1 - pos_rate), weights[1] * pos_rate
    total = mass_neg + mass_pos
    if total <= 0:
        return None
    entropy = binary_entropy(mass_pos / total)
    return entropy if is_cross_entropy else total * entropy


def assert_step100_loss_drop(  # noqa: PLR0913 - the signature the ML rules cite, plus `loss_fn`
    losses: Sequence[float],
    *,
    pos_rate: float,
    floor_multiplier: float = 1.0,
    min_step: int = 100,
    loss_fn: Any | None = None,
) -> None:
    """Abort when the smoothed loss has not gone below the marginal-prediction floor.

    Pass the training `loss_fn` whenever it carries `pos_weight` or class weights: the
    floor of a weighted loss is not `H(pos_rate)` (see `marginal_prediction_floor`), and
    comparing with `H` aborts healthy runs when the weight is above 1 and passes stuck
    ones when it is below. Without `loss_fn` the loss is assumed unweighted.

    When the floor is unknown (loss not modelled) or below 0.20 (heavy imbalance), the
    guard requires a 5% drop from the mean of the first 20 losses instead. A non-finite
    loss always aborts. Binary labels only.
    """
    if len(losses) < min_step:
        raise ValueError(f"assert_step100_loss_drop needs >= {min_step} losses, got {len(losses)}")
    smoothed = sum(losses[-_SMOOTHING_WINDOW:]) / len(losses[-_SMOOTHING_WINDOW:])
    # NaN compares False both ways and would otherwise pass every branch below.
    if not math.isfinite(smoothed):
        raise SanityCheckError(f"Loss is not finite after {len(losses)} steps ({smoothed}).")
    floor = marginal_prediction_floor(loss_fn, pos_rate)
    if floor is None or floor < _MIN_INFORMATIVE_FLOOR:
        early = sum(losses[:_SMOOTHING_WINDOW]) / len(losses[:_SMOOTHING_WINDOW])
        if smoothed > (1 - _MIN_RELATIVE_DROP) * early:
            raise SanityCheckError(
                f"Smoothed loss {smoothed:.4f} has not dropped {_MIN_RELATIVE_DROP:.0%} from "
                f"the first steps ({early:.4f}) after {len(losses)} steps: the model is not "
                "learning. Check the optimizer, the loss and the data wiring."
            )
        return
    if smoothed > floor_multiplier * floor:
        raise SanityCheckError(
            f"Smoothed loss {smoothed:.4f} is above the marginal-prediction floor "
            f"{floor_multiplier * floor:.4f} after {len(losses)} steps: a model that ignores "
            "its input does as well. Check the optimizer, the loss and the data wiring."
        )


# ------------------------------------------------------------------- sanity_check_dataloader


def _rows(values: Any) -> list[Any]:
    return [row.tolist() if hasattr(row, "tolist") else list(row) for row in values]


def _scalars(values: Any) -> list[float]:
    return [float(v.item() if hasattr(v, "item") else v) for v in values]


def _sample_examples(loader: Iterable[Mapping[str, Any]], n: int, label_key: str) -> dict[str, Any]:
    sample: dict[str, Any] = {"ids": [], "masks": [], "labels": [], "first_batch": None}
    for batch in loader:
        if sample["first_batch"] is None:
            sample["first_batch"] = batch
        sample["ids"].extend(_rows(batch["input_ids"]))
        sample["masks"].extend(_rows(batch["attention_mask"]))
        if batch.get(label_key) is not None:
            sample["labels"].extend(_scalars(batch[label_key]))
        if len(sample["ids"]) >= n:
            break
    if not sample["ids"]:
        raise SanityCheckError("The loader yielded no batch: empty dataset?")
    for key in ("ids", "masks", "labels"):
        sample[key] = sample[key][:n]
    return sample


def _check_example(tokenizer: Any, index: int, ids: list[int], mask: list[int]) -> None:
    if not ids or ids[0] != tokenizer.cls_token_id:
        raise SanityCheckError(
            f"Example {index}: the first token is not the classification token "
            f"(cls_token_id={tokenizer.cls_token_id}). The tokenizer call is not adding "
            "special tokens, so the classification head reads a content token."
        )
    if tokenizer.sep_token_id not in ids:
        raise SanityCheckError(
            f"Example {index}: no separator token (sep_token_id={tokenizer.sep_token_id})."
        )
    n_tokens = sum(1 for token in ids if token != tokenizer.pad_token_id)
    n_attended = sum(1 for value in mask if value != 0)
    if n_tokens != n_attended:
        raise SanityCheckError(
            f"Example {index}: attention_mask covers {n_attended} positions for {n_tokens} "
            "non-padding tokens. The model would attend to padding or ignore content."
        )


def _check_structure(tokenizer: Any, sample: dict[str, Any], log: logging.Logger) -> list[str]:
    special = {k: getattr(tokenizer, k, None) for k in ("cls_token_id", "sep_token_id")}
    special["pad_token_id"] = getattr(tokenizer, "pad_token_id", None)
    missing = [name for name, value in special.items() if value is None]
    if missing:
        raise SanityCheckError(f"The tokenizer defines no {', '.join(missing)}.")
    decoded = []
    for index, (ids, mask) in enumerate(zip(sample["ids"], sample["masks"], strict=True)):
        text = tokenizer.decode(ids, skip_special_tokens=False)
        decoded.append(text)
        # Printed BEFORE the checks: the decoded text is what a human reads to find the bug.
        log.info("Example %d: %s", index, text[:_DECODED_PREVIEW_CHARS])
        _check_example(tokenizer, index, ids, mask)
    return decoded


def _check_positive_rate(
    labels: list[float], expected: float, tolerance: float, log: logging.Logger
) -> float:
    observed = sum(1 for label in labels if label >= 0.5) / len(labels)
    deviation = abs(observed - expected) / max(expected, 1e-9)
    log.info("Observed positive rate %.4f, expected %.4f", observed, expected)
    if deviation <= tolerance:
        return observed
    message = (
        f"Observed positive rate {observed:.4f} is {deviation:.0%} away from the expected "
        f"{expected:.4f} (tolerance {tolerance:.0%}) on {len(labels)} labels: wrong label "
        "column or wrong split filter?"
    )
    if len(labels) >= _MIN_LABELS_FOR_RATE_CHECK:
        raise SanityCheckError(message)
    log.warning("%s Too few labels to abort on: raise `n` to enforce.", message)
    return observed


def _forward(model: Any, batch: Mapping[str, Any], label_key: str) -> Any:
    inputs = {k: v for k, v in batch.items() if k != label_key and v is not None}
    output = model(**inputs)
    return getattr(output, "logits", output)


def _check_step0_loss(
    model: Any, loss_fn: Any, batch: Mapping[str, Any], settings: dict[str, Any]
) -> tuple[float | None, float | None]:
    import torch

    labels = batch[settings["label_key"]]
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            logits = _forward(model, batch, settings["label_key"])
            observed = float(loss_fn(logits, labels).item())
    finally:
        model.train(was_training)
    # The rate of THIS batch: the expectation is for the examples the loss just saw.
    batch_rate = sum(1 for label in _scalars(labels) if label >= 0.5) / len(labels)
    num_classes = logits.shape[-1] if logits.dim() > 1 else 2
    expected = random_init_expected_loss(loss_fn, batch_rate, num_classes)
    if expected is None:
        settings["log"].warning(
            "Step-0 loss check skipped: %s is not modelled.", type(loss_fn).__name__
        )
        return observed, None
    ratio = observed / expected if expected > 0 else float("inf")
    tolerance = settings["tolerance"]
    if not 1 / tolerance <= ratio <= tolerance:
        raise SanityCheckError(
            f"Step-0 loss {observed:.4f} is {ratio:.2f}x the untrained expectation "
            f"{expected:.4f} (allowed {1 / tolerance:.2f}x to {tolerance:.2f}x). Check the "
            "loss configuration: pos_weight, class weights, logits versus probabilities."
        )
    return observed, expected


def sanity_check_dataloader(  # noqa: PLR0913 - every option is keyword-only
    loader: Iterable[Mapping[str, Any]],
    tokenizer: Any,
    *,
    n: int = 5,
    model: Any | None = None,
    loss_fn: Any | None = None,
    expected_pos_rate: float | None = None,
    label_key: str = "labels",
    pos_rate_tolerance: float = 0.20,
    step0_loss_tolerance: float = 1.5,
    logger: logging.Logger | None = None,
) -> SanityCheckReport:
    """Decode and check the first `n` examples of a text-encoder loader before training.

    Hard checks: classification token first, separator present, attention mask equal to
    the non-padding tokens. Soft checks, run only when their inputs are given: observed
    positive rate within `pos_rate_tolerance` of `expected_pos_rate` (aborts from 50
    labels, warns below); loss of the untrained `model` on the first batch within
    `step0_loss_tolerance` times `random_init_expected_loss`.

    Batches are mappings with `input_ids`, `attention_mask` and `label_key`.
    """
    log = logger or _logger
    sample = _sample_examples(loader, n, label_key)
    decoded = _check_structure(tokenizer, sample, log)
    observed_rate = None
    if sample["labels"] and expected_pos_rate is not None:
        observed_rate = _check_positive_rate(
            sample["labels"], expected_pos_rate, pos_rate_tolerance, log
        )
    step0: tuple[float | None, float | None] = (None, None)
    if model is not None and loss_fn is not None:
        settings = {"label_key": label_key, "tolerance": step0_loss_tolerance, "log": log}
        step0 = _check_step0_loss(model, loss_fn, sample["first_batch"], settings)
    log.info("Input sanity check passed on %d examples.", len(decoded))
    return SanityCheckReport(len(decoded), decoded, observed_rate, step0[0], step0[1])


# ------------------------------------------------------------------------ train/eval ids


def write_training_custom_ids(model_dir: str | Path, custom_ids: Iterable[str | int]) -> Path:
    """Save the ids of the train items beside a checkpoint, sorted and unique."""
    path = Path(model_dir) / TRAINING_IDS_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = sorted({str(custom_id) for custom_id in custom_ids})
    path.write_text(json.dumps({"n": len(ids), "ids": ids}))
    return path


def load_training_custom_ids(model_dir: str | Path) -> list[str]:
    """Read the ids saved by `write_training_custom_ids`; a missing file is an error."""
    path = Path(model_dir) / TRAINING_IDS_FILENAME
    if not path.exists():
        raise SanityCheckError(
            f"No {TRAINING_IDS_FILENAME} in {model_dir}: the checkpoint cannot be evaluated "
            "until its train ids are known. Rebuild the file from the train set logged by "
            "the training run and write it with write_training_custom_ids()."
        )
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict) or "ids" not in payload:
        raise SanityCheckError(f"{path} is malformed: expected an object with an 'ids' list.")
    return [str(custom_id) for custom_id in payload["ids"]]


def assert_train_eval_disjoint(
    *,
    model_dir: str | Path,
    eval_custom_ids: Iterable[str | int],
    eval_name: str,
    logger: logging.Logger | None = None,
) -> None:
    """Abort when an item the model was trained on is in the set about to be scored."""
    train_ids = set(load_training_custom_ids(model_dir))
    eval_ids = {str(custom_id) for custom_id in eval_custom_ids}
    if not eval_ids:
        raise SanityCheckError(f"[{eval_name}] eval_custom_ids is empty: nothing to check.")
    overlap = train_ids & eval_ids
    if overlap:
        raise SanityCheckError(
            f"[{eval_name}] train/eval contamination: {len(overlap)} of {len(eval_ids)} eval "
            f"ids are in the train set ({len(train_ids)} ids). First 5: {sorted(overlap)[:5]}. "
            "Remove them from the scored set or retrain without them."
        )
    (logger or _logger).info(
        "[%s] overlap 0 of %d eval ids (%d train ids).", eval_name, len(eval_ids), len(train_ids)
    )


# ----------------------------------------------------------------------- result validity


def assert_score_separates_classes(
    score: Any, y_true: Any, *, min_auc: float = 0.55, name: str = "score"
) -> None:
    """Abort when `score` does not rank positives above negatives.

    Requires `mean(score | positive) > mean(score | negative)` and ROC-AUC >= `min_auc`.
    A score that fails is inverted or mis-derived, and any ranking metric on it is noise.
    """
    import numpy as np
    from sklearn.metrics import roc_auc_score

    scores = np.asarray(score, dtype=float).ravel()
    labels = np.asarray(y_true).astype(int).ravel()
    if scores.shape != labels.shape:
        raise SanityCheckError(f"[{name}] {scores.size} scores for {labels.size} labels.")
    if np.isnan(scores).any():
        raise SanityCheckError(f"[{name}] {int(np.isnan(scores).sum())} NaN scores.")
    n_pos, n_neg = int((labels == 1).sum()), int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise SanityCheckError(f"[{name}] both classes are needed: n_pos={n_pos}, n_neg={n_neg}.")
    mean_pos, mean_neg = float(scores[labels == 1].mean()), float(scores[labels == 0].mean())
    auc = float(roc_auc_score(labels, scores))
    if mean_pos <= mean_neg or auc < min_auc:
        raise SanityCheckError(
            f"[{name}] the score does not separate the classes: mean on positives "
            f"{mean_pos:.4f}, on negatives {mean_neg:.4f}, ROC-AUC {auc:.4f} (minimum "
            f"{min_auc}), n_pos={n_pos}, n_neg={n_neg}. Check how the score is derived: an "
            "inversion, or a transform applied to part of the rows."
        )


def assert_metric_consistency(  # noqa: PLR0913 - all keyword-only
    *,
    native_precision: float,
    kappa: float,
    pr_auc: float,
    base_rate: float,
    name: str = "model",
    strict: bool = True,
) -> None:
    """Abort on a set of headline metrics that no working model can produce.

    `native_precision` is the precision at the model's own decision rule. Each
    contradiction points at the score or the threshold, not at the model.
    """
    contradictions = []
    if native_precision >= 0.60 and kappa <= 0:
        contradictions.append(
            f"precision {native_precision:.4f} with kappa {kappa:.4f}: decisions mostly "
            "right cannot agree with the gold at or below chance"
        )
    if pr_auc <= base_rate and native_precision >= 0.60:
        contradictions.append(
            f"PR-AUC {pr_auc:.4f} at or below the base rate {base_rate:.4f} with precision "
            f"{native_precision:.4f}: the decision works and the score does not rank"
        )
    if kappa < 0 and native_precision > 0.5:
        contradictions.append(
            f"negative kappa {kappa:.4f} with precision {native_precision:.4f}: the "
            "threshold used for kappa is misplaced"
        )
    if not contradictions:
        return
    message = f"[{name}] contradictory metrics: " + "; ".join(contradictions) + "."
    if strict:
        raise SanityCheckError(message)
    _logger.warning("ANOMALY: %s", message)


def assert_comparison_operating_point(
    per_model_threshold: Mapping[str, float] | None,
    *,
    compared_via: str,
    name: str = "comparison",
) -> None:
    """Abort when models are compared at one shared fixed threshold.

    Scores of different models are on different scales, so one threshold is a different
    operating point for each. Compare through `pr_auc`, or at `matched_recall` /
    `matched_precision`, where each model has its own threshold.
    """
    if compared_via not in COMPARISON_MODES:
        raise SanityCheckError(
            f"[{name}] compared_via={compared_via!r} is not a valid comparison. "
            f"Allowed: {list(COMPARISON_MODES)}."
        )
    if compared_via == "pr_auc":
        return
    if per_model_threshold is None or len(per_model_threshold) < 2:
        raise SanityCheckError(
            f"[{name}] {compared_via} needs the threshold of at least 2 models, got "
            f"{per_model_threshold!r}."
        )
    distinct = {round(float(threshold), 6) for threshold in per_model_threshold.values()}
    if len(distinct) == 1:
        raise SanityCheckError(
            f"[{name}] every model uses the same threshold {distinct.pop()}: that is a shared "
            f"fixed threshold, not {compared_via}."
        )


def assert_base_rate_matches_production(  # noqa: PLR0913 - the signature the ML rules cite
    y_true: Any,
    sample_weight: Any | None = None,
    *,
    expected_base_rate: float,
    name: str,
    tol: float = 0.25,
) -> None:
    """Abort when the weighted positive rate of the scored set is not the production one.

    Pass the SAME `sample_weight` the metrics will use. `tol` is relative. A set richer
    in positives than production, scored without its correcting weights, fails here.
    """
    import numpy as np

    labels = np.asarray(y_true).astype(float).ravel()
    weights = None if sample_weight is None else np.asarray(sample_weight, dtype=float).ravel()
    if labels.size == 0 or (weights is not None and weights.shape != labels.shape):
        raise SanityCheckError(f"[{name}] empty labels, or weights of a different length.")
    effective = float(np.average(labels, weights=weights))
    gap = abs(effective - expected_base_rate) / max(expected_base_rate, 1e-9)
    if gap > tol:
        raise SanityCheckError(
            f"[{name}] weighted positive rate {effective:.3%} is {gap:.0%} away from the "
            f"production rate {expected_base_rate:.3%} (tolerance {tol:.0%}). If negatives "
            "were subsampled with probability k, each needs sample_weight 1/k, here and in "
            "every metric."
        )
