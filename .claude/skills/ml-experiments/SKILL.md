---
name: ml-experiments
description: Rules for any code that trains, fine-tunes, evaluates or benchmarks a model, or reports a model metric - splits, eval-set discipline, validity guards, what to report. Load before writing or reviewing such code.
---

# ML experiments

Stack: scikit-learn, PyTorch, HuggingFace, MLflow, Polars. The guards and helpers named below are shipped
in `pipelines/src/ml/` (`training_sanity.py`, `evaluation.py`, `reproducibility.py`). A
guard aborts the run with `SanityCheckError`. Call them; never re-implement or skip one.

Labelling with an LLM, annotators and served models are in the `llm-inference` skill.
Replay integrity and the detection and root-cause metrics are in `rca-evaluation`: it
comes first wherever the two meet, and this skill covers what it does not.

**In Shelkyr an "item" is an incident or a time window of one day, and the unit that must
not sit on two sides of a split is the day.** A detector trained without labels still has
three sets: the days it is fitted on, the days its threshold is chosen on, and the days it
is scored on once.

| word | meaning |
|---|---|
| train set | fits the model |
| tuning set | every design decision: threshold, architecture, hyperparameter, epoch, seed |
| eval set | locked until the design is frozen, then scored once for the reported number |
| positive rate | share of truly positive items in a set, from its labels; production's is the `base_rate` |
| predicted positive rate | share of items the model predicts positive; it needs no labels |

Only these three set names are used (library names such as `train_test_split` keep theirs).

## Data

**1. Split by time by default.** Rows collected over time are related to their neighbours:
a random row split puts the future in the train set and the metrics come out better than
production will be. Split by date, with explicit tuning and eval dates: whole days, taken
from the one assignment `rca-evaluation` rule 5 names. With no time
dimension, split by the entity that must not sit on both sides (user, document, account)
with `GroupShuffleSplit` / `GroupKFold`. A random row split needs a written reason why rows
are independent. Preprocessing (scalers, vectorizers, encoders, feature selection) is fitted
on the train set only, inside a `Pipeline`.

**2. The eval set is scored once.** Every choice made because it scored best on a set fits
that set's quirks. Decisions use the tuning set, or cross-validation folds cut inside the
train set. Before reporting, check in MLflow that the eval set served no decision in an
earlier run of the series; if it did, it is a tuning set from then on: log
`eval_set_contaminated=True` and reserve a new one.

**3. Train and eval items are disjoint.** For any model the project trained: the training
script calls `write_training_custom_ids(model_dir, ids)` (the tuning ids too when they drive
epoch selection) and the evaluation calls `assert_train_eval_disjoint` before any metric.
`custom_id` is the natural key of the labelled item (`f"{left}|{right}"` for a pair).
Near-duplicates (reposts, templated text) must share an id, or the guard passes on a leak.

**4. Every feature exists at prediction time.** A feature computed from data that arrives
after the moment of prediction (a later status, an aggregate over the full period, the
label's own source column) leaks the answer. This is distinct from split leakage: name, for
each feature, when its value becomes available.

**5. A label derived by code logs the hash of its function**
(`hashlib.sha256(inspect.getsource(derive_label).encode())`, as an MLflow param) and is
recomputed from raw columns at training time: when the function changes, stored labels
follow the old definition and runs silently stop being comparable.

## Training

**6. Seeds are set and logged**: `set_seeds(seed)` before any data loading or model
initialisation. A cheap run (scikit-learn, a small fine-tune) uses at least three seeds and
reports mean and spread: a gain smaller than the spread is not a result. An expensive run
uses one seed (42) and says so. Picking the best seed is a design decision (rule 2).

**7. Check the model inputs before training** a NEW script: a wrong input (missing special
tokens, wrong label column, a mask off by one) does not crash, the model trains for hours
and learns nothing. Call `sanity_check_dataloader` at the start of `main()` and READ the
decoded examples it prints; call `assert_step100_loss_drop` once after about 100 batches,
passing the loss function when it is weighted. For a non-text input, check the equivalent:
shape, dtype, value range, no all-zero example. A model already in production keeps its
input format until a coordinated retrain.

**8. Model versions are pinned.** A hosted model by explicit id, never a `latest` alias; a
hub model by `revision=<commit sha>`; checkpoints under versioned paths, never overwritten.
Every prediction row stores the model version (for an API, the `model` field echoed in the
response).

**9. Every run is logged to MLflow**, with what makes it reproducible:
`log_run_provenance` (git SHA, dirty flag, lockfile hash, dataset version or hash), all
hyperparameters, the sizes and date ranges of the three sets, the seed, every metric, the
threshold sweep, and the model through its MLflow flavour.

## Evaluation

**10. What to report.** Always next to a baseline (`evaluate_constant_baselines`, or a
linear model on simple features), and with a bootstrap confidence interval
(`bootstrap_ci`): a gain inside the interval is not a result.

| task | report |
|---|---|
| binary classification | precision, recall, F1, predicted positive rate, support (`evaluate_classifier`); PR-AUC to compare models. Never accuracy alone: at 3% positives, "always negative" is 97% accurate |
| multi-class | per-class precision, recall and support, macro-F1, the confusion matrix |
| regression | MAE and RMSE next to the error of predicting the train mean; residuals by segment |
| ranking | NDCG@k at the k the product shows |
| anomaly detection, root cause | the tables of `rca-evaluation` rules 6 to 12; never a point-wise F1 on timestamps |
| generation | a rubric scored by a pinned judge validated against human labels (`llm-inference`), plus the share of invalid outputs |

**11. Sweep thresholds** on the tuning set before choosing one (`sweep_thresholds`: values
over the range where the scores actually fall), log every result, and write down the chosen
value and the reason.

**12. Metrics are computed at the production positive rate.** A tuning or eval set richer
in positives than production (negatives subsampled, classes balanced, hard negatives mined)
inflates precision, F1 and PR-AUC unless each row carries a `sample_weight`: a negative kept
with probability `k` weighs `1/k`. Before any metric, call
`assert_base_rate_matches_production` with the SAME weights the metrics use. The production
rate is measured on unsampled production data over a stated date range and logged, never
quoted from memory.

**13. A result is checked before it is reported.** Three bugs produce plausible numbers;
each has a guard, called before any metric or comparison is reported:

- `assert_score_separates_classes` on every score swept: the score is inverted or built
  from the wrong column;
- `assert_metric_consistency` on every model: high precision next to a kappa at or below 0,
  or a PR-AUC no better than the positive rate, is a broken computation, not a bad model;
- `assert_comparison_operating_point` when models are ranked: 0.5 does not mean the same
  thing on two score scales. Compare through PR-AUC, or each model at its own threshold
  chosen for the same recall (or precision).

**14. Log the predicted positive rate per segment** (component, signal, reason) after every
inference run: a global 3% can hide one segment at 9%. A segment at several times the
global rate is investigated before its output is used.

**15. Check calibration when a probability or a threshold is consumed downstream**
(`expected_calibration_error`, `reliability_table`), on the tuning set, and again after any
change of model or of positive rate: a threshold tuned on one score scale is wrong on
another.

**16. Read the errors before concluding.** Sample false positives and false negatives (at
least twenty of each when they exist), read them, and say what they have in common. A wrong
label, a duplicate or a segment the model never saw changes the conclusion more than a
metric does.

**17. Every reported result comes with a reviewer brief**, for a reader who knows precision
and recall but will not redo the math:

```
### Reviewer brief — <experiment>
- Headline metrics: one sentence per metric, in this context, with baseline and interval.
- If this were wrong, you'd see: what a bug would look like, and that it did not happen.
- Check by eye: two or three checks that need no ML expertise.
- Errors read: what the sampled false positives and false negatives have in common.
- Most likely to be wrong: the least trustworthy part, and why.
- Trust: high / medium / low, on concrete grounds (positives counted, interval width, guards passed).
```

## Coupling with production

**18. Evaluation code imports production parameters and logic, never copies them**
(threshold, checkpoint, prompt version, active segments, the scoring function): a copy is
right the day it is written and silently wrong the day production changes. A new production
parameter or measuring script is registered in
`pipelines/tests/unit/test_parameter_coherence.py`, which fails on a copy.

**19. A fitted artifact is checked against the code at load time.** Training writes a
manifest beside the artifact (feature names in order, input dimension, class order, library
version; for a fine-tuned transformer the tokenizer files, label map and max length). The
loader compares it with the live code and aborts on a difference: a reordered feature list
gives confident wrong outputs with no error. The function that builds the model input is
ONE function imported by training and inference. Where inference is a Rust service, the
function cannot be shared: training exports the parity fixture of the Rust rule instead.

**20. Inference** runs under `torch.inference_mode()` with the model in `.eval()`, in
batches bucketed by length. Embeddings are stored with the encoder version; a version
change invalidates the stored vectors. Prefer scores computable per item: a score that
depends on batch statistics changes when the batch changes.

## Before writing: answer in one line each

1. How are the three sets separated (by date, by which entity), and what proves train and
   eval share no item?
2. Is the scored set sampled like production? If not, where do the weights and the
   production rate come from?
3. What is the baseline, and which decisions will be taken on the tuning set?
4. Which features could be unavailable at prediction time?

## Delivery evidence

5. The MLflow run id(s), and that every guard of rules 3, 7, 12 and 13 ran (the log lines).
6. The metrics table: model, baseline, confidence interval, threshold and why.
7. The reviewer brief.
8. `just test` with its output; the named tests for any new guard, loader or helper.
