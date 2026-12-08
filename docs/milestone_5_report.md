# Milestone 5: Model evaluation and comparison

The full, generated report is **`reports/model_evaluation_report.md`**. It has
every table, the four figures, both classification reports and the business
interpretation. This page summarises the method, the results and the decision.
Every number comes from `python scripts/evaluate_models.py`.

## 1. What was built

| File | Role |
|---|---|
| `configs/config.yaml` → `evaluation:` | threshold policy and grid, out-of-fold CV, bootstrap, and the **decision rule declared before the test run** |
| `src/config.py` | `EvaluationConfig`, validated on load |
| `src/models/evaluate.py` | out-of-fold thresholds → one pass over the test split → metrics, bootstrap, decision, figures, outputs |
| `src/models/evaluation_report.py` | writes `reports/model_evaluation_report.md`; the business answers are computed from the run |
| `scripts/evaluate_models.py` | thin wrapper, same as `python -m src.models.evaluate` |
| `tests/test_evaluation.py` | 31 tests; the end-to-end ones use a stand-in split carved from the training data, so the suite never reads the real test split |
| `reports/metrics/model_comparison.csv` | all six metrics + confusion counts, per model, at 0.5 / selected / recall-target thresholds |
| `reports/metrics/` (also) | `test_bootstrap_ci.csv`, `test_paired_differences.csv`, `oof_threshold_curves.csv`, `evaluation_run.json` |
| `reports/figures/` | `confusion_matrix.png`, `roc_curve.png`, `precision_recall_curve.png`, `threshold_analysis.png` |

## 2. Method: what touches the test set, and what does not

1. The two pipelines saved in Milestone 4 are loaded as they are (fitted on the 5,634 training rows).
2. **Thresholds are fixed first, from training data only.** `cross_val_predict` (stratified 5-fold, seed 42)
   on an unfitted copy of each pipeline gives out-of-fold probabilities for every training row. On the grid
   0.05–0.95, policy `max_f1` picks the threshold with the best out-of-fold F1. The threshold for
   ≥80% out-of-fold recall and the default 0.5 are reported too.
3. Only then is the test split opened (`load_split("test", final_evaluation=True)`), and both models
   score the same 1,409 customers (374 churned, 26.54%). The code records this order in
   `evaluation_run.json`, and tests check it: the test split is loaded once, after the thresholds, and
   flipping the test labels leaves every threshold unchanged.
4. Uncertainty: 2,000 bootstrap resamples of the test rows, the same resamples for both models (paired).
5. Decision rule, written into the config **before** the test run: primary metric PR-AUC; a model is
   recommended only if the paired PR-AUC interval excludes zero, otherwise Logistic Regression (simpler).

**The evaluation was executed twice.** The second run only regenerated the report after its wording
was corrected (see §5). It changed no model, threshold or rule, and the metric files of both runs are
byte-identical (checked with SHA-256), which also confirms the evaluation is deterministic.

## 3. Threshold analysis (out-of-fold, training split)

| Model | Selected (max F1) | OOF F1 | Recall-target (≥80%) | OOF F1 at 0.5 |
|---|---|---|---|---|
| Logistic Regression | **0.52** | 0.6368 | 0.49 | 0.6315 |
| Random Forest | **0.50** | 0.6364 | 0.47 | 0.6364 |

0.5 was *investigated*, not assumed. It turns out to be close to optimal for both models, because
`class_weight="balanced"` already moved their probabilities so that 0.5 balances precision and recall.
Out-of-fold F1 stays within 0.01 of its maximum from 0.48 to 0.61 (LR) and 0.44 to 0.60 (RF), and within
about 0.03 from 0.40 to 0.65 (`threshold_analysis.png`). So the exact threshold matters less than the business
goal: higher thresholds trade recall for precision.

## 4. Test-set results (selected thresholds, 95% bootstrap intervals)

| Metric | Logistic Regression (t = 0.52) | Random Forest (t = 0.50) | LR − RF (paired interval) |
|---|---|---|---|
| Accuracy | 0.7473 [0.7232, 0.7693] | 0.7516 [0.7282, 0.7750] | −0.0042 [−0.0170, +0.0092] |
| Precision | 0.5164 [0.4743, 0.5573] | 0.5211 [0.4806, 0.5635] | −0.0047 [−0.0210, +0.0123] |
| Recall | 0.7567 [0.7116, 0.7985] | 0.7914 [0.7477, 0.8305] | −0.0351 [−0.0638, −0.0080] |
| F1 | 0.6139 [0.5754, 0.6496] | 0.6285 [0.5920, 0.6646] | −0.0146 [−0.0331, +0.0049] |
| ROC-AUC | 0.8396 [0.8167, 0.8611] | 0.8433 [0.8194, 0.8643] | −0.0037 [−0.0106, +0.0033] |
| PR-AUC | 0.6266 [0.5728, 0.6800] | 0.6502 [0.5944, 0.7004] | −0.0235 [−0.0406, −0.0065] |
| TP / FP / FN / TN | 283 / 265 / 91 / 770 | 296 / 272 / 78 / 763 | |

- **Majority-class reference:** predicting "no churn" for everyone scores accuracy 0.7346 on this test set.
  Both models beat it by only 1–2 points of accuracy, yet each catches over 75% of churners. This is
  the clearest illustration of why accuracy is the wrong yardstick here.
- **Compared with Milestone 4 cross-validation:** test ROC-AUC (0.840 / 0.843) and PR-AUC (0.627 / 0.650)
  are close to the CV values (0.846 / 0.848 and 0.660 / 0.663). LR's test PR-AUC is about 0.03 below its CV
  value, which is still inside its test bootstrap interval [0.573, 0.680]. Nothing suggests leakage or overfitting to the training split.

## 5. Business interpretation (short form; full answers in the generated report)

1. **More churners identified:** Random Forest at the selected thresholds, 296 vs 283. But part of that gap
   comes from the different thresholds (0.50 vs 0.52). **At the same threshold 0.5 the gap is 296 vs 293**,
   and at the recall-target thresholds 301 vs 299.
2. **More false positives:** Random Forest, 272 vs 265 (at 0.5: 272 vs 280, so LR has more). The precision
   difference is not clear (interval contains zero).
3. **More false negatives:** Logistic Regression, 91 vs 78 (at 0.5: 81 vs 78). This mirrors question 1.
4. **Why accuracy is insufficient:** with 26.5% churn, "nobody churns" already scores 0.735. Accuracy counts a
   missed churner and a wasted offer as equal errors, and it moves the wrong way: LR's accuracy rises from
   0.7438 to 0.7473 when its threshold goes from 0.50 to 0.52, while it catches 10 fewer churners.
5. **Preferable for retention:** Random Forest, by the pre-declared rule (PR-AUC interval excludes zero).
   **The evidence is weak, and the report says so.** On out-of-fold training predictions the PR-AUC order is
   reversed (LR 0.6580 vs RF 0.6569), and Milestone 4 CV showed a 0.0024 gap. The 0.0235 test gap is
   therefore mostly a property of this test sample. The bootstrap covers only test-sampling noise, not
   training variability. In practice the two models perform about the same; ROC-AUC, precision, F1 and
   accuracy show no clear difference.
6. **Consequences:** a false positive spends a retention offer on a customer who would have stayed (48% of
   Random Forest's 568 flagged customers). A false negative loses a customer with no attempt to keep them:
   Random Forest misses 78 of 374 churners, who paid $5,253.30 a month combined, against $21,961.60 a month
   for the 296 it catches. The relative cost of the two errors is a business input this project does not
   have; with it, the threshold should be re-chosen on out-of-fold training predictions.

**Wording correction during the milestone.** The first generated report called the selected-threshold recall
difference "clear" without saying it partly reflects the different thresholds. It also called the PR-AUC
difference "evidence of a real difference". Both overstated the result. The generator now adds the
like-for-like counts at 0.5 and an automatic consistency check against the out-of-fold training metric.

## 6. Recommendation

**Random Forest at threshold 0.50**, selected by the rule fixed before the test run. On the test set it flags
40% of customers, catches 79% of churners [75%, 83%], and 52% of the customers it flags do churn [48%, 56%].

Rationale and its limits:
- The rule was declared in advance and is applied as written. Changing it after seeing the result would be
  tuning on the test set.
- The models are practically equivalent. If interpretability or simplicity matters more than a small,
  unconfirmed PR-AUC edge, Logistic Regression at 0.52 is a defensible alternative with nearly the same
  operating profile (283 vs 296 churners caught, 265 vs 272 false positives).
- The threshold expresses a business trade-off. To catch ≥80% of churners use the recall-target thresholds
  (RF 0.47: 301 caught, 284 false positives), which were also fixed on training data.

## 7. Acceptance criteria

| Criterion | Evidence |
|---|---|
| Same untouched test set for both models | one `load_split("test", final_evaluation=True)` call after thresholds; `test_loads_the_test_split_once_and_only_after_the_thresholds`; TP+FP+FN+TN = 1,409 for every row of `model_comparison.csv` |
| Metrics calculated correctly | hand-computed checks and sklearn cross-checks in `TestClassificationMetrics`, `test_curve_matches_classification_metrics`, `test_both_models_scored_on_the_same_rows_with_correct_metrics` |
| Visualisations generated | confusion matrix, ROC, PR, threshold-analysis PNGs; `test_outputs_figures_and_report` |
| Business interpretation | §4 of the generated report, all six questions answered from computed counts |
| Selection rationale documented | the pre-declared rule in the config, §5 of the generated report, §6 above |
| No unsupported claims | "clear" only when a paired interval excludes zero; like-for-like counts at 0.5; the out-of-fold consistency check flags the PR-AUC gap as not reproduced on training data |
| No test labels used for thresholds | `test_test_labels_cannot_change_the_thresholds`; `evaluation_run.json` order of operations |

## 8. Tests

`pytest --cov=src`: **187 passed** (156 before + 31 new), **95%** line coverage of `src/`. The uncovered lines
in `evaluate.py` are the CLI `main()` and `load_models`, which read the real model files that the tests
replace with small stand-in models.

## 9. Outstanding issues

- **Probabilities are not calibrated** (balanced class weights shift them up). They rank customers well, but
  should not be shown as "x% chance to churn" without calibration (e.g. `CalibratedClassifierCV` on training
  data). Relevant for Milestone 6 if the prediction entry point returns probabilities.
- **No cost data.** The threshold policy (max F1) is a neutral default. A cost-based threshold needs the cost
  of an offer and the value of a retained customer.
- **One test set.** All test numbers come from 1,409 customers from the same snapshot. Performance on future
  customers can differ, and drift checks belong to deployment.
- The out-of-fold thresholds come from models trained on 80% of the training rows; the final models used 100%.
  The transfer is approximate (LR's test recall at 0.52 is 0.757 against 0.775 out of fold).
