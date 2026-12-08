# Milestone 4: Logistic Regression and Random Forest training

The full, generated report is **`reports/model_training_report.md`**. The raw
evidence is in `reports/metrics/`. This page summarises the implementation,
the results and the decisions. Every number below comes from
`python -m src.models.train` (one run, 399 s on 16 cores) and the test suite.

## 1. What was built

| File | Role |
|---|---|
| `configs/config.yaml` → `training:` | CV settings, metrics, selection rule, and for each model its fixed params, search grid and feature-pipeline variants |
| `src/config.py` | `TrainingConfig`, `ModelSpec`, `CVConfig`, validated on load (selection metric must be scored, no per-model `random_state`, no param both fixed and searched, …) |
| `src/models/train.py` | candidate grid → pipelines → selection CV → comparison CV → refit on all training rows → save |
| `src/models/training_report.py` | writes `reports/model_training_report.md` from the run object |
| `scripts/train_models.py` | thin wrapper, same as `python -m src.models.train` |
| `tests/test_training.py` | 35 tests |
| `reports/metrics/` | `search_<model>.csv` (every candidate), `cv_fold_scores.csv`, `cv_summary.csv`, `cv_paired_differences.csv`, `training_run.json` |
| `models/*.joblib` | fitted pipelines (git-ignored; rebuilt by the script) |

Every model is `Pipeline(build_feature_pipeline(config, engineer_features=…).steps + [("model", estimator)])`,
so both models get the **same preprocessing** (median imputation + scaling, most-frequent
imputation + one-hot), fitted inside each fold on that fold's training rows.

## 2. Protocol

1. `load_split("train")`: 5,634 rows, verified against the split manifest. **The test split is not read**;
   a test asserts that training calls `load_split` exactly once, with `"train"`.
2. **Selection**: every candidate on the same stratified 5-fold CV (shuffled, seed 42). Rule: highest mean
   ROC-AUC; candidates within one standard error of the best are tied; the tie goes to the highest mean F1.
3. **Comparison**: the two selected candidates on identical repeated stratified 5-fold × 3 (15 folds), so
   the per-fold scores pair up.
4. Refit each selected pipeline on all 5,634 training rows and save it.

Metrics: ROC-AUC, PR-AUC (average precision), F1, recall, precision, accuracy. F1/recall/precision use
the default 0.5 threshold. Reference: predicting "no churn" for everyone gives accuracy 0.7346.

## 3. Search spaces and selections

**Logistic Regression** (16 candidates): `C` ∈ {0.01, 0.1, 1, 10} × `class_weight` ∈ {None, balanced} ×
engineering on/off; fixed `solver=lbfgs`, `max_iter=2000`, `random_state=42`. 0 convergence warnings in
80 fits; a separate test fits every `C` on the full training split with `ConvergenceWarning` as an error.

→ **Selected:** engineering on, `C=0.01`, `class_weight="balanced"` (45 model columns).

**Random Forest** (216 candidates): `n_estimators` ∈ {200, 500} × `max_depth` ∈ {None, 8, 12} ×
`min_samples_split` ∈ {2, 10} × `min_samples_leaf` ∈ {1, 5, 10} × `class_weight` ∈ {None, balanced,
balanced_subsample} × engineering on/off; `random_state=42`.

→ **Selected:** engineering off, `n_estimators=200`, `max_depth=8`, `min_samples_split=2`,
`min_samples_leaf=10`, `class_weight="balanced"` (46 model columns).

### What the search showed

- **Ranking quality is flat across the grids.** All 16 LR candidates, and 169 of 216 RF candidates, lie
  within one standard error (≈0.005) of the best ROC-AUC. Selection CV cannot separate them on ROC-AUC.
- **`class_weight` moves the operating point, not the ranking.** LR: best ROC-AUC 0.8484 (None) vs 0.8481
  (balanced), but recall at 0.5 goes 0.54 → 0.80, precision 0.67 → 0.52, F1 0.596 → 0.627. RF shows the
  same pattern (recall 0.48 → 0.78). The F1 tie-breaker therefore picks `balanced` for both models. The
  same trade-off could also be reached by lowering the threshold of an unweighted model; that belongs to
  Milestone 5.
- **Within the tied set, the tie-breaker also decided `C` and the forest's size on small F1 gaps**
  (e.g. LR `C=0.01` F1 0.6313 vs `C=10` balanced 0.6269). Those gaps are below the fold SD (≈0.02), so
  these choices are not strongly supported; they happen to land on the most regularised LR and the
  smaller, shallower forest, which is the cautious end of each grid.
- **Unlimited depth is what hurts the forest**: the worst RF candidates are `max_depth=None,
  min_samples_leaf=1` (ROC-AUC ≈0.82). With `max_depth` 8–12 or leaves ≥5 the scores converge.
- **`min_samples_split` had no effect** where `min_samples_leaf ≥ 5`: a split that leaves ≥5 rows per side
  already needs ≥10 rows, so 2 and 10 build identical trees (identical rows in the search table).
- **Engineering step**: for LR the best engineering-on candidate beats the best engineering-off one by
  +0.002 ROC-AUC, the same size as in Milestone 3; for RF it is mixed. Both within noise.

## 4. Cross-validated comparison (15 identical folds, mean ± SD)

| Model | ROC-AUC | PR-AUC | F1 | Recall | Precision | Accuracy |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.8455 ± 0.0121 | 0.6601 ± 0.0180 | 0.6314 ± 0.0165 | 0.7886 ± 0.0318 | 0.5268 ± 0.0145 | 0.7558 ± 0.0111 |
| Random Forest | 0.8482 ± 0.0116 | 0.6625 ± 0.0198 | 0.6341 ± 0.0141 | 0.7822 ± 0.0293 | 0.5337 ± 0.0165 | 0.7604 ± 0.0118 |

Paired (LR − RF): ROC-AUC −0.0027 (SD 0.0029, RF higher in 12/15 folds); PR-AUC −0.0024 (10/15);
F1 −0.0027 (8/15); recall +0.0065 (LR higher in 10/15).

**Interpretation, without a verdict.** The two models perform very similarly. Random Forest has a small
ROC-AUC edge that is fairly consistent across folds, but it is about a quarter of the fold-to-fold SD,
the folds are not independent, and the RF was selected from 216 candidates against 16 for LR (more
room for an optimistic pick). This is **not evidence that either model is better**. The held-out test
evaluation in Milestone 5 decides.

**Overfitting check** (in-sample vs CV ROC-AUC): LR 0.8486 vs 0.8455 (gap +0.003); RF 0.8854 vs
0.8482 (gap +0.037). The forest memorises its training rows somewhat, as expected, despite depth 8 and
leaves ≥10; its CV score is the meaningful one.

## 5. Acceptance criteria

| Criterion | Evidence |
|---|---|
| Logistic Regression trains | fitted pipeline saved; `test_both_models_train_and_predict_probabilities` |
| Random Forest trains | same |
| Same train/test split | both use `load_split("train")` (manifest-verified); comparison folds identical (`test_comparison_uses_identical_folds_for_every_model`) |
| Consistent preprocessing | both built from `build_feature_pipeline(config)`; `test_models_share_preprocessing_and_are_fitted_on_training_rows_only` |
| Reproducible | one seed for folds and models; `test_training_is_reproducible` (same folds, scores, selection, predictions), `test_results_do_not_depend_on_parallelism`; versions in `training_run.json` |
| CV results documented | `reports/model_training_report.md`, `reports/metrics/` |
| No test data for tuning | `test_training_never_reads_the_test_split`; `training_run.json` records `test_split_used: false` |

## 6. Tests

`pytest --cov=src`: **156 passed** (121 before + 35 new), **96%** line coverage of `src/`
(`src/models/train.py` 92%: the uncovered lines are the CLI `main()`). The end-to-end training tests use a
stratified 1,500-row sample of the training split with a shrunk grid, so the whole file runs in under a minute.

## 7. Outstanding issues and notes

- **XGBoost (optional) was not added.** It is not installed; adding it means a new dependency
  (`pip install xgboost`). Easy to plug in as another `estimator` entry once approved.
- **The tie-breaker is threshold-dependent.** It does what it was meant to (choose `class_weight` on
  evidence) but also settles noise-level differences in other parameters. An alternative for later is to
  break ties by simplicity (strongest regularisation / smallest model) and tune the threshold separately.
- **Probabilities of `class_weight="balanced"` models are shifted upward** (they are not calibrated churn
  probabilities). Fine for ranking; Milestone 5/6 should check calibration if probabilities are shown to users.
- **The selected candidates' CV scores are slightly optimistic** (selection bias). Nested CV would remove it
  but costs ~5× the compute; the untouched test set serves that purpose here.
- The full training run was executed once; reproducibility is verified by the tests on a sample, not by
  re-running the 399 s job.
- Saved `.joblib` files are tied to scikit-learn 1.7.2 (recorded in `training_run.json`).
