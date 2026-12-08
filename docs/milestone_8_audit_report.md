# Milestone 8: Final project audit

**Audited commit:** `014157c` (`main`, clean working tree). **Date:** 2026-12-08.
**Scope:** all tracked source, tests, configs, reports and docs, plus the local
(git-ignored) data split and model artifacts.

Every result below was produced during this audit by executed code, unless it
is explicitly marked as quoted from the project's own reports. The audit used
the project's `.venv` (Python 3.12.10, scikit-learn 1.7.2, pandas 2.3.3, NumPy 2.5.5).

## 1. Executive summary

This is a careful, well-engineered scikit-learn classification project. Its
strongest parts are leakage control, reproducibility and model persistence.
The audit independently reproduced the reported held-out metrics. It confirmed
that the artifact contains the complete pipeline, is fitted only on training
rows, and is hash-verified before it is unpickled. The test suite passes in full.

There are **no Critical or High findings**. The Medium findings are about
inference robustness, how output is presented, provenance between evaluation
and packaging, and GitHub readiness (no licence file, no CI). None of them
invalidates the reported model results.

**Final status: PASS WITH OBSERVATIONS** (see §11).

| Severity | Count |
|---|---:|
| Critical | 0 |
| High | 0 |
| Medium | 7 |
| Low | 10 |

## 2. Architecture review

```
configs/config.yaml ─► src/config.py (frozen, validated dataclasses)
src/data      load ─► validate ─► clean (row-wise) ─► split (stratified) ─► prepare (frozen split + manifest, test guarded)
src/features  ChurnFeatureEngineer (stateless) ─► ColumnTransformer (impute/scale, impute/one-hot)
src/models    train (CV selection, comparison, fit, package) ─► evaluate (OOF thresholds, one test pass, bootstrap)
              predict (verify hash ─► unpickle ─► validate ─► prepare_input ─► predict)
scripts/      thin CLI wrappers;  notebooks/  exploration only;  tests/  one file per module + integration
```

**Strengths**
- Clear layering: data, features and models live in separate packages, and the scripts are thin wrappers.
- One configuration source. `src/config.py` rejects invalid configs; for example, it refuses the target or ID listed as a feature, `random_state` set per model, or an unknown threshold policy.
- Every learned transformation sits inside one `Pipeline`, so training, CV and inference cannot drift apart.
- Typed, domain-specific exceptions: `HeldOutTestAccessError`, `SplitIntegrityError`, `ModelIntegrityError`, `ModelValidationError`, `InvalidInputError`.

**Weaknesses**
- `src/models/train.py` (738 lines) contains both training and the packaging logic (`build_model_bundle`, `save_model`, `package_selected_model`), and it imports from `predict.py`. Persistence would sit better in its own module, such as `src/models/persistence.py` (finding L5).
- The importable package is named `src` (finding L9). It works, but `from src.models...` is unconventional for an installed distribution.

## 3. ML methodology review

| Criterion | Verdict | Evidence (verified in this audit) |
|---|---|---|
| Target definition | ✅ | `Churn` Yes → 1 / No → 0 (`clean_data.py:200`); raw file 7,043 × 21 with 1,869 "Yes" (26.54%) |
| Algorithms | ✅ | Logistic Regression (interpretable baseline) and Random Forest (non-linear); suitable for 7k-row tabular data |
| Train/test split | ✅ | 5,634 / 1,409 rows; 0 customer IDs shared between the splits |
| Stratification | ✅ | `train_test_split(..., stratify=y)`; churn rate 0.2654 in both splits |
| Preprocessing | ✅ | median impute + `StandardScaler`; most-frequent impute + `OneHotEncoder(handle_unknown="ignore")`; `remainder="drop"` removes `customerID` |
| Leakage prevention | ✅ | see §4 |
| Metrics | ✅ | ROC-AUC, PR-AUC, recall, precision, F1, accuracy plus confusion counts; PR-AUC is the pre-declared primary metric, which fits a 26.5% positive rate |
| Reproducibility | ✅ | seed 42 everywhere; SHA-256-pinned data; manifest-frozen split. Byte-identical re-runs are quoted from the M7 report and were **not** re-run in this audit |

**Methodology observations**
- Selection uses the one-standard-error rule. All 16 LR candidates and 169 of 216 RF candidates were tied on ROC-AUC (`training_run.json`), so the F1@0.5 tie-breaker made the real choice. The project documents this; it means the chosen hyperparameters are weakly identified (L4).
- The comparison CV reuses the training rows that selection used, so CV scores of the selected candidates are slightly optimistic. This is documented; the test set is the unbiased check.
- The paired bootstrap intervals hold the fitted models fixed. They capture test-sample noise but not training variance, which makes the "clear" RF-over-LR PR-AUC difference weaker than it looks. The project already flags the evidence as weak (L10).

## 4. Data leakage audit

| Check | Result |
|---|---|
| Identifier excluded from features | ✅ `split_features_target` selects features explicitly from the schema; the ColumnTransformer uses `remainder="drop"` |
| Target excluded from features | ✅ the config loader refuses it; the feature list comes from the schema |
| Train/test disjoint | ✅ 0 overlapping IDs (recomputed from `train.csv`/`test.csv`) |
| Cleaning cannot leak | ✅ only row-wise rules, no learned statistics (`clean_data.py`); the only pre-split row removal is exact duplicates, and there are 0 on this data |
| Fitted statistics from training rows only | ✅ the deployed pipeline's scaler has `n_samples_seen_ = 5634` (the training size, not 7,043) |
| CV hygiene | ✅ fresh `clone` per fold; preprocessing is inside the fold pipeline |
| Thresholds chosen without test labels | ✅ `cross_val_predict` on the training split, then `load_split("test", final_evaluation=True)`; the run record lists the order of operations |
| Test split guarded | ✅ `HeldOutTestAccessError` (a convention, not a security boundary, as documented) |
| Engineered features target-free | ✅ `ChurnFeatureEngineer.fit` learns nothing and ignores `y` |
| Temporal leakage | ⚠️ inherent to the data: one snapshot, and churners' `tenure`/`TotalCharges` stop at exit. Documented; it cannot be fixed without time-stamped data |

**Verdict:** no pipeline leakage found.

## 5. Model evaluation review

**Independent reproduction.** The packaged artifact was loaded and `test.csv`
was scored with plain scikit-learn in a separate process, at the stored
threshold. Nothing was tuned or selected on these numbers.

| Metric (RF, t = 0.50) | Reported (`model_comparison.csv`) | Recomputed |
|---|---:|---:|
| ROC-AUC | 0.8433 | 0.8433 |
| PR-AUC | 0.6502 | 0.6502 |
| Recall | 0.7914 | 0.7914 |
| Precision | 0.5211 | 0.5211 |
| F1 | 0.6284 | 0.6285 (rounding) |
| Accuracy | 0.7516 | 0.7516 |
| Flagged / TP | 568 / 296 | 568 / 296 |

**Baselines.** The project has no explicit baseline model; it only states
the 0.735 majority-class accuracy. The audit computed three baselines:

| Baseline | ROC-AUC | PR-AUC | Data |
|---|---:|---:|---|
| `DummyClassifier(most_frequent)` | 0.500 | 0.265 | 5-fold CV, training split |
| `DummyClassifier(stratified)` | 0.507 | 0.268 | 5-fold CV, training split |
| Contract-only churn-rate rule (fitted on train) | 0.738 | 0.414 | test split |
| **Random Forest (deployed)** | **0.843** | **0.650** | test split |

The model clearly beats trivial and one-rule baselines (+0.24 PR-AUC over
the Contract rule).

**Generalisation.**

| Model | In-sample ROC-AUC | 15-fold CV ROC-AUC | Test ROC-AUC |
|---|---:|---:|---:|
| Logistic Regression | 0.849 | 0.846 | 0.840 |
| Random Forest | 0.885 | 0.848 | 0.843 |

LR shows almost no gap. RF has a moderate 0.037 train–CV gap, but its CV and
test scores agree, so the model generalises to held-out rows from the same
snapshot (L3). Performance on later time periods or other customer bases is
unknown (documented).

**Class imbalance and threshold.** `class_weight="balanced"` was chosen by
CV. The threshold is max-F1 on out-of-fold training predictions, not a cost
model. Both choices are appropriate and documented.

**Calibration (M7).** On the test rows the mean "churn_probability" is 0.402,
while the churn rate is 0.265; Brier score 0.160. The scores are strongly
inflated by the balanced weights. The docs say they are uncalibrated, but
the output column is still called `churn_probability`.

## 6. Code quality findings

| ID | Severity | Finding |
|---|---|---|
| M3 | Medium | `evaluation_run.json` does not record a hash of the pipelines it evaluated. `package_selected_model` (`train.py:641`) pairs the evaluated threshold and decision with whatever `models/<name>.joblib` exists at packaging time. If `train_models.py` is re-run after `evaluate_models.py` (for example, after a config change), the artifact silently combines a new model with old evidence. `TestRealArtifact` only compares the sidecar with the current file, so it cannot catch this. |
| L1 | Low | `scripts/predict.py --threshold 1.5` ends in an uncaught `ValueError` traceback (verified); `main()` catches only `InvalidInputError`, `ModelLoadError` and `FileNotFoundError`. A malformed CSV (`pandas.errors.ParserError`) would also escape. |
| L5 | Low | Packaging lives in `train.py` and imports from `predict.py`; training and persistence concerns are mixed. |
| L6 | Low | Write and download robustness: (a) the sidecar JSON is written non-atomically after the artifact (`train.py:629`); this fails safe, because load then refuses; (b) `download_data.py` skips verification when `data.sha256` is empty (`if expected_sha256 and ...`); (c) a failed download leaves a `.part` file behind. |
| L7 | Low | README §0 says the latest commit is `f7fc166`, but HEAD is `014157c`. |
| L8 | Low | `load_split` checks the row count and ID fingerprint but not feature or label content, so edited values in `train.csv`/`test.csv` would pass. |
| L9 | Low | The package is named `src`. |

Naming, docstrings and error messages are consistently good. Functions are
small, and the config carries its own rationale. No dead code or duplicated
logic of note was found. The CLI `main()` functions of `train.py` and
`evaluate.py` are the main uncovered lines (see §7).

## 7. Test coverage findings

**Executed in this audit:** `pytest --cov=src --cov-report=term-missing`
→ **357 passed, 0 failed, 0 skipped in 219 s; 96% line coverage of `src/`**
(2,061 statements, 78 missed). This matches the M7 claim.

| Area | Coverage | Assessment |
|---|---|---|
| Unit tests | 12 files, one per module | ✅ strong: hand-computed metric values, invariants, error branches |
| Integration | `test_integration.py`, 14 tests, synthetic plus real training customers | ✅ the full raw-CSV → predict chain, exact reproduction of evaluation probabilities |
| Data validation | `test_data_validation.py`, `test_clean_data.py`, `test_load_data.py` | ✅ schema, labels, blanks, duplicates, checksum |
| Leakage | `test_leakage_audit.py`, `TestNoLeakage` | ✅ including label-flip invariance of the thresholds |
| Persistence | `test_model_persistence.py` (149 parametrised cases) | ✅ hash refusal, validation, round-trip identity, real artifact |
| Edge cases | missing, blank, unseen, invalid, empty input | ✅ covered; gaps below |

**Gaps**
- **M5 (Medium):** the 357 passes depend on git-ignored local data and models. In a fresh clone without the data steps, the real-data and real-artifact tests **skip**, by design and with a reason. With no CI, nothing enforces that the full suite is ever run.
- No tests cover the uncovered validation branches in `predict.py` (lines 240 and 243: final step without `predict_proba`, classes other than `[0, 1]`) or the CLI entry points of `train.py`/`evaluate.py`.
- No test pins the inference policy for nearly empty or out-of-range records (M1, M2), because that policy does not exist yet.

## 8. Security findings

| ID | Severity | Finding |
|---|---|---|
| – | Info (mitigated) | The artifact is a pickle. It is mitigated by a SHA-256 check before unpickling and a documented trust boundary. The audit found no `src.*` references in the pickle (the deployed RF pipeline has no custom transformer), so it unpickles with scikit-learn alone. |
| M4 | Medium | `docs/PROJECT_CONTEXT.md:81-82` names the local Windows path, including the OS username. Remove it before publishing. The commit author email is a personal Gmail address; that is normal for a public repo, but it is the owner's choice. |
| – | ✅ | No secrets in tracked files (`git grep` for keys, tokens, passwords and private keys). No `.env` file. Data downloaded over HTTPS and pinned by SHA-256. No network-exposed service. |
| L6(b) | Low | Hash verification of the dataset is skipped when the configured hash is empty. |

## 9. Critical defects

**None.** No defect was found that invalidates the target, the split, the
leakage controls, the reported metrics or the deployed artifact.

The most important Medium defects, verified by executing `predict()`:

- **M1: nearly empty records are scored confidently.** A record with only
  `tenure=5` and the other 18 features missing returned `churn_probability`
  0.788 and label "Yes". Only an *entirely* empty row is rejected. The
  `imputed_features` column lists the gaps, but there is no minimum-information
  policy.
- **M2: no plausibility or range checks.** `tenure=10000`, `MonthlyCharges=1e6`
  and `TotalCharges=1.0` with `tenure=5` are all scored without any warning.
  Only negative, non-finite and non-numeric values are rejected. Out-of-range
  numerical inputs are not flagged, although unseen categories are.
- Categorical normalisation is case-sensitive: `"month-to-month"` becomes an
  unseen category (all-zero block) and changes the score from 0.841 to 0.630.
  It is flagged in `unseen_categories` (L2).

## 10. Recommended improvements

**All Medium and Low findings**

| ID | Severity | Recommendation |
|---|---|---|
| M1 | Medium | Reject or flag rows with more than *k* missing features (for example, more than 3, or any of `tenure`, `Contract`, `MonthlyCharges`), and add tests. |
| M2 | Medium | Store training min/max (or the 0.1/99.9 percentiles) per numerical feature in the bundle. Flag out-of-range values in an `out_of_range_features` column, and reject impossible ones (for example, `tenure` above 1,000). Optionally check `TotalCharges ≈ tenure × MonthlyCharges`. |
| M3 | Medium | Record `sha256` of every evaluated `models/<name>.joblib` in `evaluation_run.json`; make `package_selected_model` refuse a mismatch, and test it. |
| M4 | Medium | Remove the local path from `PROJECT_CONTEXT.md`. Add a `LICENSE` file for the code (for example MIT or Apache-2.0); the dataset attribution in the README is already good. |
| M5 | Medium | Add GitHub Actions: lint, then `pytest` with a step that runs `download_data.py`/`prepare_data.py` (the data is public and hash-pinned), so the real-data tests run in CI rather than skip. Add a lock file (`pip-tools` or `uv lock`). |
| M6 | Medium | Add an explicit baseline (`DummyClassifier`, plus a one-feature rule) to `training.models` or the evaluation report, so the comparison in §5 is part of the project's own outputs. |
| M7 | Medium | Rename the output to `churn_score`, or calibrate (`CalibratedClassifierCV` on the training split, then re-evaluate) and report Brier score and a reliability curve. |
| L1 | Low | Validate `--threshold` in argparse and catch `ValueError`/`ParserError` in `predict.main()`. |
| L2 | Low | Normalise categorical case and whitespace against `known_categories`; map `"1.0"` to `"1"` for `SeniorCitizen`. |
| L3 | Low | Report the RF train–CV gap (0.885 vs 0.848) in the evaluation report and consider `max_depth=6`/larger leaves; CV and test agree, so this is an observation. |
| L4 | Low | Note in the training report that the F1 tie-breaker decided the selection; optionally replace the grid with a randomised or Bayesian search. |
| L5 | Low | Move `build_model_bundle`/`save_model`/`package_selected_model` to `src/models/persistence.py`. |
| L6 | Low | Write the sidecar atomically, make the dataset hash mandatory, and clean up `.part` files on failure. |
| L7 | Low | Update the README status line. |
| L8 | Low | Add a content hash per split file to the manifest. |
| L9 | Low | Rename the `src` package (for example to `churn`), with `src/` as the layout root. |
| L10 | Low | State that the bootstrap intervals do not include training variance; optionally use repeated CV with a corrected resampled t-test (Nadeau–Bengio) for the model comparison. |
| – | (documented) | Fairness: subgroup metrics by `gender`, `SeniorCitizen` and `Contract`, and a decision on whether `gender` should be a feature at all. |

## 11. Final acceptance decision

| Mandatory criterion | Verified how | Status |
|---|---|---|
| Correct target, valid stratified split | recomputed from data files | ✅ |
| No data leakage | code review, scaler sample count, ID overlap, test-access order | ✅ |
| Appropriate algorithms and metrics | code and config review | ✅ |
| Cross-validated selection | code, `training_run.json` | ✅ |
| Reported metrics are real | independently recomputed (§5) | ✅ |
| Better than baseline | audit-computed baselines (§5) | ✅ |
| Complete pipeline persisted | bundle inspected: `preprocess` + `model` steps | ✅ |
| Model reloads, hash verified | sidecar hash recomputed; `load_model` executed | ✅ |
| Inference works independently | separate process; plain joblib/sklearn; no `src` reference in the pickle | ✅ |
| Feature schema consistent | `validate_model` checks; test suite | ✅ |
| Tests pass | 357 passed, 0 skipped, 96% coverage (executed) | ✅ |
| README, requirements, dataset attribution | reviewed | ✅ (no LICENSE file: M4) |
| Reproducible instructions | reviewed; fresh-environment run quoted from M7, **not re-run here** | ✅ (quoted evidence) |

All mandatory criteria are met. Seven Medium findings remain in inference
robustness, artifact provenance, calibration presentation, baseline reporting
and repository readiness.

## **Final status: PASS WITH OBSERVATIONS**

## 12. Improvements for an AI Engineer / AI FDE technical interview

Ordered by impact for an interviewer:

1. **Serve it.** Put a FastAPI `POST /predict` endpoint in front of `predict()`, with a Pydantic request schema generated from the bundle's feature schema. Add a `/health` endpoint that reports the model version and SHA, a Dockerfile, and a `docker compose up` one-liner in the README. FDE interviews weight "can a customer run this" heavily.
2. **CI badge plus lock file** (M5): a green GitHub Actions run that downloads the data and runs the whole suite.
3. **Decision economics.** Replace max-F1 with a cost-based threshold (offer cost vs customer lifetime value). Show a profit-vs-threshold curve and a "top-k% contact list" lift and gains chart. This answers the business question interviewers ask.
4. **Calibration and risk bands** (M7): calibrated probabilities, reliability plot, Brier score, then Low/Medium/High bands for the retention team.
5. **Explainability.** Use global permutation importance, plus per-customer SHAP (or LR coefficients) returned by the API as "top 3 reasons".
6. **Stronger model and an honest comparison.** Add `HistGradientBoostingClassifier`/LightGBM and a `DummyClassifier` baseline (M6). Compare models with a corrected repeated-CV test instead of only a test-set bootstrap.
7. **Input robustness** (M1, M2): range and out-of-distribution flags, a minimum-information policy, and a monitoring hook that logs input drift (PSI per feature) and unseen-category rates.
8. **Experiment tracking and registry.** Log runs to MLflow and register the packaged model. Move to a non-pickle format (skops or ONNX) and close the provenance gap (M3).
9. **Fairness section.** Subgroup recall and precision by gender, senior status and contract, with a short write-up on whether `gender` should be used.
10. **AI-engineering touch (optional, FDE-relevant).** An LLM-generated retention-note step that turns the top SHAP reasons into a short agent script, with a small eval set. Keep it clearly separated from the validated model.
11. **Presentation.** A one-page architecture diagram, a 2-minute "how to run" GIF, a `Makefile`/`justfile` (`make data train evaluate package test`), the licence file and the personal path removed (M4).

## 13. Resolution of the Medium findings

All seven Medium findings were fixed after the audit, as the owner asked. The
models were **not** retrained. Every result below was produced by executed code.

| ID | Fix | Where | Verified by |
|---|---|---|---|
| M1 | A row with more than `inference.max_missing_features` (3) missing features is rejected with `InvalidInputError`, naming the missing columns. The audit's "only `tenure` given" record is now refused ("18 of 19 features are missing"). | `configs/config.yaml`, `src/config.py`, `src/models/predict.py` | `test_more_missing_features_than_the_limit_is_an_error`, `test_nearly_empty_record_is_an_error`, `test_up_to_the_missing_limit_is_imputed` |
| M2 | Hard `inference.numerical_limits` (tenure 0–240, MonthlyCharges 0–1,000, TotalCharges 0–240,000) reject impossible values. A possible value outside the training range (tenure 0–72, MonthlyCharges 18.40–118.75, TotalCharges 0–8,684.80) is still scored, listed in the new `out_of_range_features` column and logged; e.g. `tenure=90` → `tenure=90 (training 0-72)`. | same, plus `numerical_ranges` and `input_policy` in the bundle (format **v2**) | `test_value_beyond_the_hard_limits_is_an_error` (3 cases), `test_value_outside_the_training_range_is_scored_and_reported`, config and validation tests |
| M3 | `evaluate.py` hashes each pipeline file **before** loading it and records `pipeline_sha256` per model in `evaluation_run.json`. `package_selected_model` raises `ProvenanceError` when the file on disk differs, or when the record has no hash. | `src/models/evaluate.py`, `src/models/train.py` | `test_refuses_a_pipeline_retrained_after_the_evaluation`, `test_refuses_a_record_that_does_not_pin_the_pipeline`, `test_pipelines_loaded_from_disk_are_pinned_by_hash`, real-artifact test |
| M4 | `LICENSE` (MIT, code and docs only; the dataset is excluded and attributed in the README). The local Windows path was removed from `PROJECT_CONTEXT.md`. | `LICENSE`, `docs/PROJECT_CONTEXT.md` | `git grep -i` for the username finds nothing in tracked files |
| M5 | GitHub Actions workflow: on every push it downloads the hash-pinned data, freezes the split and runs the whole suite with `--cov-fail-under=90`, so the real-data tests run instead of skipping; a weekly or manual job trains, evaluates, packages and runs the suite with the artifact tests. `requirements-lock.txt` pins the exact environment. `.gitattributes` added. | `.github/workflows/tests.yml`, `requirements-lock.txt`, `.gitattributes` | **Not run**: the repository has no GitHub remote yet. The lock file comes from the Windows environment (`pywinpty` marked Windows-only); its Linux install is unverified. |
| M6 | Two baselines, declared in `evaluation.baselines`, are scored out of fold on training and on the test split. They are reported in `baseline_comparison.csv`, `evaluation_run.json` and report §3.7, and never take part in the decision. | `src/models/evaluate.py`, `src/models/evaluation_report.py`, config | `test_baselines_are_scored_but_never_recommended`, `test_evaluated_scores_match_the_model_comparison` |
| M7 | The output column is renamed `churn_score`, and the docstrings, README and report say it is not a calibrated probability (mean test score 0.40 vs a 26.5% churn rate). Calibration remains future work, because it would change the evaluated model. | `src/models/predict.py`, README | renamed in every test |

Fixed alongside, because the CLI code was being edited anyway: **L1**. `--threshold`
outside (0, 1) is now an argparse usage error (exit 2), and a malformed CSV is
reported instead of raising a traceback (`test_out_of_range_threshold_is_a_usage_error`).

**Re-run results.**
- `scripts/evaluate_models.py` was re-run with the unchanged models (SHA-256 `a42f27fa…` RF, `66b89cfa…` LR, the hashes now pinned in the record). `model_comparison.csv`, `test_bootstrap_ci.csv`, `test_paired_differences.csv`, `oof_threshold_curves.csv` and all four figures are **byte-identical** to the committed ones. `evaluation_run.json` and `model_evaluation_report.md` only gained the new entries, plus one reworded "Not claimed" sentence for M7. The decision is unchanged: Random Forest at 0.50.
- Baselines on the test split: majority class ROC-AUC 0.500 / PR-AUC 0.265; Contract-only 0.737 / 0.414; LR 0.840 / 0.627; RF 0.843 / 0.650.
- `scripts/package_model.py` re-packaged the same RF pipeline as bundle v2. The README's five example customers give the same scores as before (0.710275, 0.106644, 0.635145, 0.087793, 0.848512).
- Full suite: **403 passed, 0 failed, 0 skipped** in 234 s, 96% line coverage of `src/` (357 before the fixes; +40 in `test_model_persistence.py`, +6 in `test_evaluation.py`).

**Still open:** the remaining Low findings (L2–L10). The old local path still
exists in earlier commits; removing it needs a history rewrite, which is easiest
before the first push. CI has not run.

**Status after the fixes:** PASS WITH OBSERVATIONS. No Critical, High or Medium
finding remains open in the code. M5 is implemented but stays unverified until
the workflow has run on GitHub.

## 14. Resolution of the Low findings

The owner asked for the remaining Low findings to be fixed (L1 was already
fixed in §13). Every result below comes from executed code.

| ID | Status | Fix | Verified by |
|---|---|---|---|
| L2 | fixed | `predict.canonical_category` maps a label that differs from a training label only in case, spacing or number format to the training spelling: `month-to-month` → `Month-to-month`, `  TWO   year ` → `Two year`, SeniorCitizen `1.0`/`yes` → `Yes`. A genuinely different label (`month to month`) is still reported as unseen. | `test_case_spacing_and_number_format_map_to_the_training_label` (5 cases), `test_a_genuinely_new_label_is_still_unseen` |
| L3 | fixed | The evaluation report has a new §3.8 that puts in-sample, CV and test ROC-AUC side by side: RF 0.885 / 0.848 / 0.843 (train − CV +0.037, test − CV −0.005); LR 0.849 / 0.846 / 0.840. The training report explains how to read the gap. No hyperparameter was changed: the test result already shows the CV estimate holds. | `test_report_shows_generalisation_when_the_training_record_exists` |
| L4 | fixed | When the tie-breaker, not ROC-AUC, picks the candidate, the training report now says so explicitly. This is the case for both models: 16 of 16 LR candidates and 169 of 216 RF candidates were tied. | training report §2–3 |
| L5 | fixed | Packaging (`build_model_bundle`, `save_model`, `package_selected_model`, `ProvenanceError`) moved from `train.py` (738 → 535 lines) to `src/models/persistence.py`. `python -m src.models.train --package` and `scripts/package_model.py` still work. | the whole persistence suite, now importing from `persistence` |
| L6 | fixed | (a) The old sidecar is deleted before the artifact is written, and the new one is written atomically, so a failed save can never leave a loadable pair with a stale hash. (b) `data.sha256` is mandatory and validated in the config, and `download()` refuses an empty hash. (c) A failed download removes its `.part` file. | `TestAtomicSave`, `test_dataset_hash_is_mandatory` (4 cases), new `tests/test_download_data.py` (4 tests, network mocked) |
| L7 | fixed in §13 | The README status line was updated in `35dea4c`. | – |
| L8 | fixed | The manifest records each split CSV's SHA-256, and `load_split` refuses an edited file (for example one flipped label) or a manifest without hashes. The CSVs are written with `\n` line endings so the hash is the same on every OS. | `test_edited_content_is_rejected`, `test_manifest_records_file_hashes`, `test_manifest_without_file_hashes_asks_for_a_refreeze` |
| L9 | **closed: kept by owner decision** | The owner decided (2026-12-08) to keep the `src` package and its file layout, which is their stated requirement. The name is unconventional but works (editable install, pytest `pythonpath`), so this is accepted, not a defect. | – |
| L10 | fixed | `paired_differences` adds Nadeau and Bengio's corrected resampled t-test, which the training report shows. Results for LR − RF over 15 folds: ROC-AUC t = −1.65, p = 0.121; PR-AUC t = −0.81, p = 0.433; every metric has p > 0.1, which confirms "no winner" from cross-validation. The evaluation report already stated that the bootstrap covers test-sampling noise only. | `test_corrected_t_test_matches_the_formula`, `test_corrected_t_test_is_nan_without_variation`, `test_paired_differences_add_the_corrected_test_only_when_asked` |

**Re-run results.** The whole pipeline was re-run: `prepare_data`, `train_models`, `evaluate_models`, `package_model`.
- `random_forest.joblib` and `logistic_regression.joblib` are **byte-identical**, so `evaluation_run.json` and every evaluation metric file and figure are unchanged.
- The training CSVs differ only in the wall-clock `fit_time` / `mean_fit_time` columns, checked column by column. Every score is identical.
- `split_manifest.json` gained the two file hashes, so `training_run.json` records the new manifest hash. The split itself (rows and IDs) is unchanged.
- `train.csv`/`test.csv` changed bytes only because of the line endings.
- `churn_model.joblib` was re-packaged from the same pipeline. Its bytes differ, as re-packaging always does (noted in Milestone 6), but its reference predictions match.
- Full suite: **434 passed, 0 failed, 0 skipped** in 249 s, 96% line coverage of `src/` (403 before these fixes).

**Status after the fixes:** PASS WITH OBSERVATIONS. No Critical, High or Medium
finding remains open, and every Low finding is fixed or, for L9, closed by the owner's decision to keep the `src` layout.
CI (M5) is still unverified until the workflow has run on GitHub.

## 15. History rewrite

The local path that M4 removed from `PROJECT_CONTEXT.md` was still in the earlier commits (§13).
On 2026-12-08, before any push, the history was rewritten so that no commit contains it. Only those
two lines of `PROJECT_CONTEXT.md` changed in each affected commit; the current files, authors, dates
and messages are unchanged. Every commit from the one that added `PROJECT_CONTEXT.md` onward has a
new hash. On 2026-12-09, still before the first push, the author and committer email of every
commit was set to the owner's GitHub noreply address, which changed every hash once more. The commit
hashes in this report refer to the final history: for example the audited commit is `014157c`
(originally `c05accb`) and the Medium fixes are `35dea4c` (originally `15ef9c4`).
