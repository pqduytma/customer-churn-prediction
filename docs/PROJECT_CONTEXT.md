# Project context: Customer Churn Prediction

Read this first when you resume work on this project, whether you are a person
or an AI assistant. It records what has been built, the decisions taken and
why, the rules the code follows, and what comes next.

*Last updated: 2026-12-14, after improvement 4 (testing priority 2: subgroup evaluation, Hypothesis property tests, Windows and newest-dependency CI, notebook smoke runs; done locally, not yet committed or run in CI). Improvement 3 (testing priority 1) is `5cb8d75`; full-pipeline CI and quality gate passed. Improvement 2 (refit check and calibration monitoring) is `4cd29e1`. Improvement 1 (calibration and risk bands) is `0800886`. Milestone 8 awaits approval.*

---

## 1. Goal and working agreement

**Goal:** a professional, reproducible, GitHub-ready binary classifier that
predicts whether an IBM Telco customer churns (`1` = churned, `0` = retained).
It is a portfolio project for a beginner-to-intermediate AI engineer.

**How the work is run** (the project owner's rules):

- There are 8 milestones. After each one: explain the implementation, list
  created and modified files, run the tests, report the real results, list
  outstanding issues, and **wait for approval before starting the next
  milestone**.
- **Never invent model results or claim tests passed without running them.**
  Every number in the docs comes from executed code.
- Commit and push only when the owner asks. All work is on `main`, which tracks
  `origin/main` on the public GitHub repository
  <https://github.com/pqduytma/customer-churn-prediction> (first pushed 2026-12-09).
  The history is public now: do not rewrite it.

## 2. Status

| Milestone | Status | Commit | Reports |
|---|---|---|---|
| 1. Project initialisation and dataset investigation | approved | `dfe4762`, restructured in `09242ad` | `docs/milestone_1_report.md`, `reports/data_investigation.md` |
| 2. Data cleaning, preprocessing and EDA | approved | `a58120a` | `docs/milestone_2_report.md`, `reports/data_cleaning.md` |
| 3. Feature engineering and leakage prevention | approved | `5440b4d` | `docs/milestone_3_report.md`, `reports/data_validation_report.md` |
| 4. Logistic Regression and Random Forest training | approved | `1c50856` | `docs/milestone_4_report.md`, `reports/model_training_report.md` |
| 5. Model evaluation and comparison | approved | `44c4015` | `docs/milestone_5_report.md`, `reports/model_evaluation_report.md` |
| 6. Model persistence and inference | approved | `59272f6` | `docs/milestone_6_report.md` |
| 7. Automated testing and documentation | approved | `c7269e8` | `docs/milestone_7_report.md`, `README.md` |
| 8. Final project audit | audit done (PASS WITH OBSERVATIONS); Medium findings fixed (`35dea4c`), Low findings fixed (`e7e00a7`), L9 closed by owner decision (`1db719b`); awaiting approval | `35dea4c` | `docs/milestone_8_audit_report.md` |
| After M8, improvement 1: calibration and risk bands | done; CI full-pipeline passed; not yet reviewed by the owner | `0800886` | `reports/calibration_report.md` |
| After M8, improvement 2: calibration limitations (refit check, monitoring) | done; CI full-pipeline passed; not yet reviewed by the owner | `4cd29e1` | `reports/calibration_report.md` §6, §9 |
| After M8, improvement 3: testing priority 1 (quality gate, behavioural tests, CLI tests, warnings as errors) | done; CI full-pipeline and quality gate passed; not yet reviewed by the owner | `5cb8d75` | README §13 |
| After M8, improvement 4: testing priority 2 (subgroup evaluation, property tests, Windows + newest-dependency CI, notebook smoke runs) | done locally, 662 tests pass; not committed; the new CI jobs have not run | - | `reports/subgroup_report.md`, README §9, §12, §13, §18 |

Other commits:
- `3e25d2f` added this file;
- `f2fd40f`, `ae5d0ba`, `a306e99`, `f7fc166` and `e2e6354` recorded the M4–M8 commit
  hashes here;
- `f76887c` summarised progress through M5; `014157c` reviewed the README and this file after M7;
- `7759e08` and `3e9b053` updated the cited hashes after the two history rewrites (§10, Housekeeping);
- `826d95d` moved CI to `actions/checkout@v7` and `actions/setup-python@v7` (Node 24).

Test suite after improvement 4 (2026-12-14): **662 passed, 0 failed, 0 skipped** in 350 s locally, 98% line coverage of `src/`, warnings as errors (Hypothesis "dev" profile, 100 examples per rule; the 13 property tests also passed with the "ci" profile, 300 examples). After improvement 3 (2026-12-13): 620 passed in 633 s, 98%. After improvement 2: 561 passed, 97%; after improvement 1: 523 passed, 96%. After the Milestone 8 fixes: 434 passed in 249 s; after Milestone 7: 357 passed, 96%.
On GitHub Actions, 2026-12-14, with the testing improvements (`5cb8d75`), warnings as errors:
- `tests` job, push run 49129009057: passed (the first CI run with warnings as errors).
- `full-pipeline` job, run by hand, 49178542968 (16 min): **620 passed, 0 skipped**, 98% coverage; its
  `tests` job 584 passed, 36 skipped (packaged-model and behavioural tests). **Quality gate: 17 of 17
  checks passed**, every compared metric unchanged (ROC-AUC 0.8433, PR-AUC 0.6502, recall 0.7914,
  precision 0.5211, ECE 0.0205, same model, threshold and band churn rates). Same 14 report files
  differ as before (`calibration_run.json` 7 lines); calibration report and CSVs byte-identical.

On GitHub Actions, 2026-12-13, with the refit check and monitoring (`4cd29e1`):
- `tests` job, push run 49082926080: 557 passed, 4 skipped, 97% coverage.
- `full-pipeline` job, run by hand, 49083784780 (14 min): **561 passed, 0 skipped**, 97% coverage; same
  test scores, calibrator and band edges; the refit check passed (the stage stops otherwise);
  `calibration_report.md` (refit-check section included) and the calibration CSVs byte-identical.
  `calibration_run.json` differed in 7 lines (3 before the refit check). `git diff --stat` does not show
  which; probably the Python version and full-precision refit-check values, since the report that rounds
  them matched exactly. Figures and training CSVs differ as before.

On GitHub Actions (Ubuntu, Python 3.12, `requirements-lock.txt`), 2026-12-13, with calibration (`0800886`):
- `tests` job, push run 49066354529: 519 passed, 4 skipped (the packaged-artifact tests), 96% coverage.
- `full-pipeline` job, run by hand, 49077817772 (12 min): **523 passed, 0 skipped**, 96% coverage; same
  test scores, same calibrator (slope 1.1061, intercept -0.9003) and band edges as committed;
  `calibration_report.md` and the three calibration CSVs byte-identical. `calibration_run.json` differed
  in 3 lines (the Python version 3.12.16 vs 3.12.10 is one; the job's `git diff --stat` does not show which
  the other two are, probably the recorded file hashes); figures and training CSVs differ as before.

Earlier, 2026-12-09, before the calibration was added:
- `tests` job, every push: 432 passed, 2 skipped, 96.32% coverage. The 2 skips are the
  packaged-artifact tests, because this job trains no model.
- `full-pipeline` job, run by hand three times: 48190408824 (v4/v5 actions, `3e9b053`),
  48194579065 (v7, `826d95d`) and 48326808759 (v7, `ce28977`, 9 min 6 s). Every run:
  **434 passed, 0 skipped**, 96% coverage, leakage audit 9 PASS / 1 WARN, the same selected
  hyperparameters and the same test scores as the committed ones (RF ROC-AUC 0.8433 / PR-AUC
  0.6502 at 0.50, 296 of 374 churners caught; LR 0.8396 / 0.6266 at 0.52).
Earlier counts: 336 after M6, 187 after M5, 156 after M4, 121 at `5440b4d`.

### Progress so far, in one paragraph per milestone

1. **Investigation:** 7,043 customers × 21 columns, 26.54% churn; `TotalCharges` is
   text with 11 blanks (all `tenure == 0`); `customerID` unique, so never a feature.
2. **Cleaning and EDA:** row-wise, logged cleaning (0 rows removed); EDA on the
   training split only; preprocessing as an sklearn `ColumnTransformer`.
3. **Features and leakage:** split frozen with a manifest (5,634 train / 1,409 test);
   test split guarded by `load_split`; leakage audit 9 PASS / 1 WARN / 0 FAIL; only
   `tenure_group` kept as an engineered feature.
4. **Training:** Logistic Regression (16 candidates) and Random Forest (216) selected
   by 5-fold CV on the training split; 15-fold CV ROC-AUC 0.8455 vs 0.8482, no
   winner declared; pipelines saved to `models/`.
5. **Evaluation:** thresholds from out-of-fold training predictions (LR 0.52, RF
   0.50), then one test-set pass. Test PR-AUC 0.627 vs 0.650, ROC-AUC 0.840 vs
   0.843. Random Forest @ 0.50 recommended by the pre-declared rule, on weak
   evidence (the gap is not reproduced out of fold); the models are practically
   equivalent.
6. **Persistence and inference:** `models/churn_model.joblib` bundles the complete fitted RF
   pipeline, threshold 0.50 and the training schema (no refit); a JSON sidecar holds metadata
   and the SHA-256, checked before unpickling. `predict()` applies the cleaning rules, imputes
   missing values, reports unseen categories and rejects invalid input.
7. **Testing and documentation:** `tests/test_integration.py` runs the whole workflow (raw CSV ->
   load -> validate -> split/audit -> train -> evaluate -> package -> reload -> predict) on synthetic
   data and on the real training customers; raw-row inference reproduces the evaluation exactly.
   +7 targeted unit tests; README rewritten (16 sections, dataset attribution). All README commands
   were re-run in a fresh environment: every regenerated output byte-identical except fit times.
8. **Audit:** PASS WITH OBSERVATIONS; every Medium and Low finding fixed or closed (§10).
9. **Calibration and risk bands (after M8):** a sigmoid of the score's log-odds, fitted on the same
   out-of-fold training scores that chose the threshold, turns `churn_score` into `churn_probability`
   (test: mean 26.9% vs 26.5% observed; ECE 0.136 -> 0.021; ROC-AUC unchanged). Four risk bands
   (Low < 10%, Medium to 28.9% = the calibrated threshold, High to 50%, Very high) hold on the test
   set at 3.6% / 18.5% / 35.2% / 66.0% churn. Bundle format v3.

## 3. Location and environment

- Repository: `customer-churn-prediction`, its own git repo. It is deliberately
  **separate** from an unrelated cat/dog MLOps repository on the same machine.
- Python **3.12.10** in `.venv` (the system default, 3.14, is not used).
- The importable package is named **`src`**: `from src.data.load_data import ...`.
  It is installed in editable mode (`pip install -e .`). pytest also has
  `pythonpath = ["."]`.
- Installed versions: pandas 2.3.3, numpy 2.5.5, scikit-learn 1.7.2, scipy 1.18.1,
  joblib 1.6.0, PyYAML 6.0.4, matplotlib 3.11.2, seaborn 0.13.2, pytest 8.4.2,
  pytest-cov 6.3.0, hypothesis 6.173.2 (test-only, improvement 4), notebook 7.6.6, nbconvert 7.17.2,
  ipykernel 7.4.0.
  `requirements.txt` holds version ranges, not exact pins.
- Not installed yet: XGBoost and MLflow. Both are optional extensions (XGBoost was offered in M4 and not added).

### Commands (Windows PowerShell, from the repo root)

```powershell
py -3.12 -m venv .venv
```
```powershell
.\.venv\Scripts\Activate.ps1
```
```powershell
pip install -r requirements.txt
```
```powershell
pip install -e .
```
```powershell
python scripts/download_data.py
```
```powershell
python scripts/investigate_data.py
```
```powershell
python scripts/clean_data.py
```
```powershell
python scripts/prepare_data.py
```
```powershell
python scripts/train_models.py
```
```powershell
python scripts/evaluate_models.py
```
```powershell
python scripts/package_model.py
```
```powershell
python scripts/predict.py --input new_customers.csv --output predictions.csv
```
```powershell
pytest --cov=src --cov-report=term-missing
```
```powershell
pytest -m integration
```

Each script does one job, listed here in run order:

| Script | What it does |
|---|---|
| `download_data.py` | Fetches the CSV and verifies its SHA-256 against the config. |
| `investigate_data.py` | Writes `reports/data_investigation.md`. |
| `clean_data.py` | Writes `data/processed/telco_churn_clean.csv` and `reports/data_cleaning.md`. |
| `prepare_data.py` | Freezes the train/test split, runs the leakage audit and writes `reports/data_validation_report.md`. It exits with code 1 if any check fails. |
| `train_models.py` | Milestone 4: selects, compares and fits both models on the training split (4 min 53 s on 16 cores in the M7 reproduction); writes `models/*.joblib`, `reports/metrics/`, `reports/model_training_report.md`. |
| `evaluate_models.py` | Milestone 5: thresholds from out-of-fold training predictions, then the one evaluation on the test split (51 s); writes `reports/model_evaluation_report.md`, `reports/metrics/model_comparison.csv` (+ bootstrap, OOF curves, `evaluation_run.json`) and 4 figures. Needs `models/*.joblib`. |
| `package_model.py` | Milestone 6: bundles the recommended pipeline + threshold + schema into `models/churn_model.joblib` and `.json`, with no refit. Needs the M4 and M5 outputs. |
| `predict.py` | Milestone 6: `--input customers.csv [--output predictions.csv] [--model path] [--threshold t]`; exit code 2 on invalid input or an unusable model. |

To re-execute a notebook:

```powershell
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 notebooks/03_feature_engineering.ipynb
```

Notebook 03 takes a few minutes because it runs cross-validation.

## 4. Repository map

```
configs/config.yaml            single source of truth: paths, URL + SHA-256, schema/roles, seed,
                               split, preprocessing, feature_engineering, training (grids, CV,
                               selection rule), evaluation (threshold policy, bootstrap, decision rule),
                               calibration (method, comparisons, cross-fitting, bins, risk bands,
                               drift tolerance, recalibration minimum), quality_gate (floors, max drop),
                               subgroups (columns, tenure band edges, min churners to judge),
                               inference (artifact name, model, threshold, reference rows)
pyproject.toml                 package `src` (editable install); pytest settings and `integration` marker
src/config.py                  load_config / get_config -> frozen ProjectConfig (validated)
src/data/load_data.py          load_raw_data (na_filter=False: blanks stay visible), file_sha256
src/data/validate_data.py      raw-data checks (errors/warnings) + post-split leakage audit (audit_split)
src/data/profile_data.py       column_overview, target_distribution, duplicate_summary, ...
src/data/clean_data.py         clean_raw_data (logged, row-wise), check_clean_data, split_features_target
src/data/split_data.py         split_train_test (stratified, seeded) -> DataSplit
src/data/prepare_data.py       prepare_train_test, save_split, load_split (test guarded), manifest
src/features/feature_engineering.py  ChurnFeatureEngineer + ENGINEERED_FEATURES catalogue
src/features/preprocessing.py  build_preprocessor (ColumnTransformer), build_feature_pipeline
src/visualization/eda.py       churn_rate_by, cramers_v, tenure_bands, plot_* helpers, palette
src/models/train.py            candidate_grid, build_model_pipeline, cross_validate_pipelines, select_candidate,
                               paired_differences (+ corrected_resampled_t_test), run_training,
                               save_training_outputs, main (--package delegates to persistence)
src/models/persistence.py      M6/M8: build_model_bundle, save_model, model_metadata, package_selected_model,
                               resolve_evaluated_model (provenance-checked), read/check_calibration_record,
                               ProvenanceError, package_main
src/models/calibrate.py        after M8: fit_sigmoid, cross_fitted_probabilities, calibration_metrics,
                               reliability_table, wilson_interval, resolve_risk_bands, risk_band_table,
                               calibration_fit, drift_reasons, refit_check, run_calibration,
                               save_calibration_outputs, main
src/models/calibration_report.py  render/write reports/calibration_report.md
src/models/monitor.py          improvement 2: read_labels, check_calibration, recalibrate, adjust_to_churn_rate,
                               rebase_risk_bands, CLI main (check / recalibrate / adjust)
src/models/quality_gate.py     improvement 3: read_snapshot, absolute_checks, baseline_checks, run_gate,
                               summary_markdown, CLI main (exit 0 pass / 1 fail)
src/models/subgroups.py        improvement 4: tenure_bands, group_masks, group_metrics (Wilson / Hanley-McNeil /
                               Wald intervals), judge (decision differences vs calibration drift), run_subgroups,
                               plot_subgroups, save_subgroup_outputs, main
src/models/subgroup_report.py  render/write reports/subgroup_report.md
src/models/training_report.py  render/write reports/model_training_report.md
src/models/evaluate.py         classification_metrics, threshold_curve, select_threshold, out_of_fold_probabilities,
                               bootstrap_metrics, decide, run_evaluation, plot_*, save_evaluation_outputs, main
src/models/evaluation_report.py  render/write reports/model_evaluation_report.md (business answers computed)
src/models/predict.py          load_model (SHA-256 check, then unpickle), validate_model, prepare_input,
                               apply_calibration, assign_risk_bands, predict, predict_one, CLI main;
                               errors InvalidInputError, ModelIntegrityError, ModelValidationError
scripts/                       download_data, investigate_data, clean_data, prepare_data, train_models,
                               evaluate_models, calibrate_model, evaluate_subgroups, package_model, predict,
                               monitor_calibration, check_model_quality (thin wrappers)
notebooks/                     01_data_exploration, 02_data_preprocessing, 03_feature_engineering
                               (all executed, outputs saved; exploration only, nothing imports them)
tests/                         662 tests: one file per area + test_integration.py (end-to-end workflow)
                               + test_properties.py (Hypothesis); conftest builds a synthetic raw frame from
                               the real schema and sets the Hypothesis profiles (dev 100 / ci 300 examples)
reports/                       data_investigation.md, data_cleaning.md, data_validation_report.md,
                               model_training_report.md, model_evaluation_report.md, calibration_report.md,
                               subgroup_report.md,
                               figures/ (01_*, 02_01..02_14, 03_*, confusion_matrix, roc_curve,
                               precision_recall_curve, threshold_analysis, calibration_reliability,
                               risk_bands, subgroup_metrics): 25 PNGs
docs/                          milestone_1..7_report.md, this file
README.md                      18 sections: overview ... future work, calibration and testing in brief; real commands and results
data/raw/                      downloaded CSV (git-ignored)
data/processed/                clean CSV, train.csv, test.csv (git-ignored);
                               split_manifest.json (committed)
models/                        logistic_regression.joblib, random_forest.joblib (git-ignored, from train_models.py);
                               churn_model.joblib + churn_model.json (git-ignored, from package_model.py)
reports/metrics/               M4: search_<model>.csv, cv_fold_scores.csv, cv_summary.csv,
                               cv_paired_differences.csv, training_run.json
                               M5: model_comparison.csv, test_bootstrap_ci.csv, test_paired_differences.csv,
                               oof_threshold_curves.csv, evaluation_run.json
                               after M8: calibration_comparison.csv, calibration_reliability.csv,
                               risk_bands.csv, calibration_run.json
                               improvement 4: subgroup_metrics.csv, subgroup_run.json
.github/workflows/             tests.yml: tests (Ubuntu + Windows, every push), latest-deps and full-pipeline
                               (weekly/manual); notebooks.yml: notebooks 01-02 weekly, 03 on manual runs
```

Tests per file: `test_model_persistence` 253, `test_calibration` 56, `test_evaluation` 44, `test_training` 40, `test_preprocessing` 37,
`test_model_behaviour` 32, `test_subgroups` 29, `test_quality_gate` 23, `test_monitor` 22, `test_properties` 13,
`test_data_validation` 25, `test_load_data` 17, `test_clean_data` 16, `test_integration` 16, `test_prepare_data` 14,
`test_eda` 8, `test_leakage_audit` 8, `test_profile_data` 5, `test_download_data` 4.

## 5. The data

- **Source:** IBM `telco-customer-churn-on-icp4d`, file `Telco-Customer-Churn.csv`.
  It is 970,457 bytes, SHA-256 `16320c9c…5e91` (the full value is in the config).
- **Shape:** 7,043 rows × 21 columns.
- **Target:** `Churn` Yes/No, with 1,869 churned (**26.54%**).
- **Column roles** (declared in the config; the config loader rejects the
  identifier or the target if they are listed as features):
  - **Identifier:** `customerID`. It is unique for every row, so it is
    **excluded from features** and kept only for traceability.
  - **Numerical:** `tenure`, `MonthlyCharges`, `TotalCharges`.
  - **Categorical (16):** `gender`, `SeniorCitizen`, `Partner`, `Dependents`,
    `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`,
    `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`,
    `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`.

**Raw-data facts** (verified in code):

- **`TotalCharges` is text**, because 11 cells are `" "`. Those 11 are exactly
  the customers with `tenure == 0`.
- **No other missing values.** There are no exact duplicates and no duplicate IDs.
- **22 rows (42 involved, in 20 groups) match another row in every column
  except `customerID`.** All of them have `tenure == 1`. They are distinct
  customers, so they are kept.
- **`SeniorCitizen` is stored as 0/1**; every other binary column uses Yes/No.
- **"No internet service" / "No phone service" are structural levels.** They
  match `InternetService == "No"` / `PhoneService == "No"` exactly.
- **`TotalCharges` ≈ `tenure × MonthlyCharges`** (correlation 0.9996).

**Frozen split** (`data/processed/split_manifest.json`, created with
`train_test_split(test_size=0.20, random_state=42, stratify=y)`):

| Set | Rows | Churned | Churn rate |
|---|---:|---:|---:|
| train | 5,634 | 1,495 | 26.54% |
| test | 1,409 | 374 | 26.54% |

## 6. Key decisions and why

| Decision | Reason |
|---|---|
| Load the raw file with `na_filter=False` | blanks stay as text and stay visible to validation; pandas never invents NaN |
| Raw validation has two severities, **error** and **warning** | errors mean "not the dataset we expect", so stop; warnings are known quality issues that cleaning handles |
| An exact duplicate row is a warning, not an error (changed in M2) | cleaning can drop the copy with a logged count. An ID shared by *different* rows is still an error |
| Cleaning uses only **row-wise, deterministic** rules and runs before the split | it learns no statistic, so it cannot leak; a test shows cleaning a subset gives the same rows as cleaning everything |
| Blank `TotalCharges` with `tenure == 0` becomes **0.0** | the customer has not been billed yet, so 0.0 is the true value, not an estimate. A blank on a billed customer would stay NaN for the training-fitted imputer |
| `SeniorCitizen` 0/1 becomes No/Yes and is treated as categorical | it is a flag, not a quantity |
| Every cleaning step is logged with its row count and reason | nothing is discarded silently. On the real data, 0 of 7,043 rows were removed |
| EDA uses the **training split only** | analysis that shapes modelling choices must not see test rows |
| Preprocessing is a `ColumnTransformer` inside a `Pipeline`: median imputation + `StandardScaler` for numbers; most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")` for categories | all learned statistics are fitted on `X_train` only, and unseen categories become all-zero columns instead of errors |
| The one-hot encoder does not drop a reference level | with `handle_unknown="ignore"`, a dropped level would look the same as an unseen one; the regularised models cope with the redundant column |
| `ChurnFeatureEngineer` is **stateless** and is the first pipeline step | it learns nothing in `fit` and is never given the target, so training and inference compute features identically |
| Enabled engineered features: only **`tenure_group`** (bands 0-12 … 49-60, 61+), plus collapsing the "No … service" levels to "No" | in train-only repeated 5-fold CV (15 paired folds), only `tenure_group` helped logistic regression: **+0.0019 ROC-AUC, better in 11/15 folds**. `monthly_charge_change`, `contract_months`, `is_auto_payment` and `addon_service_count` were neutral or negative, so they stay implemented and tested but switched off. Random Forest gained from none of them. All effects are tiny next to the fold spread (SD ≈ 0.012) |
| The split is frozen once, with a manifest of ID fingerprints | no later script can silently re-draw it, and tampering is detected |
| `load_split("test")` raises `HeldOutTestAccessError` unless `final_evaluation=True` | keeps the test set isolated until the final evaluation. It is a convention that prevents accidents, not security |
| Model selection on the training split only: stratified 5-fold, best mean ROC-AUC, candidates within one standard error tied, tie broken by F1 at 0.5 (M4) | ROC-AUC is threshold-free, so it judges ranking; it barely reacts to `class_weight`, so the F1 tie-breaker is what chooses class weighting on evidence |
| Both models compared on identical repeated 5-fold × 3 folds (M4) | per-fold scores pair up, so differences are measured on the same rows; folds are not independent, so fold counts show consistency, not significance |
| `class_weight="balanced"` for both selected models (M4) | same ROC-AUC as unweighted, but recall at 0.5 rises from ≈0.5 to ≈0.79; probabilities are shifted up, so they are not calibrated |
| Logistic Regression `C=0.01`, engineering on; Random Forest 200 trees, `max_depth=8`, `min_samples_leaf=10`, engineering off (M4) | chosen by the rule above; all 16 LR and 169/216 RF candidates were tied on ROC-AUC, so these parameter choices are weakly supported and sit at the cautious end of each grid |
| No model declared better after M4 | RF's CV ROC-AUC edge (0.0027, 12/15 folds) is a quarter of the fold SD; the held-out test decides in M5 |
| Thresholds chosen from out-of-fold training predictions (`cross_val_predict`, 5-fold) with policy `max_f1`; recall-target (≥80%) and 0.5 also reported (M5) | test labels never choose a threshold; a test flips the test labels and checks the thresholds do not move |
| Model-choice rule declared in the config before the test run: PR-AUC, paired bootstrap interval must exclude 0, else prefer Logistic Regression (M5) | prevents fitting the recommendation to the test result; applied as written |
| Recommendation: **Random Forest at threshold 0.50** (M5) | test PR-AUC 0.650 vs 0.627, paired interval [−0.041, −0.007]. **Weak evidence:** out-of-fold training PR-AUC has the opposite order (LR 0.6580 vs RF 0.6569); every other metric shows no clear difference. The models are practically equivalent; LR at 0.52 is a defensible alternative |
| Model colours in evaluation figures: Logistic Regression = aqua `#00b894` (solid), Random Forest = yellow `#f2a600` (dashed) (M5) | validated pair; avoids the blue/orange already meaning Retained/Churned; line style keeps identity without colour |
| Deployable artifact = dict bundle of the **whole** fitted pipeline + threshold + schema + reference rows, packaged from the evaluated pipeline without refitting (M6) | preprocessing can never be separated from the classifier; the threshold travels with the model; load re-scores reference rows to prove behaviour is unchanged |
| SHA-256 in a JSON sidecar, checked **before** unpickling; scikit-learn version mismatch refused by default (M6) | pickles can run code and are version-bound; the check stops corrupted or swapped files, not a determined attacker (keep `models/` trusted) |
| Missing values allowed and imputed; invalid values and missing columns rejected; unseen categories scored and reported (M6) | mirrors training: the imputers and `handle_unknown="ignore"` were built for this; garbage input fails loudly with every problem listed |
| Probabilities stay uncalibrated (M6); **superseded after M8**: a separate sigmoid calibrator on top of the unchanged pipeline | the M6 objection was that calibrating would change the evaluated model. A strictly increasing map fitted on the out-of-fold training scores leaves the pipeline, the ranking and every prediction unchanged, so the objection no longer applies |
| Calibration method = sigmoid (Platt on log-odds), fixed in the config before the test read; isotonic and the raw score only reported (after M8) | strictly increasing, so ROC-AUC/PR-AUC and decisions cannot move; 2 parameters leave very little room to overfit 5,634 rows. Isotonic had a slightly lower test ECE (0.014 vs 0.021) but ties cut test PR-AUC 0.650 -> 0.631 |
| Risk band edge "High" = the decision threshold calibrated (0.289), decided on the raw score (after M8) | "High or Very high" equals `churn_prediction == 1` by construction, so the team never sees a flagged customer in a low band. Other edges (10%, 50%) are business choices in the config |
| Calibration drift tolerance: gap ±0.02 and slope 0.8–1.25, flagged only when also statistically clear; one rule for the refit check and for monitoring (after M8, improvement 2) | the numbers are judgement calls, kept in the config; requiring a clear interval stops a small batch triggering a refit by chance |
| Recalibration writes a new artifact and never overwrites the one it read; pipeline, threshold and decisions unchanged (improvement 2) | replacing the production model stays a deliberate, reviewable step |
| CI quality gate: absolute floors (test ROC-AUC 0.80, PR-AUC 0.60, ECE 0.05) plus at most a 0.01 fall vs the committed metrics; reads only the two run records (improvement 3) | a retrain could get worse and CI would still pass, since `git diff --stat` never fails; the gate turns reading logs by hand into a check. Limits are judgement calls below the current results |
| Behavioural tests on made-up customers with a 0.02 tolerance and 0.10 minimum effects (improvement 3) | checks what the model learned without reading the test split; tolerances set after measuring the committed model (worst rise +0.008, smallest effects 0.159 and 0.26), and proven to fail on a reversed model (22 of 22 directional tests) |
| Subgroup evaluation on out-of-fold **training** predictions, cross-fitted calibration, never the test split (improvement 4) | the test split was already read twice; OOF scores are honest (each customer scored by a fold model that never saw them) and four times as many, so intervals are narrower. Recomputed scores must reproduce the evaluation record exactly |
| Subgroup findings in two kinds: calibration drift (the refit-check / monitoring rule) vs recall/precision intervals that exclude the whole-split value (improvement 4) | with one threshold and different churn rates, recall and precision *must* differ while calibration holds; reporting them as one "flag" would read base-rate differences as defects. Groups need >= 30 churners and non-churners to be judged |
| Property-based tests with Hypothesis, test-only dependency, `deadline=None`, 100 examples locally / 300 in CI (improvement 4) | rules that must hold for every input (score or `InvalidInputError`; calibrator increasing; bands tile 0-1 and match the threshold) are cheaper to state than to enumerate; they found 4 real problems on the first runs |
| A record in a list of dicts that lacks a column is rejected, like the same record alone (improvement 4) | it used to borrow the column from the batch and be scored with the value imputed, so the result depended on its neighbours. Missing *values* (None, blank) are still imputed. A behaviour change, made for consistency with the input policy; the owner may reverse it |
| `prepare_input` builds the frame with `dtype=object` (improvement 4) | every cell is converted one by one by the project's own rules, so inference added nothing; it crashed on integers beyond float range |
| `tests` CI job on Ubuntu and Windows; weekly `latest-deps` job on the newest versions `requirements.txt` allows (Python stays 3.12); notebooks 01-02 weekly, 03 on manual runs, executed to a temp folder (improvement 4) | development is on Windows; a library release should fail a non-blocking weekly job before the lock is bumped; notebooks are not imported by anything, so only running them shows they still work |
| `filterwarnings = ["error"]` (improvement 3) | the suite was warning-free; pinned dependencies mean a third-party warning only arrives with a deliberate upgrade, the right moment to see it |
| Chart colours: Retained = blue `#257de0`, Churned = orange `#f47230`, used consistently; correlations use a blue–grey–red diverging scale | follows the dataviz reference palette; the colours never swap between charts |

## 7. Leakage audit (Milestone 3)

The result is **PASSED: 9 PASS, 1 WARN, 0 FAIL**. The full report is in
`reports/data_validation_report.md`.

- **PASS:**
  - identifier and target are excluded from `X`
  - no shared rows or customer IDs between train and test
  - test share is 0.2001
  - churn rate is 26.54% in all, train and test
  - the split is reproducible
  - target-leakage screen: the strongest single feature, `Contract`, has
    univariate AUC 0.740, against a 0.95 threshold
  - engineered features are built only from input columns
  - the scaler was fitted on 5,634 rows, the training size, not 7,043
- **WARN:** 13 test rows (0.92%) match a training row from a *different*
  customer. Their labels agree only 53% of the time, so they don't give the
  model the answer. They are kept and documented.
- **Residual risk:** the data is a single snapshot. For churners, `tenure` and
  `TotalCharges` stop at the month they left. This is inherent to the data, not
  a pipeline leak.

## 8. Rules the code follows (keep them in every later change)

1. **Never fit anything on test data.** Model selection, tuning and feature
   selection use **cross-validation on the training split** only. Read the
   training data with `load_split("train")`. Call
   `load_split("test", final_evaluation=True)` only in `src/models/evaluate.py`.
   The final evaluation is done (M5); later milestones must not re-tune
   anything on the test split.
2. **Every learned transformation lives inside the sklearn `Pipeline`.** Build
   models as `Pipeline(build_feature_pipeline(config).steps + [("model", estimator)])`.
3. **Use `config.random_seed` (42)** for every source of randomness: models, CV
   splitters, any sampling.
4. **Settings live in `configs/config.yaml`** and are read through `get_config()`;
   nothing is hard-coded. Add new sections the same way: a frozen dataclass
   in `src/config.py`, a validated `_require`, and a test.
5. **Reusable code goes in `src/`, with tests.** Notebooks only call it and
   interpret the results.
6. **Report only executed results.** When a test fails, say so and show the output.
7. **The test suite never reads the real held-out test split.** End-to-end
   tests use synthetic data, a stand-in split carved from the training split
   (`test_evaluation.py`), or the real training customers only
   (`test_integration.py`).
8. **New customers are scored only through `src.models.predict`.** `load_model`
   verifies and validates the artifact, and `prepare_input` applies the cleaning
   rules and the exact training schema. Do not call `pipeline.predict_proba` on
   raw records (see §9).
9. **Docs quote executed runs.** When outputs change, re-run the commands and
   update README §11–§13, the milestone report and this file together.

## 9. Ready-made APIs (Milestone 6 onwards)

```python
from src.models.predict import load_model, predict, predict_one

model = load_model()                        # models/churn_model.joblib, verified + validated
predict(new_customers, model)               # DataFrame/dict/list -> score, calibrated probability,
                                            # risk band, class, label, flags
```

Lower-level access to the evaluated pipeline, for analysis only:

```python
import joblib
import json

from src.config import get_config

config = get_config()
pipeline = joblib.load(config.models_dir / "random_forest.joblib")      # recommended model
record = json.loads((config.reports_dir / "metrics" / "evaluation_run.json").read_text())
threshold = record["models"]["random_forest"]["thresholds"]["selected"]  # 0.50, fixed on training data
proba = pipeline.predict_proba(X)[:, 1]   # X: CLEANED features, e.g. from load_split("train")
is_churn_risk = proba >= threshold
```

- The bare pipeline expects **cleaned** features: `SeniorCitizen` as No/Yes and
  `TotalCharges` numeric. Given raw CSV rows (`SeniorCitizen` 0/1), it does
  **not** raise; it silently returns different probabilities. On the first 20
  raw customers the gap was up to 0.032 compared with `predict()` (checked
  2026-12-08). `predict()` applies the cleaning rules first, so use it for new
  customers.
- `customerID` is dropped by the ColumnTransformer, and unseen categories
  become all-zero one-hot columns.
- `python scripts/train_models.py` rebuilds `models/*.joblib`; `python
  scripts/evaluate_models.py` re-runs the evaluation (deterministic: the metric
  files are byte-identical across runs).
- The bare pipeline's scores are **not calibrated** (balanced class weights). `predict()` returns
  both: `churn_score` (raw) and `churn_probability` (the packaged sigmoid applied to it), plus `risk_band`.
  For the bare pipeline, apply `apply_calibration(record["calibrator"], proba)` with the record in
  `reports/metrics/calibration_run.json`.

## 10. Milestone notes and open items

- **Milestone 4 (approved; details in `docs/milestone_4_report.md` and `reports/model_training_report.md`):**
  - Selection: stratified 5-fold on train; best mean ROC-AUC, ties within one
    SE broken by F1. Comparison: identical repeated 5-fold × 3 for both models.
  - Selected LR: engineering on, `C=0.01`, `class_weight="balanced"`.
    Selected RF: engineering off, 200 trees, `max_depth=8`, `min_samples_leaf=10`,
    `class_weight="balanced"`.
  - 15-fold CV ROC-AUC: LR 0.8455 ± 0.0121, RF 0.8482 ± 0.0116 (RF higher in
    12/15 paired folds, mean gap 0.0027). **No winner declared**; M5 decides.
  - `class_weight` changes recall/precision at 0.5, not ROC-AUC.
  - XGBoost not added (not installed); can be added later as another `estimator` entry.
  - Selected candidates' CV scores are slightly optimistic (selection bias); the test set is the unbiased check.
- **Milestone 5 (approved; details in `docs/milestone_5_report.md` and
  `reports/model_evaluation_report.md`):**
  - Test set (1,409 customers, 374 churned), selected thresholds LR 0.52 / RF 0.50:
    ROC-AUC 0.840 / 0.843, PR-AUC 0.627 / 0.650, recall 0.757 / 0.791,
    precision 0.516 / 0.521, F1 0.614 / 0.629, accuracy 0.747 / 0.752
    (majority baseline 0.735).
  - Clear paired differences only for PR-AUC and recall at the selected
    thresholds; the recall gap is mostly the threshold difference (at 0.5:
    296 vs 293 churners caught).
  - Recommended Random Forest @ 0.50 by the pre-declared rule, flagged as weak
    evidence (not reproduced out of fold).
  - The evaluation was run twice (second run only to regenerate corrected report
    wording); metric files byte-identical.
- **Milestone 6 (approved; details in `docs/milestone_6_report.md`):**
  - Artifact: RF pipeline + threshold 0.50 + schema, 3.77 MB; SHA-256 in `churn_model.json`.
  - Re-packaging changes the bytes (pickle memo sharing), not the predictions.
  - Decided: no calibration, no risk bands; probability documented as an uncalibrated score.
  - Open: optional calibration; optional non-pickle format (skops/ONNX); LR `tenure_group` vs
    imputed `tenure` can disagree when tenure is missing (not used by the deployed RF).
- **Milestone 7 (approved; details in `docs/milestone_7_report.md`):**
  - `tests/test_integration.py` runs the whole workflow (load -> ... -> predict) on synthetic data and on the
    real training customers only (the suite never reads the real test split); `pytest -m integration`.
  - README rewritten (16 sections, attribution: IBM repo, Apache-2.0, archived 2024-07-22, CSV licence unstated).
  - Fresh-environment reproduction: all README commands exit 0; outputs byte-identical except fit times.
  - Requirement-to-test traceability table in `docs/milestone_7_report.md` §2.
  - Fresh copy used for the reproduction: the session scratchpad, not part of the repo (safe to delete).
  - The README/context review after approval corrected the reproduction counts: 22 figures
    (4 regenerated) and 12 of 17 text outputs identical. The earlier "23"/"13" counted `.gitkeep`.
- **Milestone 8 (committed `35dea4c`, awaiting approval; details in `docs/milestone_8_audit_report.md`):**
  - Verdict: PASS WITH OBSERVATIONS, 0 Critical, 0 High, 7 Medium, 10 Low. Held-out metrics were
    independently recomputed and match.
  - Fixed (Medium): M1 a row with more than `inference.max_missing_features` (3) missing features is rejected;
    M2 hard `inference.numerical_limits` reject impossible values, and values outside the training range
    are scored but listed in `out_of_range_features`; M3 `evaluation_run.json` records each evaluated
    pipeline's SHA-256 and packaging raises `ProvenanceError` on a mismatch; M4 `LICENSE` (MIT, code only)
    and the local path removed from this file; M5 `.github/workflows/tests.yml` and `requirements-lock.txt`;
    M6 baselines (`majority_class`, `contract_only`) in the evaluation, `baseline_comparison.csv`;
    M7 the output column is `churn_score` (was `churn_probability`).
  - Bundle format is now **version 2** (input policy + training ranges); v1 artifacts are refused.
  - The evaluation was re-run for M3/M6 (models unchanged): all earlier metric files and figures are
    byte-identical; `evaluation_run.json` and the evaluation report only gained the new entries.
  - M5 verified on 2026-12-09: both CI jobs passed on GitHub (§2). The lock file, produced on Windows
    (`pywinpty` is marked Windows-only), installs cleanly on Ubuntu.
  - Low findings fixed after that (audit §14): L2 category labels normalised to the training spelling;
    L3 generalisation table in the evaluation report (§3.8); L4 the training report says when the
    tie-breaker chose; L5 packaging moved to `src/models/persistence.py`; L6 atomic sidecar, mandatory
    `data.sha256`, no `.part` leftovers; L8 split CSV hashes in the manifest, checked by `load_split`;
    L10 corrected resampled t-test in the CV comparison (all p > 0.1). The pipeline was re-run end to
    end: both model files byte-identical, scores unchanged, only fit times differ.
  - **L9 closed by owner decision (2026-12-08): keep the `src` package and layout.** Do not propose
    renaming it again.
  - Open: a non-pickle format and a fairness review remain future work (calibration is now done, below).
- **After M8, improvement 1: calibration and risk bands (2026-12-13; `0800886`; details in
  `reports/calibration_report.md`):**
  - New stage `scripts/calibrate_model.py` between evaluation and packaging. It recomputes the
    out-of-fold training scores, checks they reproduce `evaluation_run.json` (confusion counts exact,
    AUCs to 1e-12), fits the sigmoid on them (slope 1.1061, intercept -0.9003), resolves the bands,
    and only then reads the test split, **a second time after M5**, to report. Nothing feeds back.
  - Training, cross-fitted: Brier 0.158 -> 0.135, ECE 0.134 -> 0.007, mean 0.399 -> 0.265 (observed 0.265).
    Test: Brier 0.160 -> 0.136, ECE 0.136 -> 0.021, mean 0.402 -> 0.269 (observed 0.265),
    ROC-AUC 0.8433 and PR-AUC 0.6502 unchanged; all 10 test bins inside the 95% Wilson interval.
  - Bands on the test set: Low 37% of customers / 3.6% churn, Medium 23% / 18.5%, High 18% / 35.2%,
    Very high 22% / 66.0%; High + Very high = the 568 flagged customers, 0 disagreements.
  - Bundle format **v3** (`calibration`, `risk_bands`); v2 artifacts are refused. Packaging refuses a
    calibration record made for another pipeline, threshold or evaluation run. `predict()` adds
    `churn_probability` and `risk_band`; a `threshold` override changes `churn_prediction` only.
  - The re-packaged artifact's scores are unchanged (README examples identical to 6 decimals).
  - `tests/conftest.py` now forces matplotlib's `Agg` backend: the Tk backend intermittently failed on
    Windows when many figures were drawn in one session (seen once in the integration tests).
  - CI: the `full-pipeline` job now runs `calibrate_model.py` before packaging; run 49077817772 passed (see §2).
- **After M8, improvement 2: the calibration limitations (2026-12-13).** The three
  limitations were related (all ask whether the probabilities hold on customers the calibrator never
  learned from). What was done about each:
  - *Fold models vs final model* - **resolved on training data.** `refit_check` rebuilds the situation
    one level down (calibrator from inner OOF scores, model refitted on the outer 80%, scored on the
    outer 20%); the stage stops if it drifts beyond `calibration.tolerance`. Result: mean 26.64% vs
    26.54% observed, slope 0.996 [0.935, 1.056], intercept -0.010, ECE 0.0075; the fold calibrators
    agree (slope 1.099-1.119). Approximation: 64% -> 80% rows, not 80% -> 100%. Adds ~40 s to the stage.
  - *Tied to the 26.5% churn rate* - **handled, cannot be removed** without future data.
    `scripts/monitor_calibration.py` (`src/models/monitor.py`): `check` on labelled new customers (exit
    0 OK / 3 refit / 2 error), `recalibrate` (refit on >= 500 customers / 50 churners, new artifact),
    `adjust --churn-rate` (intercept + logit(new) - logit(base); exact under label shift only). The
    calibrator now stores `base_churn_rate` (0.2654). Never run on real new customers: none exist.
    Smoke test on the real model: `adjust --churn-rate 0.30` moves the High edge 0.289 -> 0.325, raises
    every probability, changes no score or decision; writing over the source artifact is refused.
  - *Test split read twice* - **cannot be undone**; it now carries less weight, since the refit
    conclusion rests on training data and the monitoring check is how fresh data gets used.
  - Calibrator, bands and every earlier calibration output byte-identical after the change; only
    `calibration_run.json` (new `refit_check`, `base_churn_rate`) and the report changed.
  - Test fixture change: the synthetic calibration data was ~6% signal plus 15% random label flips
    (ROC-AUC 0.55), too weak for a fold-level calibrator (it fitted a negative slope). Labels are now
    drawn from a smooth churn probability (ROC-AUC ~0.75). A monitoring test asserts only the level
    after recalibration, because a slope estimated from ~240 churners is noisy (one batch gave 0.77).
- **After M8, improvement 3: testing priority 1 (2026-12-13).** From an analysis of the
  test suite: line coverage was 97%, so the gaps were in kinds of testing. Done:
  - *Model quality gate* (`src/models/quality_gate.py`, `scripts/check_model_quality.py`, config
    `quality_gate:`): last step of the `full-pipeline` job (`if: !cancelled()`), against the committed
    `evaluation_run.json` / `calibration_run.json` copied to `$RUNNER_TEMP/baseline` before training.
    17 checks; all pass on the committed outputs, locally and in CI run 49178542968 (2026-12-14).
  - *Behavioural tests* (`tests/test_model_behaviour.py`, 32): contract, tenure and support services
    move the score the expected way on 6 made-up profiles; gender, customer ID, batch and row order
    invariance; score -> probability -> band consistency. On a reversed model all 22 directional
    tests fail; gender and invariance tests (10) still pass, as they should. Skip without a model.
  - *CLI tests* for `train`, `evaluate`, `calibrate` `main()` (4 tests, monkeypatched to the existing
    synthetic runs in temp folders), closing most of the uncovered lines.
  - *Warnings are errors* (`pyproject.toml`).
  - Probed, no change needed: empty input rejected with a clear message; an Excel CSV with a UTF-8 BOM
    reads correctly; 1 customer scores in 55 ms, 10,000 in 2.8 s. Duplicate customer IDs pass through
    silently: a policy decision for the owner (priority 3, item 11).
  - Remaining proposals (priority 2-3): subgroup evaluation on OOF training predictions, Hypothesis
    property tests, Windows and newest-dependency CI jobs, notebook smoke runs (all done in improvement 4),
    mutation testing, a loose performance budget.
- **After M8, improvement 4: testing priority 2 (2026-12-14; not committed).**
  - *Subgroup evaluation* (`src/models/subgroups.py`, `subgroup_report.py`, `scripts/evaluate_subgroups.py`,
    config `subgroups:`; ~15 s): gender, senior status, contract, 6 tenure bands (the `tenure_group` bands).
    Recall/precision (Wilson), calibration-in-the-large and slope (Wald), within-group ROC-AUC
    (Hanley-McNeil), 95%. OOF training scores recomputed and checked against `evaluation_run.json`;
    sigmoid cross-fitted. **The test split is not read.** Added to the CI `full-pipeline` job after
    calibration. Results (5,634 customers): **calibration holds in all 13 groups** (largest gap tenure 25-36:
    23.2% vs 20.9% [18.0%, 24.2%], inside the interval); gender no difference (recall 79.0% vs 77.8%,
    precision 53.4% vs 53.7%); recall follows the group churn rate: seniors 86.5% vs 75.6%, month-to-month
    88.1%, one year 3.1% (4 of 130), two year 0% (0 of 39), tenure 0-12 91.1% down to 61+ 19.5%. So 169
    churners (11.3%) are on one- or two-year contracts and 4 are flagged; their probabilities are calibrated
    (10.6% vs 11.1%, 3.3% vs 2.9%). How to reach them is a business decision (README §16).
  - *Property-based tests* (`tests/test_properties.py`, 13; Hypothesis 6.173.2, test-only, + sortedcontainers in
    the lock file): any record scores or raises `InvalidInputError` (both outcomes about half the time, checked
    with `--hypothesis-show-statistics`), batch = alone; calibrator increasing for any slope > 0, strictly where
    float64 can show it, non-positive slope refused on load; bands from random layouts tile 0-1, contain each
    probability, keep score order, decision band or above = flagged (threshold and its float neighbours
    included). Profiles in `tests/conftest.py`: dev 100 examples, ci 300 (`HYPOTHESIS_PROFILE=ci` in CI);
    `.hypothesis/` git-ignored.
  - *Four real problems found and fixed:* (1) an integer beyond float range anywhere in a record crashed with
    `OverflowError` in pandas' type inference; `_to_frame` now uses `dtype=object`, `_as_number` reports it as
    not finite, `_as_category` refuses it, an unprintable customer ID is an `InvalidInputError`, and messages
    quote values through `_shown` (shortened; "an integer of about N digits" past Python's 4,300-digit print
    limit). (2) a single customer with a blank add-on service column raised a pandas `FutureWarning` (downcast
    in `replace`, removed in pandas 3) in `ChurnFeatureEngineer`; now `mask`, identical frames on all 5,634
    training customers for every feature setting. (3) a record missing a column in a list of dicts was imputed
    in a batch but rejected alone; now rejected in both (behaviour change, see §6). (4) `apply_calibration`
    warned on `exp` overflow for extreme parameters; `np.errstate(over="ignore")`, same values.
  - *Verification without a new test read:* `predict()` on all training customers = bare pipeline (max
    difference 0.0); README §11 example identical to the last digit; subgroup outputs byte-identical before
    and after the fixes; the subgroup OOF check reproduces the evaluation record.
  - *CI* (`tests.yml`, `notebooks.yml`, passes `actionlint`): `tests` matrix Ubuntu + Windows (`shell: bash`,
    `fail-fast: false`, 45 min); `latest-deps` weekly/manual (`pip install --upgrade --upgrade-strategy eager
    -r requirements.txt`, prints the versions that differ from the lock); notebooks 01-02 weekly (21 s, 27 s
    locally, figures byte-identical), 03 manual only. Dry run 2026-12-14: 12 packages newer than the lock, all
    Jupyter-side; scikit-learn, pandas, NumPy are at the top of their ranges, so `latest-deps` cannot see e.g.
    scikit-learn 1.8 until the `<1.8` cap is raised. **None of the new jobs has run on GitHub yet.**
- **Housekeeping:**
  - **History rewritten twice, before the first push:** on 2026-12-08 the local path was removed
    from every commit (it was only ever in two lines of this file); on 2026-12-09 the author and
    committer email of every commit was set to the owner's GitHub noreply address, which this repo's
    `user.email` now also uses. Every commit has a new hash; the hashes in this file and the audit
    report were updated to match. Otherwise files, names, dates and messages are unchanged, and the
    current tree was byte-identical after each rewrite. The backups taken before each rewrite were
    deleted, so the old history no longer exists anywhere.
  - **GitHub (2026-12-09):** public repository <https://github.com/pqduytma/customer-churn-prediction>,
    created with `gh repo create` and pushed from `main`.
  - **CI on Linux vs the committed outputs:** the `full-pipeline` job regenerates 11 files that differ
    from the committed (Windows-built) ones: the 4 evaluation figures (bytes only), the CV and search
    CSVs, `training_run.json`, `model_training_report.md` and 6 lines of `evaluation_run.json`. The
    scores it prints match exactly, and the same 11 files differ by the same amounts on all three manual
    runs (271 lines in, 271 out), so the Linux build is consistent with itself. The job prints only `git diff --stat`, so the
    changed lines themselves have not been inspected; fit times and the model-file hashes are the
    likely cause, not confirmed.
  - CI actions: `actions/checkout@v7` and `actions/setup-python@v7` since `826d95d`; this removed the
    Node.js 20 deprecation warning that v4/v5 produced. No breaking change in v5–v7 applies here.
  - `.gitattributes` (`* text=auto`) added for the LF/CRLF warnings.
  - `src` is an unusual name for an installed package. It follows the owner's
    required file layout.

## 11. Explaining the post-audit work (interview notes)

First-person talking points for improvements 1-3. Every number is from the committed outputs
(`reports/calibration_report.md`, `reports/metrics/calibration_run.json`) or from the recorded test and
CI runs. The README's §17 (calibration, monitoring) and §18 (testing) are the neutral short versions.

### Calibration and risk bands (improvement 1)

**30 seconds:** "The model ranked customers well, but its scores were inflated: they averaged 40% while
only 26.5% churned, so 0.6 didn't mean a 60% risk. I added a calibration step that turns the score into
a real probability without changing the ranking or any prediction, then grouped customers into four
risk bands the retention team can act on. On the held-out test set the calibrated probabilities averaged
26.9% against 26.5% observed, and the bands ran from 3.6% churn in Low to 66% in Very high."

- **Problem:** balanced class weights push scores up. Ranking was fine (ROC-AUC 0.843), but summing scores
  overstated expected churners by about 50%, which matters for budgeting offers.
- **Approach:** Platt scaling, `sigmoid(1.1061 × logit(score) − 0.9003)`, fitted on the out-of-fold
  training scores that chose the threshold. Strictly increasing, so ranking, AUCs and every decision are
  unchanged; two parameters on 5,634 rows. Isotonic reported, not packaged (test PR-AUC 0.650 -> 0.631).
  Not `CalibratedClassifierCV`: it would refit the evaluated pipeline.
- **Bands:** Low < 10%, Medium to 28.9%, High to 50%, Very high. High starts at the calibrated threshold,
  decided on the raw score, so High + Very high = the 568 flagged test customers, 0 mismatches.
  Very high: two in three leave; Low: about 1 in 28. Summed probabilities = expected churners.
- **Discipline:** calibrator and bands fixed before the test read; recomputed OOF scores must match the
  evaluation record exactly (or the step refuses); the test read only reports; a test flips all test
  labels and checks nothing packaged changes.
- **Results (test):** mean 40.2% -> 26.9% (observed 26.5%); ECE 0.136 -> 0.021; Brier 0.160 -> 0.136;
  ROC-AUC 0.843 unchanged; all 10 equal-size bins inside the 95% interval.
- **Engineering:** bundle v3 carries calibrator and bands and is validated on load (slope > 0, bands tile
  0-1, High edge = calibrated threshold); packaging refuses a calibration made for another model,
  threshold or evaluation run; `predict()` returns `churn_score`, `churn_probability`, `risk_band`.

### Refit check and monitoring (improvement 2)

**30 seconds:** "After calibrating, I had three open questions about whether the probabilities would hold
on customers the calibrator never saw: it learned from fold models but runs on the final model; the churn
rate may change in production; and I had already read the test split twice. I answered the first with a
training-only check: the gap was a tenth of a percentage point. For the second I built monitoring that
detects drift on newly labelled customers and refits two parameters. The third can't be undone, so I made
sure no conclusion depends on it."

- **One problem, not three:** all ask whether `churn_probability` holds on unseen customers, so one answer
  fits: measure calibration on data the calibrator did not learn from (inside training now, new labelled
  customers later).
- **Refit check:** rebuild the deployment situation one level down. In each of 5 outer folds: calibrator
  from inner OOF scores (models on 64%), applied to a model refitted on the outer 80%, scored on the
  unseen 20%. Result: 26.64% vs 26.54%, slope 0.996 [0.935, 1.056], intercept −0.010; fold calibrators
  stable (slope 1.099-1.119). A gate (the step stops on failure), ~40 s, runs in weekly CI. Limit: 64% ->
  80%, not 80% -> 100%; same direction, so a reasonable proxy.
- **Monitoring:** `check` (mean vs observed, calibration slope, churn per band; exit 0 OK / 3 refit /
  2 error), `recalibrate` (>= 500 customers, 50 churners; before/after cross-fitted), `adjust --churn-rate`
  (intercept + logit(new) − logit(old): Bayes' rule, exact only when *how many* churn changes, not *who*).
- **Design choices:** drift must be beyond tolerance (±2 points, slope 0.8-1.25) *and* statistically clear,
  one rule for both the check and monitoring; never overwrite the model read; decisions never change, so
  recalibration is low-risk. Real example: `adjust --churn-rate 0.30` moves the High edge 0.289 -> 0.325.
- **Test split:** cannot be un-read; it was stated plainly, and the conclusions were moved off it.
- **Verification:** calibrator, bands and earlier outputs byte-identical; full pipeline on Linux CI passed
  with the refit check and a byte-identical report; 561 tests, 97% coverage.
- **Lessons worth telling:** (1) the new check failed on synthetic test data with almost no signal
  (ROC-AUC 0.55); the check was right, so the fixture was fixed, not the check. (2) one later batch gave
  a slope of 0.77 (about 240 churners, noisy), so that test asserts only the level that recalibration must
  fix, instead of choosing a seed that passes.

### Likely follow-up questions

- *Why not lower the threshold or drop class weights?* The threshold controls who is flagged, not what
  the number means; dropping class weights is a new model that must be re-evaluated.
- *How did you pick 10% and 50%?* Business choices (almost never needs an offer; more likely to leave than
  stay), kept in the config so they change without retraining.
- *Why not recalibrate on a schedule?* Refitting without evidence adds noise and model versions; `check`
  makes it a response to measured drift.
- *Why those tolerances?* Judgement calls in the config; the clarity requirement decides what is real.
- *What if the ranking degrades?* That needs retraining: watch ROC-AUC in `check` and band rates
  collapsing toward each other.
- *What would you add in production?* Schedule `check` when outcomes arrive, alert on exit code 3, and log
  each recalibration's before/after numbers next to the model version.

### Testing (improvement 3)

**30 seconds:** "The suite already had 97% line coverage, so I looked for missing *kinds* of testing
instead of more coverage. The biggest gap: CI could pass while the model got worse, because the weekly
retrain ended with a diff that never fails. I added a model quality gate that compares the new metrics
with the committed ones and fails on any real drop. I added behavioural tests that check what the model
learned on made-up customers, and proved they fail on a deliberately reversed model. I also tested the
command-line entry points and made warnings fail the tests. 620 tests now pass at 98% coverage, and the
gate passed its first CI run with every metric unchanged."

- **How I analysed it:** coverage per file (the misses were mostly `main()` functions), then test *types*:
  no quality assertion beyond ROC-AUC > 0.7, no behavioural, subgroup, property-based, mutation or
  performance tests, one platform (Ubuntu) while development is on Windows, notebooks never run in CI.
- **Quality gate:** before retraining, the job copies the committed `evaluation_run.json` and
  `calibration_run.json` aside. Afterwards it checks absolute floors (ROC-AUC 0.80, PR-AUC 0.60,
  ECE 0.05), calibration provenance, the refit check and band agreement. Against the baseline it checks
  the model and threshold are unchanged, metrics fell by at most 0.01, and band rates stay inside their
  committed 95% intervals. 17 checks, with a table in the GitHub job summary. It runs even if the tests
  failed, so both results show. It reads metric files only, so no new test read.
- **Behavioural tests:** directional checks (contract, tenure, tech support, online security),
  invariance (gender, ID, batch, row order) and consistency (score -> probability -> band). Tolerances
  set after measuring: worst tenure rise +0.008, smallest effects 0.159 (contract) and 0.26 (tenure),
  gender at most 0.010. On a reversed model (1 − score), 22 of 22 directional tests fail and the 10
  symmetric ones still pass, as they should.
- **Probes that needed no change:** empty input rejected clearly; an Excel CSV with a UTF-8 BOM reads
  correctly; 55 ms for 1 customer, 2.8 s for 10,000. Duplicate customer IDs pass through silently: a
  policy decision for the owner, not a bug.
- **Results:** 620 tests, 98% coverage, warning-free. First CI full pipeline with the gate (2026-12-14):
  17 of 17 checks passed, ROC-AUC 0.8433, PR-AUC 0.6502, recall 0.7914, precision 0.5211 and ECE 0.0205,
  all unchanged.
- **Lessons worth telling:** (1) line coverage measures what ran, not what is checked; (2) "CI passed"
  had quietly meant "nothing crashed"; (3) set tolerances from measurements, and prove a test fails on a
  broken input before trusting it.

**Likely follow-up questions (testing)**

- *Won't the gate block a legitimate improvement?* Rises always pass. The baseline is the committed
  outputs, so committing a deliberate change resets it.
- *Why 0.01 and those floors?* Judgement calls below the current results, kept in `quality_gate:` in
  the config. A 0.01 fall in ROC-AUC is larger than the run-to-run noise here: the pipeline is
  deterministic and reproduces the metrics exactly.
- *Why not test behaviour on real customers?* The real held-out customers are the test split, already
  read twice. Made-up customers test the learned relationships without touching it.
- *Isn't a random forest non-monotonic?* Yes, hence the 0.02 slack, about twice the worst jaggedness
  measured. The minimum-effect checks stop the slack from hiding a flat or reversed relationship.
- *What next?* Done since (improvement 4): subgroup evaluation, Hypothesis property tests, Windows and
  newest-dependency CI jobs, notebook smoke runs. Left: mutation testing and a loose performance budget.

### Testing priority 2 (improvement 4)

**30 seconds:** "With the quality gate in place, I widened what the tests could see. I checked the model per
subgroup on out-of-fold training predictions, since the test split had already been read twice: the
probabilities are calibrated for every gender, age, contract and tenure group, gender makes no difference,
but one threshold almost never flags churners on long contracts, 4 of 169. I added property-based tests that
throw hundreds of generated inputs at each rule; on the first runs they found four real bugs, including a
crash on a huge number. And CI now runs on Windows, weekly on the newest allowed libraries, and runs the
notebooks."

- **Subgroups, honestly:** out-of-fold scores, each customer scored by a model that never saw them;
  cross-fitted calibration; intervals on everything; groups judged only with 30+ churners and non-churners.
- **Reading it right:** calibration must hold in every group; recall and precision cannot be equal across
  groups with different churn rates under one threshold while staying calibrated. So the report separates
  "calibration drift" (none) from "decision differences" (who gets flagged: a business question).
- **The finding worth acting on:** 11.3% of churners are on one- or two-year contracts and the model flags
  almost none of them, yet their probabilities are calibrated, so a separate offer or threshold could rank
  them by `churn_probability`.
- **Property tests found:** an `OverflowError` on integers beyond float range; a pandas deprecation warning
  for a single customer with a blank service column; a batch/alone inconsistency for a record missing a
  column; an overflow warning in the calibrator. All fixed, no score changed on valid input.
- **Lessons worth telling:** (1) measure what the generator produces (at first, batches of more than one
  almost never scored, so batch invariance was untested); (2) a "flag" on recall differences would have been
  misleading, so the rule follows the statistics; (3) don't re-read the test split to verify a refactor when
  training data can prove it.

