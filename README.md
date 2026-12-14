# Customer Churn Prediction

[![tests](https://github.com/pqduytma/customer-churn-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/pqduytma/customer-churn-prediction/actions/workflows/tests.yml)

A reproducible binary classifier that predicts whether a telecom customer will
churn (`1` = churned, `0` = retained). It is built with scikit-learn on the
IBM Telco Customer Churn dataset. The project covers the full workflow:
- validated data loading and logged cleaning;
- a frozen, leakage-audited train/test split;
- cross-validated model selection and one held-out evaluation;
- a verified model artifact;
- calibrated churn probabilities and risk bands for the retention team;
- a prediction API and command line for new customers.

> **Status:** Milestones 1–7 approved. Milestone 8, the final audit, is done:
> [`docs/milestone_8_audit_report.md`](docs/milestone_8_audit_report.md)
> (PASS WITH OBSERVATIONS; its Medium and Low findings are fixed, §13–§14 of that report).
> CI runs on GitHub Actions and passes (§13 below). After the audit, the scores were calibrated
> into probabilities and grouped into risk bands ([calibration report](reports/calibration_report.md)).
>
> **Resuming work?** Read [`docs/PROJECT_CONTEXT.md`](docs/PROJECT_CONTEXT.md) first.

## Contents

1. [Project overview](#1-project-overview)
2. [Business problem](#2-business-problem)
3. [Dataset](#3-dataset)
4. [Technology stack](#4-technology-stack)
5. [Architecture](#5-architecture)
6. [Repository structure](#6-repository-structure)
7. [Environment setup](#7-environment-setup)
8. [Training](#8-training)
9. [Evaluation](#9-evaluation)
10. [Model persistence](#10-model-persistence)
11. [Example inference](#11-example-inference)
12. [Evaluation results](#12-evaluation-results)
13. [Testing](#13-testing)
14. [Generated reports](#14-generated-reports)
15. [Limitations](#15-limitations)
16. [Future improvements](#16-future-improvements)
17. [Calibration and monitoring in brief](#17-calibration-and-monitoring-in-brief)
18. [Testing in brief](#18-testing-in-brief)

## 1. Project overview

| Milestone | What it delivered | Reports |
|---|---|---|
| 1. Dataset investigation | data profile, schema, validation rules | [milestone 1](docs/milestone_1_report.md), [data investigation](reports/data_investigation.md) |
| 2. Cleaning, preprocessing, EDA | logged cleaning, train-only EDA, `ColumnTransformer` | [milestone 2](docs/milestone_2_report.md), [data cleaning](reports/data_cleaning.md) |
| 3. Feature engineering, leakage prevention | frozen split, guarded test set, leakage audit | [milestone 3](docs/milestone_3_report.md), [validation report](reports/data_validation_report.md) |
| 4. Model training | Logistic Regression and Random Forest selected by train-only CV | [milestone 4](docs/milestone_4_report.md), [training report](reports/model_training_report.md) |
| 5. Evaluation and comparison | one test-set evaluation, thresholds from training data, recommendation | [milestone 5](docs/milestone_5_report.md), [evaluation report](reports/model_evaluation_report.md) |
| 6. Persistence and inference | one verified artifact (full pipeline + threshold + schema), `predict()` | [milestone 6](docs/milestone_6_report.md) |
| 7. Testing and documentation | requirement-mapped tests, end-to-end integration test, this README | [milestone 7](docs/milestone_7_report.md) |
| 8. Final audit and fixes | independent audit; input policy, provenance check, baselines, `churn_score`, CI, lock file, licence | [milestone 8](docs/milestone_8_audit_report.md) |
| After M8: calibration and risk bands | sigmoid calibrator and four risk bands fixed on out-of-fold training scores; `churn_probability` and `risk_band` in every prediction | [calibration report](reports/calibration_report.md) |

Principles the code follows everywhere:
- Nothing is fitted on test data.
- Every learned step lives inside one scikit-learn `Pipeline`.
- Every setting comes from [`configs/config.yaml`](configs/config.yaml).
- Every source of randomness uses seed 42.
- Every number in the docs comes from executed code.

## 2. Business problem

A subscription business loses revenue whenever a customer leaves, and keeping
a customer usually costs less than winning a new one. The retention team can
contact only a limited number of customers, so it needs to know **which current
customers are most likely to leave** while there is still time to act.

The model answers that question for each customer. It gives a churn score and a
yes/no flag at a chosen threshold. In this dataset 26.5% of customers churned,
so accuracy alone misleads: predicting "nobody churns" already scores 73.5%. The
project therefore judges models by ranking quality (ROC-AUC, PR-AUC) and by
how many churners they catch (recall) against how many offers are wasted
(precision).

## 3. Dataset

**Source and attribution.** *Telco Customer Churn* sample data, published by IBM in the
GitHub repository [IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d)
(file [`data/Telco-Customer-Churn.csv`](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv)).
The repository is released under the **Apache License 2.0** and has been archived
(read-only) by IBM since 22 July 2024. Its README does not state a separate
licence or origin for the CSV, so this project credits IBM as the publisher
and uses the data for education and non-commercial portfolio work only. The
CSV is **not redistributed**:
`scripts/download_data.py` downloads it from the source above and rejects any
file whose SHA-256 differs from the one pinned in the config
(`16320c9c…5e91`, 970,457 bytes).

**Content:** 7,043 customers × 21 columns, one row per customer, a single snapshot.

| Role | Columns |
|---|---|
| Identifier (never a feature) | `customerID` |
| Target | `Churn`: `Yes` (1,869, **26.54%**) / `No` (5,174) |
| Numerical (3) | `tenure` (months), `MonthlyCharges`, `TotalCharges` |
| Categorical (16) | `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod` |

**Data quality facts, verified in code:**
- `TotalCharges` is text because 11 cells are blank. All 11 are customers with
  `tenure == 0`, so cleaning sets them to 0.0.
- There are no other missing values, no duplicate rows and no duplicate IDs.
- 22 rows match another row in every column except the ID. They are distinct
  customers and are kept.
- `SeniorCitizen` is stored as 0/1 and is recoded to No/Yes.

Full profile: [`reports/data_investigation.md`](reports/data_investigation.md).

## 4. Technology stack

| Purpose | Tool (version used) |
|---|---|
| Language | Python 3.12.10 (3.10+ supported) |
| Data | pandas 2.3, NumPy 2.5 |
| Modelling | scikit-learn 1.7.2 (`Pipeline`, `ColumnTransformer`, `LogisticRegression`, `RandomForestClassifier`), SciPy |
| Persistence | joblib 1.6 |
| Configuration | PyYAML (`configs/config.yaml` → validated frozen dataclasses in `src/config.py`) |
| Visualisation | matplotlib, seaborn |
| Exploration | Jupyter Notebook (executed notebooks, outputs saved) |
| Testing | pytest 8, pytest-cov, Hypothesis 6 (property-based tests); GitHub Actions on Ubuntu and Windows ([`.github/workflows/`](.github/workflows/)) |

Version ranges are in [`requirements.txt`](requirements.txt); the exact versions
behind every committed result are in [`requirements-lock.txt`](requirements-lock.txt).
The model artifact also records the versions it was built with.

## 5. Architecture

```
 IBM CSV (GitHub) ──download_data.py (SHA-256 pinned)──► data/raw/Telco-Customer-Churn.csv
                                                              │
        src/data: load_raw_data ─► validate_raw_data ─► clean_raw_data (row-wise, logged)
                                                              │
        src/data: split_train_test (stratified 80/20, seed 42) ─► train.csv / test.csv + manifest
                  leakage audit (10 checks)                     test split guarded: final evaluation only
                                                              │ training split only
        src/models/train.py:  Pipeline = [ChurnFeatureEngineer] ─► ColumnTransformer ─► classifier
                              (impute+scale numerical, impute+one-hot categorical)
                              CV selection per model ─► paired CV comparison ─► fit on training split
                                                              │ models/<model>.joblib
        src/models/evaluate.py: thresholds from out-of-fold TRAINING predictions
                                ─► one pass over the test split ─► metrics, bootstrap CIs, baselines, decision
                                                              │ reports/metrics/evaluation_run.json (+ SHA-256 of each evaluated pipeline)
        src/models/calibrate.py: sigmoid calibrator + risk bands from the same out-of-fold TRAINING scores
                                ─► then one reporting pass over the test split (nothing fed back)
                                                              │ reports/metrics/calibration_run.json
        src/models/subgroups.py: recall, precision, calibration per subgroup on the same out-of-fold
                                TRAINING scores (reports only; the test split is not read)
                                                              │
        src/models/persistence.py: recommended pipeline + threshold + schema + input policy + calibrator
                                + risk bands (no refit; refuses a pipeline or calibration that does not
                                match the evaluated pipeline)
                                ─► models/churn_model.joblib + churn_model.json (SHA-256)
                                                              │
        src/models/predict.py: load_model (verify hash ─► unpickle ─► validate)
                               prepare_input (cleaning rules, schema, input policy, range flags) ─► predict
```

Each script is a thin wrapper around a function in `src/`, so the same code is
used by the scripts, the notebooks and the tests.

## 6. Repository structure

```
configs/config.yaml        paths, dataset URL + SHA-256, schema, seed, split, preprocessing,
                           feature engineering, training grid, evaluation rule, calibration and
                           risk bands, quality gate, subgroups, inference
src/                       the package (import as `src.…`)
  config.py                loads and validates configs/config.yaml
  data/load_data.py        loads the raw CSV as-is (blanks kept visible), file_sha256
  data/validate_data.py    raw-data checks (errors / warnings) and the post-split leakage audit
  data/profile_data.py     column overview, target distribution, duplicates, identifier checks
  data/clean_data.py       logged, row-wise cleaning; features/target split (ID excluded)
  data/split_data.py       stratified, seeded train/test split
  data/prepare_data.py     freezes, saves and reloads the split (file hashes checked, test split guarded)
  features/feature_engineering.py  stateless engineered features (ChurnFeatureEngineer)
  features/preprocessing.py  build_feature_pipeline: engineer -> impute/scale/one-hot
  visualization/eda.py     churn-rate tables, Cramér's V, consistent plots
  models/train.py          candidate search, CV selection + comparison (corrected t-test), fit, save
  models/persistence.py    packages the evaluated pipeline into the artifact (provenance-checked)
  models/training_report.py  writes reports/model_training_report.md
  models/evaluate.py       out-of-fold thresholds, one test-set evaluation, bootstrap, figures
  models/evaluation_report.py  writes reports/model_evaluation_report.md
  models/calibrate.py      out-of-fold calibrator and risk bands, refit check, one reporting pass on the test split
  models/monitor.py        calibration check, recalibration and churn-rate adjustment for new customers
  models/quality_gate.py   fails the CI pipeline when the new model is worse than the committed one
  models/calibration_report.py  writes reports/calibration_report.md
  models/subgroups.py      recall, precision and calibration per subgroup (out-of-fold training predictions)
  models/subgroup_report.py  writes reports/subgroup_report.md
  models/predict.py        load + verify + validate the artifact, input checks, predict, CLI
scripts/                   one command per step (thin wrappers, see sections 7-11)
notebooks/                 01 exploration, 02 preprocessing/EDA, 03 feature engineering (executed)
tests/                     pytest suite, one file per module + test_integration.py + test_properties.py (Hypothesis)
data/raw/, data/processed/ downloaded and derived data (git-ignored; split_manifest.json committed)
models/                    fitted pipelines and the packaged artifact (git-ignored)
reports/                   generated reports, figures and metric tables (committed)
docs/                      milestone reports 1-7, the Milestone 8 audit and PROJECT_CONTEXT.md
.github/workflows/         CI: tests on Ubuntu and Windows on every push; weekly/manual: tests on the newest allowed
                           versions, full train -> calibrate -> package pipeline + quality gate, notebook smoke runs
requirements.txt           version ranges;  requirements-lock.txt: exact versions used
LICENSE                    MIT, for the code and docs (not the dataset)
```

## 7. Environment setup

Windows PowerShell. Requires Python 3.10 or later; developed and tested on 3.12.
Get the code first, then run the rest from the project folder:

```powershell
git clone https://github.com/pqduytma/customer-churn-prediction.git
```

```powershell
cd customer-churn-prediction
```

```powershell
py -3.12 -m venv .venv
```

```powershell
.\.venv\Scripts\Activate.ps1
```

```powershell
python -m pip install --upgrade pip
```

```powershell
pip install -r requirements.txt
```

```powershell
pip install -e .
```

For the exact versions behind the committed results (what CI installs), use
`pip install -r requirements-lock.txt` and then `pip install -e . --no-deps`
instead of the two commands above.

If activation fails with "running scripts is disabled on this system", allow
local scripts for your user once:
`Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`.
On macOS/Linux use `python3 -m venv .venv` and `source .venv/bin/activate`.

Then get and prepare the data. Each command writes the output named below
and stops with a non-zero exit code if its checks fail:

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

1. Downloads the CSV and verifies its SHA-256.
2. Validates and profiles it; writes `reports/data_investigation.md`.
3. Cleans it; writes `data/processed/telco_churn_clean.csv` and `reports/data_cleaning.md`.
4. Freezes the 80/20 split (5,634 / 1,409 rows) with a manifest, runs the
   leakage audit and writes `reports/data_validation_report.md`.

## 8. Training

```powershell
python scripts/train_models.py
```

Same as `python -m src.models.train`. It trains **Logistic Regression** and
**Random Forest** on the training split only; the test split is never read.

1. **Selection:** every candidate in `training.models` is scored with stratified
   5-fold CV: 16 for Logistic Regression and 216 for Random Forest, including
   with and without engineered features. The best mean ROC-AUC wins.
   Candidates within one standard error are tied, and the tie goes to the best F1.
2. **Comparison:** the two selected candidates are re-scored on identical
   repeated 5-fold × 3 folds, so their scores can be paired.
3. **Fit:** both are refitted on all 5,634 training rows.

It takes about 5 minutes on a 16-core machine (4 min 53 s in the reproducibility run). Outputs:
- `models/logistic_regression.joblib` and `models/random_forest.joblib`;
- `reports/metrics/` (search tables, fold scores, summary, paired differences,
  `training_run.json`);
- [`reports/model_training_report.md`](reports/model_training_report.md).

Selected models:
- **Logistic Regression:** `C=0.01`, `class_weight="balanced"`, `tenure_group` feature on.
- **Random Forest:** 200 trees, `max_depth=8`, `min_samples_leaf=10`,
  `class_weight="balanced"`, no engineered features.

## 9. Evaluation

```powershell
python scripts/evaluate_models.py
```

Same as `python -m src.models.evaluate`; needs the trained models.

1. For each model, a decision threshold is chosen from **out-of-fold
   predictions on the training split**: the best F1 on a 0.05–0.95 grid. The
   threshold reaching ≥ 80% recall and the default 0.5 are reported too.
2. Only then is the held-out test split opened, once.
3. Six metrics are computed at each threshold, with 2,000-resample paired
   bootstrap intervals.
4. A model is recommended by a rule declared in the config **before** the test
   run: higher PR-AUC with a paired interval excluding zero, otherwise the
   simpler Logistic Regression.
5. Two baselines are scored the same way, for reference only: the majority
   class (the training churn rate for everyone) and a Contract-only logistic
   regression. They never take part in the decision.
6. The SHA-256 of every evaluated pipeline file is recorded, so packaging can
   prove it ships the model that was evaluated.

Outputs:
- [`reports/model_evaluation_report.md`](reports/model_evaluation_report.md),
  which includes the business interpretation;
- `reports/metrics/model_comparison.csv`, `baseline_comparison.csv`, the
  bootstrap and threshold-curve tables and `evaluation_run.json`;
- four figures in `reports/figures/`.

The run is deterministic: re-running gives byte-identical metric files.

### Calibration and risk bands

```powershell
python scripts/calibrate_model.py
```

Same as `python -m src.models.calibrate`; needs the evaluation outputs. The
model's score overstates churn (balanced class weights), so this step maps it
onto a probability scale and groups customers into risk bands:

1. It recomputes the **out-of-fold training scores** that chose the threshold
   and checks they reproduce the evaluation record.
2. It fits a **sigmoid** of the score's log-odds on them (Platt scaling, two
   parameters). The map is strictly increasing, so the ranking, ROC-AUC, PR-AUC
   and every `churn_prediction` stay exactly as evaluated. The uncalibrated
   score and isotonic regression are measured too (cross-fitted), for comparison.
3. It resolves the **risk bands** from `calibration.risk_bands`: Low below 10%,
   Medium up to the decision threshold (0.50 on the score = 28.9% calibrated),
   High up to 50%, Very high above. High and Very high are therefore exactly
   the customers the model flags.
4. **Refit check, on training data only.** The calibrator learns from fold
   models but is applied to a model refitted on all rows. The step rebuilds
   that one level down (calibrator from inner folds, model refitted on the
   outer training part, scored on the outer held-out rows) and stops if the
   probabilities drift beyond `calibration.tolerance`. Result: mean 26.64%
   predicted vs 26.54% observed, calibration slope 0.996 [0.935, 1.056].
5. Only then does it read the test split, a second time after Milestone 5, to
   **report** how the fixed calibrator and bands hold. Nothing feeds back.

Outputs: [`reports/calibration_report.md`](reports/calibration_report.md),
`reports/metrics/calibration_run.json`, `calibration_comparison.csv`,
`calibration_reliability.csv`, `risk_bands.csv`, and two figures.

### Subgroup evaluation

```powershell
python scripts/evaluate_subgroups.py
```

Same as `python -m src.models.subgroups`; needs the evaluation outputs (about
15 s). Does the packaged model work as well for every kind of customer? For each
group in `subgroups:` in the config (gender, senior status, contract type and the
six tenure bands of `tenure_group`) it reports recall, precision and calibration
with 95% intervals: Wilson intervals for proportions, a Wald interval for the
calibration slope, and the within-group ROC-AUC with a Hanley-McNeil interval as
context.

It uses the **out-of-fold training predictions**, recomputed and checked against
the evaluation record as in the calibration step, and the packaged sigmoid
cross-fitted on them. It never reads the test split, which has already been read
twice. A group is judged when it has at least 30 churners and 30 non-churners. Its
calibration drifts by the same rule as the refit check and monitoring. Recall or
precision intervals that exclude the whole-split value are reported separately,
because one shared threshold produces them wherever churn rates differ. The stage
only reports: nothing it computes changes the model, the threshold or the bands.

Outputs: [`reports/subgroup_report.md`](reports/subgroup_report.md),
`reports/metrics/subgroup_metrics.csv`, `subgroup_run.json` and
`reports/figures/subgroup_metrics.png`.

### Keeping the probabilities calibrated

The probabilities are calibrated to a population where 26.5% churn. Once the
outcome of newly scored customers is known (a CSV with the raw columns and
`Churn`):

```powershell
python scripts/monitor_calibration.py check --input labelled.csv
```

```powershell
python scripts/monitor_calibration.py recalibrate --input labelled.csv --output models/churn_model_recalibrated.joblib
```

```powershell
python scripts/monitor_calibration.py adjust --churn-rate 0.30 --output models/churn_model_adjusted.joblib
```

- `check` reports mean predicted vs observed churn, the calibration slope and
  the churn rate per band. It flags drift only when it exceeds
  `calibration.tolerance` (gap ±0.02, slope 0.8–1.25) **and** is statistically
  clear, so a small batch cannot trigger a refit by chance. Exit code 0 = OK,
  3 = refit needed, 2 = error, for a scheduled job.
- `recalibrate` refits the two parameters on those customers (at least 500
  customers and 50 churners) and reports before/after, cross-fitted.
- `adjust` shifts the calibrator when only the new churn rate is known: the
  log-odds move by the change in the churn rate's log-odds. This is exact if
  only the churn rate changed; a change in who the customers are needs labels
  and `recalibrate`.

Both write a **new** artifact (never the one they read); the pipeline, the
threshold, `churn_score` and every `churn_prediction` are unchanged. The
monitoring has not been run on real new customers: this dataset has none.

## 10. Model persistence

```powershell
python scripts/package_model.py
```

Same as `python -m src.models.persistence` (or `python -m src.models.train --package`); needs the training,
evaluation and calibration outputs. It **refits nothing**, and it refuses (`ProvenanceError`) a
`models/<model>.joblib` whose SHA-256 differs from the one the evaluation
recorded, e.g. after re-training without re-evaluating, and a calibration made
for another pipeline, threshold or evaluation run. It bundles the
recommended pipeline, exactly as evaluated, into one file:

| File | Content |
|---|---|
| `models/churn_model.joblib` | the **complete** fitted `Pipeline` (imputers, scaler, one-hot encoder, any engineered features, classifier); the threshold (0.50) and where it came from; the training feature schema, known categories and numerical ranges; the input policy (`max_missing_features`, `numerical_limits`); the calibrator (slope, intercept) and the risk bands; 5 reference rows with their saved scores; the training-data fingerprint and package versions |
| `models/churn_model.json` | the same metadata as text, the estimator parameters and the artifact's **SHA-256** |

What is packaged is set in `inference:` in `configs/config.yaml`: `model:
recommended` or a model name, `threshold: selected | recall_target | default_0.5`,
and the input policy (`max_missing_features: 3`, `numerical_limits`). The
bundle format is version 3 (it added the calibrator and the risk bands); older
artifacts are refused, so re-package.

`load_model()` works in three steps:
1. It checks the SHA-256 **before unpickling** and refuses a mismatched file
   or a missing `.json`.
2. It unpickles the file.
3. It validates the model: the full pipeline is present and fitted, the
   classes are 0/1, the threshold is between 0 and 1, the schema equals the
   config, the calibrator is increasing and the bands start where the threshold
   calibrates to, the scikit-learn version matches, and the reference rows
   reproduce their saved scores.

> **Security:** joblib files are pickles, and loading one can run arbitrary
> code. Only load artifacts you built or got from a trusted source, and keep
> `models/` writable only by the training job. The hash check catches
> corruption and swapped files, not an attacker who can rewrite both files.

## 11. Example inference

Command line: a CSV with the raw dataset columns. `customerID` is optional and
passed through; `Churn` is ignored if present.

```powershell
python scripts/predict.py --input new_customers.csv --output predictions.csv
```

Output of that command on the first 5 customers of the raw file (the scores
are the ones the fresh-environment run in §13 produced; the probability and
band columns were added by the calibration):

```
customerID,churn_score,churn_probability,risk_band,churn_prediction,churn_label,threshold,imputed_features,unseen_categories,out_of_range_features
7590-VHVEG,0.710275,0.522861,Very high,1,Yes,0.500000,,,
5575-GNVDE,0.106644,0.037279,Low,0,No,0.500000,,,
3668-QPYBK,0.635145,0.428694,High,1,Yes,0.500000,,,
7795-CFOCW,0.087793,0.029610,Low,0,No,0.500000,,,
9237-HQITU,0.848512,0.732124,Very high,1,Yes,0.500000,,,
```

From Python:

```python
from src.models.predict import load_model, predict_one

model = load_model()   # verifies, unpickles and validates models/churn_model.joblib
predict_one({
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No", "tenure": 5,
    "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "Yes", "StreamingMovies": "No", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.5, "TotalCharges": "427.5",
}, model)
# {'churn_score': 0.8408763676233161, 'churn_probability': 0.7193080631458515, 'risk_band': 'Very high',
#  'churn_prediction': 1, 'churn_label': 'Yes', 'threshold': 0.5,
#  'imputed_features': '', 'unseen_categories': '', 'out_of_range_features': ''}
```

Three outputs, three uses:

| Column | What it is | Use it to |
|---|---|---|
| `churn_score` | the model's raw score; balanced class weights push it up (test mean 0.40 while 26.5% churned) | rank customers; `churn_prediction` is `churn_score >= threshold` |
| `churn_probability` | the score calibrated on out-of-fold training scores (test mean 26.9% while 26.5% churned) | read as "about this many in 100 such customers churn"; sum it to size a group |
| `risk_band` | Low (< 10%), Medium (to 28.9%), High (to 50%), Very high (≥ 50%) | plan outreach; High and Very high are exactly the flagged customers |

On the test set the four bands hold 37%, 23%, 18% and 22% of customers, with
churn rates of 3.6%, 18.5%, 35.2% and 66.0%. A `threshold` override changes
`churn_prediction` only; the bands keep the packaged threshold.

`predict()` takes a DataFrame or a list of dicts and returns one row per
customer. Input is handled like this:

| Input | Behaviour |
|---|---|
| a required column is absent | `InvalidInputError` listing every problem |
| invalid value (text in a number, negative, infinite, outside `numerical_limits`, e.g. `tenure` above 240) | `InvalidInputError` listing every problem |
| blank / `None` value, up to 3 per row | filled by the training-fitted imputers, listed in `imputed_features` |
| more than 3 missing features in a row | `InvalidInputError`: too little information to score |
| possible number outside the training range (e.g. `tenure` 90; training 0–72) | scored, listed in `out_of_range_features` and logged |
| blank `TotalCharges` with `tenure == 0` | 0.0, the same rule as cleaning |
| label differing only in case, spacing or number format (`month-to-month`, `Two  year`, SeniorCitizen `1.0`) | mapped to the training label |
| unseen category | scored (all-zero one-hot block), listed in `unseen_categories` and logged |

## 12. Evaluation results

Held-out test split: 1,409 customers, 374 churned. Thresholds were fixed on
training data first. Values are from
[`reports/metrics/model_comparison.csv`](reports/metrics/model_comparison.csv),
with 95% bootstrap intervals in the
[evaluation report](reports/model_evaluation_report.md).

| Metric | Logistic Regression (t = 0.52) | Random Forest (t = 0.50) |
|---|---|---|
| ROC-AUC | 0.840 | 0.843 |
| PR-AUC (average precision) | 0.627 | **0.650** |
| Recall (churners caught) | 0.757 (283 of 374) | 0.791 (296 of 374) |
| Precision | 0.516 | 0.521 |
| F1 | 0.614 | 0.629 |
| Accuracy (baseline "nobody churns": 0.735) | 0.747 | 0.752 |

**Decision:** Random Forest at threshold 0.50 is recommended and packaged. Its
PR-AUC is higher, and the paired bootstrap interval of LR − RF,
[−0.041, −0.007], excludes zero.

**Baselines** (`reports/metrics/baseline_comparison.csv`, test split): the
majority class scores ROC-AUC 0.500 / PR-AUC 0.265 and a Contract-only logistic
regression 0.737 / 0.414, so both models add about +0.10 ROC-AUC and
+0.21–0.24 PR-AUC over the single strongest feature.

**Caveat:** the evidence is weak. Out of fold on the training data the order
reverses (PR-AUC 0.658 vs 0.657), and no other metric shows a clear
difference. The models are practically equivalent; Logistic Regression at
0.52 is a defensible, more interpretable alternative.

In business terms, at the selected threshold the model flags 568 of 1,409
customers. It catches 79% of the churners, and about half of the flagged
customers really churn.

**Calibration (after the audit, [report](reports/calibration_report.md)).**
Calibrated on out-of-fold training scores, the probabilities hold on the test
set: mean predicted 26.9% against 26.5% observed (uncalibrated score: 40.2%),
expected calibration error 0.021 (uncalibrated: 0.136), Brier score 0.136
(0.160), ROC-AUC unchanged at 0.843. In all 10 equal-size test bins the
predicted rate lies inside the 95% interval of the observed one.

**Subgroups ([report](reports/subgroup_report.md); out-of-fold training
predictions, 5,634 customers, not the test split).**
- **Calibration holds in all 13 groups.** No group's probabilities drift by the
  refit-check rule. The largest gap is tenure 25-36 months: 23.2% predicted vs
  20.9% observed [18.0%, 24.2%], beyond 0.02 but inside the interval.
- **Gender makes no difference:** recall 79.0% for women and 77.8% for men,
  precision 53.4% and 53.7%, with overlapping intervals.
- **Recall follows the churn rate of the group**, because one threshold
  applies to everyone. Seniors churn more (41% vs 24%) and get higher recall
  (86.5% vs 75.6%). Recall is 88.1% on month-to-month contracts, 3.1% on one-year
  contracts (4 of 130 churners flagged) and 0% on two-year contracts (0 of 39). By
  tenure it falls from 91.1% in the first year to 19.5% after 60 months.
- **Long-contract churners are almost never flagged:** 169 churners, 11.3% of all
  churners, are on one- or two-year contracts, and 4 of them are flagged. Their
  probabilities are still calibrated (10.6% vs 11.1% and 3.3% vs 2.9%
  observed), so they can be ranked by `churn_probability` within their group. A
  separate offer or threshold for them is a business decision, not a model fix.

## 13. Testing

```powershell
pytest
```

```powershell
pytest --cov=src --cov-report=term-missing
```

```powershell
pytest -m integration
```

**Latest local result (2026-12-14, after the priority-2 testing work, warnings as errors):** **662 passed, 0 failed, 0 skipped** in 350 s, with **98% line coverage** of `src/` (16 of them are the integration tests, 32 the behavioural tests, 13 the property-based tests). Before it, 620 passed (98%); after improvement 2, 561 passed (97%); after the Milestone 8 fixes, 434 passed in 249 s.

**Continuous integration** ([`.github/workflows/tests.yml`](.github/workflows/tests.yml),
Python 3.12) has three jobs, plus a notebook workflow:
- `tests`, on every push and pull request, **on Ubuntu and on Windows** (where
  development happens), with the exact versions from `requirements-lock.txt`:
  downloads and verifies the dataset, freezes the split and runs the suite with a
  90% coverage floor. Latest Ubuntu result (2026-12-14, before the priority-2
  work): 584 passed, 36 skipped, 98% coverage. The 36 skips are the
  packaged-model and behavioural tests, because this job trains no model. The
  Windows job has not run on GitHub yet.
- `latest-deps`, weekly (Mondays 05:00 UTC) or started by hand: the same tests
  with the **newest versions `requirements.txt` allows** instead of the locked
  ones, so a library release that breaks the project, or adds a warning (an
  error here), is caught before the lock file is bumped. It first lists the
  versions that differ from the lock. A dry run on 2026-12-14 found 12, all on
  the Jupyter side (e.g. nbconvert 7.17.2 -> 7.18.0); the core libraries are
  already at the top of their allowed ranges. Not run on GitHub yet.
- `full-pipeline`, weekly (Mondays 05:00 UTC) or started by hand: also trains,
  evaluates, calibrates, evaluates the subgroups and packages the model, runs the whole suite, and ends
  with the **model quality gate** (below), which fails the job if the new model
  is worse than the committed one. Latest result (2026-12-14, the first run
  with the gate): **620 passed, 0 skipped** in 16 minutes, warnings as errors,
  and **all 17 gate checks passed**, with every compared metric unchanged (test
  ROC-AUC 0.8433, PR-AUC 0.6502, recall 0.7914, precision 0.5211, ECE 0.0205,
  the same model, threshold and band churn rates). The calibration report and
  CSVs were byte-identical to the committed ones. Its regenerated figures and
  training CSVs are not byte-identical to the committed ones, which were built
  on Windows (fit times, image rendering), and `calibration_run.json` differs
  in 7 lines (the Python version and full-precision values; the job lists only
  which files changed). The earlier runs (2026-12-13: 561, 523 passed;
  2026-12-09: 434 passed) matched too.
- [`notebooks.yml`](.github/workflows/notebooks.yml): runs notebooks 01 and 02
  from top to bottom every Monday (06:00 UTC), and notebook 03, which takes
  several minutes, only when started by hand. The executed copies go to a
  temporary folder, so the committed notebooks never change. Locally (2026-12-14)
  01 and 02 ran in 21 s and 27 s and saved byte-identical figures. Not run on
  GitHub yet.

**Model quality gate** (`python scripts/check_model_quality.py --baseline DIR`).
Before the pipeline overwrites them, the job copies the committed
`evaluation_run.json` and `calibration_run.json` aside; afterwards the gate
compares the new ones with them. It fails when:
- test ROC-AUC < 0.80, PR-AUC < 0.60 or calibrated ECE > 0.05 (absolute floors);
- the calibration does not match the packaged model, its refit check failed, or
  the bands disagree with the threshold;
- the recommended model or the threshold changed, test ROC-AUC, PR-AUC, recall
  or precision fell by more than 0.01, or ECE rose by more than 0.01;
- a risk band's test churn rate left the committed 95% interval.

It reads only those two files (no data), prints every check and adds a table to
the GitHub job summary. The limits live in `quality_gate:` in
`configs/config.yaml`. All 17 checks pass against the committed outputs,
locally and in its first CI run (2026-12-14).

**Behavioural tests** (`tests/test_model_behaviour.py`) check what the packaged
model learned, on six made-up customer profiles (no dataset row, so the test
split is not read): a longer contract or longer tenure, or adding tech support
or online security, must not raise the score beyond a 0.02 tolerance;
month-to-month vs two-year and tenure 1 vs 72 must differ by at least 0.10;
gender may move the score by at most 0.05; the customer ID, batch size and row
order must not matter; and a higher score must mean a higher probability and
the same or a higher band. On a deliberately reversed model, all 22
directional tests fail. They skip when no model is packaged.

**Warnings are errors** (`filterwarnings = ["error"]` in `pyproject.toml`): the
suite runs warning-free, and a new deprecation or numerical warning fails the
test that raised it.

**Property-based tests** (`tests/test_properties.py`, the
[Hypothesis](https://hypothesis.readthedocs.io) library, test-only). Instead of
chosen examples, each test states a rule and Hypothesis generates 100 inputs per
rule (300 in CI, `HYPOTHESIS_PROFILE=ci`), shrinking any failure to the smallest
input that breaks it:
- **any input record** (valid values in CSV or API formats, mixed with blanks,
  NaN, infinities, huge numbers, random text, lists, booleans, missing and extra
  columns) either scores or raises the project's own `InvalidInputError`, never
  another exception; what scores has a score and a probability in [0, 1], a valid
  band and a prediction that matches the threshold; a customer scores the same
  alone or in a batch;
- **the calibrator** is increasing and stays in [0, 1] for any positive slope
  and intercept, strictly increasing wherever float64 can show it, and a model
  whose slope is not positive and finite is refused on load;
- **the risk bands**, for any valid band layout, calibrator and threshold, cover
  0-1 in order, put each customer in exactly one band that contains their
  probability, never put a higher score in a lower band, and "decision band or
  above" is exactly the customers the threshold flags.

They found four real problems, now fixed in `src/`:
- a **number too large for a float** anywhere in a record (e.g. `10**400`)
  crashed with `OverflowError` inside pandas; the input frame is now built without
  type inference, the value is reported as not finite, and an integer too long
  to print is quoted in the message as "an integer of about N digits";
- a **blank in an add-on service column of a single customer** raised a pandas
  `FutureWarning` (a downcast that pandas 3 removes) in the feature engineer; the
  "No ... service" levels are now collapsed without it, with identical results;
- **in a list of records, a record missing a column** borrowed it from the other
  records and was scored with the value imputed, while the same record alone was
  rejected. It is now rejected in a batch too (`record 1: missing required
  columns: ['tenure']`); a missing *value* (`None` or blank) is still imputed;
- **the calibrator warned on overflow** for extreme parameters (e.g. slope 52 on
  a score of 0). The result, exactly 0, was right; the overflow no longer warns.

None of them changes a score on valid input. This was checked on training
data only, without reading the test split again: the old and new feature engineer give identical frames on all 5,634
training customers for every feature setting (and the packaged Random Forest
has no feature-engineering step); `predict()` on all 5,634 training customers
matches the bare pipeline exactly; the §11 example reproduces its score and
probability to the last digit; and the subgroup stage's recomputed out-of-fold
scores reproduce the evaluation record exactly.

The suite has one file per module (data loading, validation, cleaning,
preparation, leakage audit, preprocessing, EDA, training, evaluation,
persistence, calibration, monitoring, quality gate, model behaviour, subgroups)
plus `tests/test_integration.py` and `tests/test_properties.py`. The integration test runs the
complete workflow in a temporary folder: raw CSV → load → validate → clean +
split + leakage audit → train → evaluate → package → reload → predict on raw
records. It then checks that inference on the raw held-out rows reproduces the
evaluation's probabilities and confusion counts exactly.

It runs on two sources:
- a synthetic raw file in the real format;
- the real raw rows of the **training** customers only.

The test suite never reads the real held-out test split. Tests that need the
downloaded data skip with a reason until `download_data.py` and
`prepare_data.py` have run. [`docs/milestone_7_report.md`](docs/milestone_7_report.md)
maps every testing requirement to the tests that cover it.

**Reproducibility check (Milestone 7, 2026-12-08):** the commands in §7–§11
were run in order in a fresh copy of the repository (tracked files only: no
data, models or environment), with a new Python 3.12.10 virtual environment.
They were run from Git Bash with the environment's own `python` instead of an
activated PowerShell session; the commands are otherwise the same. Every
command exited with code 0, the fresh copy downloaded the same file (SHA-256
verified), and its test suite also gave 357 passed. The notebooks were not
re-executed. Compared with the committed outputs:
- the 4 regenerated evaluation figures were **byte-identical**. The 18
  notebook figures were not regenerated;
- 12 of the 17 regenerated text, CSV and JSON outputs were **byte-identical**,
  including `model_comparison.csv`, `evaluation_run.json`, the data and
  evaluation reports and the split manifest;
- `random_forest.joblib` was byte-identical, and both models gave identical
  probabilities on all 5,634 training rows;
- the only differences were the recorded fit times in 5 training outputs,
  which are wall-clock durations.

## 14. Generated reports

All committed under `reports/` and regenerated by the command shown.

| File | Generated by | Content |
|---|---|---|
| [`reports/data_investigation.md`](reports/data_investigation.md) | `scripts/investigate_data.py` | validation result, column profile, target, duplicates, identifier |
| [`reports/data_cleaning.md`](reports/data_cleaning.md) | `scripts/clean_data.py` | every cleaning step with row counts and reasons |
| [`reports/data_validation_report.md`](reports/data_validation_report.md) | `scripts/prepare_data.py` | split sizes and balance, feature catalogue, leakage audit (9 PASS / 1 WARN / 0 FAIL) |
| [`reports/model_training_report.md`](reports/model_training_report.md) | `scripts/train_models.py` | search results, selected candidates, CV comparison |
| `reports/metrics/search_<model>.csv`, `cv_fold_scores.csv`, `cv_summary.csv`, `cv_paired_differences.csv`, `training_run.json` | `scripts/train_models.py` | per-candidate and per-fold CV scores; full run configuration and package versions |
| [`reports/model_evaluation_report.md`](reports/model_evaluation_report.md) | `scripts/evaluate_models.py` | thresholds, test metrics, intervals, decision, business interpretation |
| `reports/metrics/model_comparison.csv`, `test_bootstrap_ci.csv`, `test_paired_differences.csv`, `oof_threshold_curves.csv`, `evaluation_run.json` | `scripts/evaluate_models.py` | test metrics per threshold, bootstrap intervals, paired differences, out-of-fold threshold curves, run record |
| `reports/figures/confusion_matrix.png`, `roc_curve.png`, `precision_recall_curve.png`, `threshold_analysis.png` | `scripts/evaluate_models.py` | evaluation figures |
| [`reports/calibration_report.md`](reports/calibration_report.md) | `scripts/calibrate_model.py` | calibrator, method comparison, reliability, risk bands, limitations |
| `reports/metrics/calibration_comparison.csv`, `calibration_reliability.csv`, `risk_bands.csv`, `calibration_run.json` | `scripts/calibrate_model.py` | calibration metrics per method and split, reliability bins, band tables, run record |
| `reports/figures/calibration_reliability.png`, `risk_bands.png` | `scripts/calibrate_model.py` | reliability diagram, churn rate per band |
| [`reports/subgroup_report.md`](reports/subgroup_report.md) | `scripts/evaluate_subgroups.py` | recall, precision and calibration per gender, senior status, contract and tenure band |
| `reports/metrics/subgroup_metrics.csv`, `subgroup_run.json`, `reports/figures/subgroup_metrics.png` | `scripts/evaluate_subgroups.py` | one row per group with every interval; run record; the figure |
| `reports/figures/01_*.png` | `notebooks/01_data_exploration.ipynb` | raw distributions and target |
| `reports/figures/02_*.png` | `notebooks/02_data_preprocessing.ipynb` | EDA on the training split (14 figures) |
| `reports/figures/03_*.png` | `notebooks/03_feature_engineering.ipynb` | engineered-feature churn rates |
| `data/processed/split_manifest.json` | `scripts/prepare_data.py` | split sizes, churn rates, ID fingerprints, raw-file hash |
| `models/churn_model.json` (git-ignored) | `scripts/package_model.py` | artifact metadata and SHA-256 |
| `docs/milestone_1..7_report.md` | written by hand from executed results | per-milestone method, results and open issues |

Re-run a notebook (notebook 03 takes a few minutes):

```powershell
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 notebooks/03_feature_engineering.ipynb
```

Not committed:
- `data/raw/` and `data/processed/*.csv`, which are downloaded or derived;
- `models/`, about 3.8 MB per Random Forest, rebuilt by the scripts;
- virtual environments and caches.

## 15. Limitations

- **One snapshot, one company.** For churners, `tenure` and `TotalCharges` stop
  at the month they left. The data has no time dimension, so the model cannot
  be validated on a later period, and performance on another customer base is
  unknown.
- **Calibration is tied to this churn rate.** `churn_probability` is
  calibrated to a population where 26.5% churn. This cannot be tested without
  future customers; `scripts/monitor_calibration.py` detects the drift and
  refits or adjusts the calibrator, but has not been run on real new data.
- **The test split has been read twice** (evaluation, then the calibration
  report). No choice depends on the second read, and the one conclusion that
  leaned on it, that a calibrator fitted on fold models suits the final model,
  is now checked on training data alone.
- **Weak model preference.** RF and LR are practically equivalent (§12).
- **Moderate precision.** About half of the flagged customers do not churn.
  That is acceptable only if a retention offer is cheap compared with a lost
  customer.
- **Pickle-based artifact.** It is tied to scikit-learn 1.7.2 (other versions
  are refused) and must come from a trusted source. Re-packaging gives
  different bytes but identical predictions.
- **Subgroups: calibrated everywhere, flagged unevenly.** `gender` and
  `SeniorCitizen` are features. Out of fold, the probabilities are calibrated in
  every gender, senior-status, contract and tenure group, and gender changes
  nothing measurable. But one threshold flags almost no long-contract churners
  (4 of 169), so recall depends heavily on the group (§12). The analysis looks at
  one dimension at a time, and it uses training data only.
- **Dataset licence.** The dataset licence is not stated separately from the
  source repository's Apache-2.0 licence (§3).

## 16. Future improvements

- Choose the threshold from a retention cost/benefit model instead of maximum F1.
- Add gradient boosting (XGBoost, LightGBM, or scikit-learn's `HistGradientBoostingClassifier`) as a third candidate.
- Add explanations per prediction (e.g. SHAP or permutation importance) for the
  retention team.
- Decide how to reach the churners on one- and two-year contracts, whom one
  threshold almost never flags (§12): a separate threshold or offer, ranked by
  `churn_probability` within the group.
- Serve `predict()` behind a small API (e.g. FastAPI) with input-schema
  validation, and monitor input drift and unseen-category rates; schedule
  `monitor_calibration.py check` once outcomes arrive.
- Use a non-pickle model format (skops or ONNX) and track experiments (MLflow).
- Further testing: mutation testing of the input checks, band assignment and
  drift rules, and a loose performance budget for scoring.

## 17. Calibration and monitoring in brief

A short explanation of the two post-audit improvements, for readers who want
the reasoning without the details (full write-up:
[`reports/calibration_report.md`](reports/calibration_report.md)).

**In short.** The model ranked customers well, but its scores were inflated:
they averaged 40% while 26.5% of customers churned, so a score of 0.6 did not
mean a 60% risk. A calibration step turns the score into a probability without
changing the ranking or any prediction, and four risk bands make it usable by
the retention team. A refit check and a monitoring tool then make sure those
probabilities keep meaning what they say.

### Why the score needed calibrating

- Training with balanced class weights helps the model notice the minority
  class (churners), but pushes every score up.
- Ranking was fine (ROC-AUC 0.843); the scale was not. Summing the scores
  overstated the expected number of churners by about half, which matters for
  budgeting retention offers.

### How it was calibrated

- **Platt scaling:** `probability = sigmoid(1.1061 × logit(score) − 0.9003)`,
  two parameters fitted on the out-of-fold training scores (each from a model
  that never saw that customer), the same scores that chose the threshold.
- **Why a sigmoid:** it is strictly increasing, so the ranking, ROC-AUC, PR-AUC
  and every yes/no prediction stay exactly as evaluated, and two parameters
  leave little room to overfit. Isotonic regression was reported but not used:
  its ties cut test PR-AUC from 0.650 to 0.631.
- **Why not refit the model:** `CalibratedClassifierCV` would retrain the
  pipeline that was already evaluated. A separate calibrator on top keeps the
  evaluation valid.

### Risk bands

| Band | Calibrated probability | Test: share of customers | Test: churn rate |
|---|---|---|---|
| Low | under 10% | 37% | 3.6% |
| Medium | 10% to 28.9% | 23% | 18.5% |
| High | 28.9% to 50% | 18% | 35.2% |
| Very high | 50% and above | 22% | 66.0% |

High starts at the decision threshold (0.50 on the score = 28.9% calibrated),
so High and Very high are exactly the flagged customers (568 on the test set,
0 mismatches). The 10% and 50% edges are business choices in the config.

### Results on the test set

| | Raw score | Calibrated |
|---|---|---|
| Mean predicted (observed 26.5%) | 40.2% | 26.9% |
| Expected calibration error | 0.136 | 0.021 |
| Brier score | 0.160 | 0.136 |
| ROC-AUC | 0.843 | 0.843 (unchanged by design) |

### Will the probabilities hold?

Three open questions, all asking whether the probabilities hold on customers
the calibrator never learned from:

| Question | Answer |
|---|---|
| The calibrator learns from fold models but runs on the final model | **Checked on training data only.** The situation is rebuilt one level down (calibrator from inner folds, model refitted on 80%, scored on the unseen 20%): 26.64% predicted vs 26.54% observed, slope 0.996. The calibration step stops if this check fails. |
| The probabilities are tied to a 26.5% churn rate | **Monitored.** `monitor_calibration.py check` flags drift on newly labelled customers; `recalibrate` refits the two parameters; `adjust` handles a known new churn rate when no labels exist yet. Decisions never change, and the model file read is never overwritten. |
| The test split has been read twice | **Cannot be undone.** No conclusion depends on the second read any more; fresh data, through the monitoring check, is the real test. |

### Common questions

- **Why not just change the threshold?** The threshold decides *who* is
  flagged, not what the number *means*.
- **How is drift told apart from noise?** It counts only when it exceeds the
  tolerance (±2 points, slope 0.8–1.25) *and* the 95% interval excludes perfect
  calibration, so a small batch cannot trigger a refit by chance.
- **What if the ranking itself degrades?** Calibration cannot fix that: a
  falling ROC-AUC in the `check` output means retraining, not recalibrating.
- **What is still untested?** The monitoring has not run on real new
  customers; this dataset has none. It is tested on synthetic customers whose
  churn rate shifts.

## 18. Testing in brief

A short explanation of how the project is tested and why, for readers who want
the reasoning (details: §13).

**In short.** The suite already had 97% line coverage, so more coverage was not
the gap. The gaps were in *kinds* of testing. The most important was that CI
could pass while the model got worse. Four additions closed the biggest gaps:
a model quality gate, behavioural tests on the trained model, tests for the
command-line entry points, and warnings treated as errors. A second round
(priority 2) added a subgroup evaluation, property-based tests, Windows and
newest-dependency CI jobs, and notebook smoke runs. The suite now has
662 tests at 98% coverage.

### What was tested before, and what was missing

- **Already there:** unit tests per module, real-data tests, tests on the
  packaged model, an end-to-end run from raw CSV to prediction, a 90% coverage
  floor on every push, and a weekly full retrain.
- **Missing:** the weekly retrain ended with a `git diff --stat`, which lists
  changed files but never fails. If a retrain had dropped test ROC-AUC from
  0.843 to 0.80, CI would still have passed. The tests checked the plumbing,
  not what the model learned.

### The four additions

| Addition | What it does | Evidence it works |
|---|---|---|
| **Model quality gate** | The last step of the weekly retrain. It compares the new metrics with the committed ones and fails on floors (ROC-AUC 0.80, PR-AUC 0.60, ECE 0.05), a changed model or threshold, a fall above 0.01, or a band churn rate outside its committed interval | 17 checks; 23 tests break one thing at a time; first CI run passed with every metric unchanged |
| **Behavioural tests** | On six made-up customers: longer contracts, longer tenure and support services must not raise the score; gender, customer ID, batch size and row order must not matter | 32 tests; all 22 directional ones fail on a deliberately reversed model |
| **Command-line tests** | Run the train, evaluate and calibrate entry points on small synthetic runs | Closed most of the remaining uncovered lines |
| **Warnings are errors** | Any warning fails the test that raised it | The suite was already warning-free, locally and in CI |

### Priority 2: broader confidence (2026-12-14)

| Addition | What it does | Result |
|---|---|---|
| **Subgroup evaluation** | Recall, precision and calibration per gender, senior status, contract and tenure band, with 95% intervals, on out-of-fold training predictions (§9, §12) | Calibrated in all 13 groups; gender makes no difference; one threshold flags 4 of 169 long-contract churners |
| **Property-based tests** | Hypothesis generates hundreds of inputs per rule: any record scores or raises `InvalidInputError`; the calibrator is increasing for any positive slope; the bands cover 0-1 in order and match the flagged customers | 13 tests; found and fixed 4 real problems, e.g. a crash on a number too large for a float |
| **Windows CI** | The `tests` job also runs on Windows, where development happens | Not run on GitHub yet |
| **Newest-dependency CI** | Weekly tests with the newest versions `requirements.txt` allows | Not run on GitHub yet |
| **Notebook smoke runs** | Notebooks 01 and 02 weekly, 03 on manual runs | 21 s and 27 s locally; not run on GitHub yet |

### Principles behind the choices

- **"CI passed" should mean "the model is still good",** not just "nothing
  crashed".
- **Never read the test split again.** The gate reads only metric files the
  pipeline wrote; the behavioural tests use made-up customers.
- **Measure before setting a tolerance.** The behavioural tolerances (0.02
  slack, 0.10 minimum effect) were set after measuring the real model: its
  worst tenure rise was +0.008, and its smallest effects were 0.159 for contract
  and 0.26 for tenure.
- **Prove a test can fail.** A test that passes on a broken model protects
  nothing, so the behavioural tests were run once against a reversed model.

### Common questions

- **Won't the gate block a deliberate change?** Rises always pass, and the
  baseline is whatever is committed. After a deliberate change, commit the new
  outputs and they become the baseline.
- **Why made-up customers, not real ones?** Real held-out customers are the
  test split, which has already been read twice. Made-up customers test what
  the model learned without touching it.
- **What is not tested yet?** Mutation testing and a performance budget (§16).
  The subgroup evaluation looks at one dimension at a time, on training data.
- **Why subgroups on training data, not the test split?** The test split has
  been read twice already. Out-of-fold predictions score every training customer
  with a model that never saw them, so they are honest, and there are four times
  as many of them, which narrows every interval.
- **Different recall per group: is the model unfair?** Not by itself. With one
  threshold, a group that churns less has fewer customers above it. What must
  hold in every group is calibration, so that a 20% risk means 20% for anyone,
  and it does. Who to target is a business choice the report makes visible.
