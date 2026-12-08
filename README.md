# Customer Churn Prediction

A binary classifier that predicts whether a telecom customer will churn
(`1` = churned, `0` = retained). It is trained on the
[IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d)
dataset: 7,043 customers and 21 columns.

> **Status: Milestones 1–6 approved.** Next: Milestone 7, automated testing and documentation.

| Milestone | What it delivered | Reports |
|---|---|---|
| 1. Dataset investigation | data profile, schema, validation rules | [milestone 1](docs/milestone_1_report.md), [data investigation](reports/data_investigation.md) |
| 2. Cleaning, preprocessing, EDA | logged cleaning, train-only EDA, `ColumnTransformer` | [milestone 2](docs/milestone_2_report.md), [data cleaning](reports/data_cleaning.md) |
| 3. Feature engineering, leakage prevention | frozen split, guarded test set, leakage audit | [milestone 3](docs/milestone_3_report.md), [validation report](reports/data_validation_report.md) |
| 4. Model training | Logistic Regression + Random Forest selected by train-only CV | [milestone 4](docs/milestone_4_report.md), [training report](reports/model_training_report.md) |
| 5. Evaluation and comparison | one test-set evaluation, thresholds from training data, recommendation | [milestone 5](docs/milestone_5_report.md), [evaluation report](reports/model_evaluation_report.md) |
| 6. Persistence and inference | one verified artifact (full pipeline + threshold + schema), `predict()` for new customers | [milestone 6](docs/milestone_6_report.md) |

**Current result (test set, 1,409 customers):** Logistic Regression ROC-AUC 0.840 /
PR-AUC 0.627, Random Forest ROC-AUC 0.843 / PR-AUC 0.650. Random Forest at
threshold 0.50 is recommended by a rule fixed before the test run; the evidence
is weak and the two models are practically equivalent (see the evaluation report).

**Resuming work?** Start with [`docs/PROJECT_CONTEXT.md`](docs/PROJECT_CONTEXT.md). It covers the status, decisions, rules and next steps.

## Project structure

```
configs/config.yaml        paths, dataset URL + SHA-256, schema (roles of every column), random seed
src/                       reusable package code (import as `src.…`)
  config.py                loads and validates configs/config.yaml
  data/load_data.py        loads the raw CSV as-is (no cleaning, blanks kept visible)
  data/validate_data.py    schema and data-quality checks -> errors / warnings report
  data/profile_data.py     dtypes, missing/blank values, duplicates, target, identifier profile
  data/clean_data.py       logged, row-wise cleaning; features/target split (ID excluded)
  data/split_data.py       stratified, seeded train/test split
  data/prepare_data.py     builds, freezes and reloads the audited train/test split (test set guarded)
  features/feature_engineering.py  stateless, documented engineered features (ChurnFeatureEngineer)
  features/preprocessing.py  build_feature_pipeline: engineer -> impute/scale/one-hot (ColumnTransformer)
  visualization/eda.py     churn-rate tables, Cramér's V, consistent EDA plots
  models/train.py          candidate search, CV selection + comparison, fit and save (training split only)
  models/training_report.py  writes reports/model_training_report.md from a training run
  models/evaluate.py       out-of-fold thresholds, one test-set evaluation, bootstrap, figures
  models/evaluation_report.py  writes reports/model_evaluation_report.md (incl. business interpretation)
  models/predict.py        loads + verifies the packaged model, validates input, predicts new customers
scripts/
  download_data.py         downloads the dataset and verifies its checksum
  investigate_data.py      validates + profiles the data, writes reports/data_investigation.md
  clean_data.py            cleans the data, writes data/processed/ and reports/data_cleaning.md
  prepare_data.py          freezes the split, runs the leakage audit, writes reports/data_validation_report.md
  train_models.py          trains and compares the models (same as `python -m src.models.train`)
  evaluate_models.py       evaluates both models on the test split (same as `python -m src.models.evaluate`)
  package_model.py         packages the recommended model (same as `python -m src.models.train --package`)
  predict.py               scores a CSV of customers (same as `python -m src.models.predict`)
notebooks/
  01_data_exploration.ipynb   raw-data investigation (executed, outputs saved)
  02_data_preprocessing.ipynb cleaning, EDA, preprocessing + leakage audit (executed)
  03_feature_engineering.ipynb feature candidates + train-only cross-validated ablation (executed)
tests/                     pytest suite (synthetic data + checks on the real file)
data/raw/                  downloaded CSV (git-ignored)
data/processed/            cleaned data (git-ignored, rebuilt by scripts/clean_data.py)
reports/                   generated reports and figures; reports/metrics/ holds the CV results
models/                    fitted pipelines + churn_model.joblib/.json (git-ignored, rebuilt by the scripts)
docs/                      milestone reports
```

Notebooks are for exploration only. Anything reused lives in `src/` and is
covered by tests.

## Setup (Windows PowerShell)

Requires Python 3.10 or later (developed and tested on 3.12). Run from the project folder:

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

If activation fails with "running scripts is disabled on this system", allow
local scripts for your user once:
`Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`.

## Run the dataset investigation

```powershell
python scripts/download_data.py
```

```powershell
python scripts/investigate_data.py
```

The first command downloads `data/raw/Telco-Customer-Churn.csv` and rejects any
file whose SHA-256 differs from `configs/config.yaml`. The second validates the
data and writes `reports/data_investigation.md`. It exits with code 1 if
validation finds errors.

## Clean the data and run the EDA

```powershell
python scripts/clean_data.py
```

```powershell
jupyter nbconvert --to notebook --execute --inplace notebooks/02_data_preprocessing.ipynb
```

The first writes `data/processed/telco_churn_clean.csv` and the cleaning log
`reports/data_cleaning.md`. The second re-runs the EDA and regenerates
`reports/figures/02_*.png`. To re-run the Milestone 1 notebook:

```powershell
jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_exploration.ipynb
```

## Prepare the train/test split (run before any modelling)

```powershell
python scripts/prepare_data.py
```

This writes `data/processed/train.csv`, `test.csv` and `split_manifest.json`, then
runs the leakage audit and writes `reports/data_validation_report.md`. It exits
with code 1 if any audit check fails. Later code reads the frozen split with
`load_split("train")`. The test split needs `load_split("test", final_evaluation=True)`.

To re-run the feature investigation, which takes a few minutes:

```powershell
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 notebooks/03_feature_engineering.ipynb
```

## Preprocessing and leakage prevention

- **Cleaning** (`src/data/clean_data.py`) uses only deterministic, row-wise rules:
  type conversion, `TotalCharges` blank → 0.0 for `tenure == 0`, `SeniorCitizen`
  0/1 → No/Yes, and target Yes/No → 1/0. No statistic is learned, so it is safe
  before the split. Every change is logged with a count and a reason, and no
  record is removed without one.
- **Split** (`src/data/split_data.py`) is stratified on churn and seeded. EDA uses
  the training split only.
- **Preprocessing** (`src/features/preprocessing.py`) is an unfitted
  `ColumnTransformer`:
  - numerical features: median imputation, then `StandardScaler`
  - categorical features: most-frequent imputation, then
    `OneHotEncoder(handle_unknown="ignore")`

  `build_feature_pipeline()` puts the stateless `ChurnFeatureEngineer` in front
  (by default `tenure_group`, plus collapsing the redundant "No ... service"
  levels; see `configs/config.yaml`). Put it first in a `Pipeline` with the model. `fit` on training data learns
  every statistic; test data and new customers are only transformed. Unseen
  categories become all-zero columns instead of errors.

## Train the models

```powershell
python scripts/train_models.py
```

Trains Logistic Regression and Random Forest on the **training split only**
(the test split is never read). For each model it scores every candidate in
`training.models` of `configs/config.yaml` with stratified 5-fold
cross-validation, selects one (best mean ROC-AUC; candidates within one
standard error are tied and the tie goes to the best F1), re-scores the
selected candidates on identical repeated 5-fold × 3 folds, then refits them on
all training rows. Takes several minutes on a multi-core machine.

Outputs: `models/*.joblib`, [`reports/metrics/`](reports/metrics/) (per-candidate search tables,
per-fold scores, summary, paired differences, `training_run.json` with the full
configuration and package versions) and
[`reports/model_training_report.md`](reports/model_training_report.md). The
decisions and their limits are summarised in
[`docs/milestone_4_report.md`](docs/milestone_4_report.md).

## Evaluate the models on the test set

```powershell
python scripts/evaluate_models.py
```

Needs the trained models from `train_models.py`. For each model it first picks a
decision threshold from **out-of-fold predictions on the training split** (best
F1; the threshold for ≥80% recall and 0.5 are reported too), and only then
opens the held-out test split once. It reports accuracy, precision, recall, F1,
ROC-AUC and PR-AUC with bootstrap intervals, the paired differences between the
models, and a recommendation from a rule declared in `configs/config.yaml`
before the test run.

Outputs: [`reports/model_evaluation_report.md`](reports/model_evaluation_report.md)
(with the business interpretation), `reports/metrics/model_comparison.csv`,
bootstrap and threshold-curve tables, `evaluation_run.json`, and
`reports/figures/confusion_matrix.png`, `roc_curve.png`,
`precision_recall_curve.png`, `threshold_analysis.png`. Summary and decision:
[`docs/milestone_5_report.md`](docs/milestone_5_report.md).

## Package the model and predict for new customers

```powershell
python scripts/package_model.py
```

```powershell
python scripts/predict.py --input new_customers.csv --output predictions.csv
```

Packaging needs the outputs of `train_models.py` and `evaluate_models.py` and
refits nothing. It writes **`models/churn_model.joblib`**: one file with the
complete fitted pipeline (imputation, scaling, one-hot encoding, any engineered
features and the classifier), the decision threshold (0.50, chosen on
out-of-fold training predictions), and the training feature schema. It also
writes **`models/churn_model.json`**, with the metadata (model, parameters,
threshold source, schema, known categories, package versions) and the
artifact's SHA-256. Which model and threshold are packaged is set in
`inference:` in `configs/config.yaml`.

From Python:

```python
from src.models.predict import load_model, predict

model = load_model()                       # verifies SHA-256, unpickles, validates
predictions = predict(new_customers, model)  # DataFrame, dict or list of dicts
```

Input uses the raw dataset columns (`customerID` optional, `Churn` ignored).
Each result row has `churn_probability`, `churn_prediction` (1 = churn),
`churn_label`, `threshold`, `imputed_features` and `unseen_categories`.
- Missing values are imputed with training statistics.
- Unseen categories are scored and reported.
- Missing columns and invalid values raise `InvalidInputError`, listing every
  problem.

The probability is a ranking score, not a calibrated frequency. Details:
[`docs/milestone_6_report.md`](docs/milestone_6_report.md).

> **Security:** joblib files are pickles, and loading one can run arbitrary
> code. Only load model files you built or received from a trusted source.
> `load_model` refuses a file whose SHA-256 does not match its `.json` sidecar,
> before unpickling it.

## Run the tests

```powershell
pytest
```

```powershell
pytest --cov=src --cov-report=term-missing
```

Tests that need the real dataset are skipped, with a reason, until
`download_data.py` has been run.

## Dataset summary

See `reports/data_investigation.md` for the full profile and the last section of
the notebook for the findings. In short:

- **Target `Churn`:** `Yes`/`No`, 26.54% churn.
- **Identifier `customerID`:** unique per row. It is excluded from the features,
  and both the config loader and the tests enforce that.
- **`TotalCharges`:** read as text because 11 values are blank. Those are exactly
  the customers with `tenure == 0`.
- No missing values otherwise, no duplicate rows or IDs. 22 rows match another
  row in every column except the ID (all `tenure == 1`); they are kept.

Business observations from the EDA, such as churn by contract, tenure, internet
service and payment method, are in `docs/milestone_2_report.md`. Feature
definitions, the split and the leakage audit are in
`reports/data_validation_report.md` and `docs/milestone_3_report.md`.
Model training and the cross-validated comparison are in
`reports/model_training_report.md` and `docs/milestone_4_report.md`; the test-set
evaluation and recommendation are in `reports/model_evaluation_report.md` and
`docs/milestone_5_report.md`.
