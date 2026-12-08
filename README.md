# Customer Churn Prediction

A binary classifier that predicts whether a telecom customer will churn
(`1` = churned, `0` = retained). It is trained on the
[IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d)
dataset: 7,043 customers and 21 columns.

> **Status: Milestone 1, project initialization and dataset investigation.**
> Preprocessing, modelling, evaluation and inference come in later milestones.

## Project structure

```
configs/config.yaml        paths, dataset URL + SHA-256, schema (roles of every column), random seed
src/                       reusable package code (import as `src.…`)
  config.py                loads and validates configs/config.yaml
  data/load_data.py        loads the raw CSV as-is (no cleaning, blanks kept visible)
  data/validate_data.py    schema and data-quality checks -> errors / warnings report
  data/profile_data.py     dtypes, missing/blank values, duplicates, target, identifier profile
scripts/
  download_data.py         downloads the dataset and verifies its checksum
  investigate_data.py      validates + profiles the data, writes reports/data_investigation.md
notebooks/
  01_data_exploration.ipynb  raw-data investigation (executed, outputs saved)
tests/                     pytest suite (synthetic data + checks on the real file)
data/raw/                  downloaded CSV (git-ignored)
data/processed/            cleaned data (later milestones, git-ignored)
reports/                   generated reports and figures
models/                    saved pipelines (later milestones)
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

To re-run the notebook end to end:

```powershell
jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_exploration.ipynb
```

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
  row in every column except the ID (all `tenure == 1`).
