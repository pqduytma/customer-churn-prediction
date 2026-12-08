# Customer Churn Prediction

Binary classifier that predicts whether a telecom customer will churn
(`1` = churned, `0` = retained), trained on the
[IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d)
dataset.

> Status: **Milestone 1 (project initialization and dataset investigation).**
> Modelling, evaluation and inference arrive in later milestones.

## Project layout

```
src/churn/         reusable package code (imported by scripts, notebooks, tests)
  config.py        paths, dataset URL and checksum, random seed
  data.py          raw-layer loading, schema validation, profiling
scripts/           command-line entry points
  download_data.py      fetch the dataset and verify its SHA-256
  investigate_dataset.py validate the raw data and write the profile report
notebooks/         experimentation only; never imported by package code
tests/             pytest suite
data/raw/          downloaded CSV (git-ignored)
reports/           generated reports and figures
models/            saved pipelines (later milestones)
```

## Setup

Python 3.10+ (developed on 3.12). From the project folder:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pip install -e .
```

## Run

```powershell
python scripts/download_data.py
python scripts/investigate_dataset.py
pytest
```

`download_data.py` refuses a file whose SHA-256 differs from the one pinned in
`src/churn/config.py`, so every run starts from the same bytes.
