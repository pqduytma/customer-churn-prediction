# Milestone 1: Project initialization and dataset investigation

## What was built

- A standalone repository with a `src/` layout. The reusable package `churn` is
  installed in editable mode, so scripts, notebooks and tests all import the same
  code.
- `churn.config` holds every path, the dataset URL, its pinned SHA-256 and
  `RANDOM_SEED = 42`.
- `churn.data` covers the raw layer:
  - `load_raw_data` reads every value as an unmodified string, with no NaN
    coercion.
  - `validate_raw_data` checks columns, empty file, duplicated or blank IDs and
    target values, and reports every problem in one error.
  - `profile_raw_data` gives per-column unique, blank and numeric-share counts
    and the target balance.
- `scripts/download_data.py` downloads the file atomically and rejects it on a
  checksum mismatch.
- `scripts/investigate_dataset.py` validates the data and regenerates
  `reports/dataset_investigation.md`.
- `notebooks/01_dataset_investigation.ipynb` holds the exploratory checks. It
  is executed and has its outputs saved.

## Dataset facts (from executed code)

| Fact | Value |
|---|---|
| Rows × columns | 7,043 × 21 |
| SHA-256 | `16320c9c…55e91` (970,457 bytes) |
| Churn = Yes | 1,869 (26.54%) |
| Duplicate rows / IDs | 0 / 0 |
| Blank `TotalCharges` | 11, exactly the `tenure == 0` customers |
| corr(`TotalCharges`, `tenure × MonthlyCharges`) | 0.9996 |

The full list of findings and their Milestone 2/3 implications is in the last
cell of the notebook.

## Tests

`pytest --cov=churn` ran 14 tests and all passed, with 100% line coverage of
`src/churn`. One of them validates the real downloaded file.
