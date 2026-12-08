# Milestone 1: Project initialization and dataset investigation

## Implementation

| Requirement | Where |
|---|---|
| Repository structure | see README "Project structure" |
| Environment | `.venv` (Python 3.12), `requirements.txt`, `pyproject.toml` (editable install of `src`) |
| `.gitignore` | data files, venv, caches, checkpoints |
| Dataset download | `scripts/download_data.py`: atomic write, SHA-256 pinned in config |
| Loading | `src/data/load_data.py`: `na_filter=False`, so blanks stay visible and no NaN is invented |
| Validation | `src/data/validate_data.py`: errors block the run, warnings are quality issues for M2 |
| Investigation | `src/data/profile_data.py`, `scripts/investigate_data.py`, `notebooks/01_data_exploration.ipynb` |
| Config | `configs/config.yaml`, loaded and checked by `src/config.py` |

### Column roles

The roles are declared in `configs/config.yaml`.

- **Identifier:** `customerID`. It must not appear among the features. The config
  loader rejects it if it does, and a test covers that.
- **Target:** `Churn`. Its labels are the quoted strings `"Yes"` and `"No"`; a
  test guards against YAML reading them as booleans.
- **Numerical:** `tenure`, `MonthlyCharges` and `TotalCharges`.
- **Categorical:** the other 16 columns, including `SeniorCitizen`. It is stored
  as 0/1 but is a yes/no flag.

### Validation rules

**Errors:**
- the file is empty
- columns are missing or unexpected
- a `customerID` is blank, or shared by rows that differ
- the target has labels other than Yes/No
- a numerical column holds non-blank text
- negative `tenure` or `TotalCharges`
- `MonthlyCharges` ≤ 0
- `tenure` is not a whole number

**Warnings:**
- blanks in a numerical column
- exact duplicate rows, ID included (changed from an error in Milestone 2, so cleaning can drop the copy)
- rows that are identical except for the ID
- leading or trailing whitespace in text values

## Results on the real file

The findings table with evidence and planned actions is in the final cell of
`notebooks/01_data_exploration.ipynb`. The full profile is in
`reports/data_investigation.md`.
