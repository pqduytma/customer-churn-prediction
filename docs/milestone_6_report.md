# Milestone 6: Model persistence and inference

The model recommended in Milestone 5 (Random Forest, threshold 0.50) is now one
deployable file. It holds the complete fitted pipeline, its threshold and the
training feature schema. A prediction function scores new customers from raw
records. Every result below comes from executed code.

## 1. What was built

| File | Role |
|---|---|
| `configs/config.yaml` → `inference:` | artifact name, which model (`recommended`), which stored threshold (`selected`), number of reference rows |
| `src/config.py` | `InferenceConfig`, validated on load (bare `.joblib` file name, known model, known threshold key) |
| `src/models/train.py` | `build_model_bundle`, `save_model`, `model_metadata`, `package_selected_model`, `package_main`; `python -m src.models.train --package` |
| `src/models/predict.py` | `load_model`, `validate_model`, `prepare_input`, `predict`, `predict_one`, CLI `python -m src.models.predict` |
| `scripts/package_model.py` | thin wrapper: builds `models/churn_model.joblib` + `.json` |
| `scripts/predict.py` | thin wrapper: scores a CSV of customers |
| `tests/test_model_persistence.py` | 149 tests (see §6) |
| `models/.gitkeep` | keeps the folder in git; artifacts stay git-ignored |

Order of the commands: `train_models.py` → `evaluate_models.py` → `package_model.py` → `predict.py`.

## 2. The artifact

`models/churn_model.joblib` is a dict ("bundle"), format `customer-churn-model` v1:

| Key | Content |
|---|---|
| `pipeline` | the **complete** fitted `Pipeline`: `preprocess` (`ColumnTransformer`: median imputer + `StandardScaler` for 3 numerical columns; most-frequent imputer + `OneHotEncoder(handle_unknown="ignore")` for 16 categorical columns) → `model` (`RandomForestClassifier`, 200 trees, `max_depth=8`, `min_samples_leaf=10`, `class_weight="balanced"`, `random_state=42`). For Logistic Regression it would also start with the `engineer` step. 19 input columns → 46 model features |
| `threshold`, `threshold_source` | 0.50, setting `selected`, policy `max_f1`, chosen on out-of-fold **training** predictions; path and SHA-256 of `evaluation_run.json` |
| `feature_columns`, `numerical_features`, `categorical_features` | the training schema, in training order; `customerID` and `Churn` are not features |
| `identifier_column`, `target_column`, `positive_label`, `negative_label` | `customerID`, `Churn`, `Yes`, `No` |
| `value_aliases` | `SeniorCitizen`: `0`→`No`, `1`→`Yes` (the cleaning rule), so raw 0/1 input works |
| `known_categories` | levels seen in the 5,634 training rows, used to report unseen values |
| `reference_input`, `reference_proba` | the first 5 training rows and their probabilities at save time; re-scored on every load |
| `training_data`, `evaluation`, `environment` | row count and ID fingerprint of the training split; source pipeline path and SHA-256, decision reason, test metrics at the chosen threshold; Python, scikit-learn, numpy, pandas, joblib versions |

`models/churn_model.json` has the same metadata as text (no pickled objects),
the full estimator parameters, the pipeline steps and the artifact's
**SHA-256** and size. For the current artifact:

| | |
|---|---|
| model | `random_forest`, threshold 0.50 |
| size | 3,770,512 bytes |
| environment | Python 3.12.10, scikit-learn 1.7.2, joblib 1.6.0 |

Packaging **refits nothing** and does not read the test split. It loads
`models/random_forest.joblib` (Milestone 4) and takes the model name and
threshold from `reports/metrics/evaluation_run.json` (Milestone 5). A test
checks that the packaged pipeline gives exactly the same probabilities as
`random_forest.joblib` on all 5,634 training rows.

## 3. Save, load and validate

- **`save_model`** first validates the bundle, so an invalid model is never
  written. It then writes to a temporary file and renames it (no half-written
  artifact), writes the sidecar with the SHA-256, and **loads the file back**
  through `load_model`. If `save_model` returns, the file on disk loads and
  reproduces its reference predictions.
- **`load_model`**:
  1. compares the file's SHA-256 with the sidecar, or with `expected_sha256`.
     If it differs, or the sidecar is missing, it raises `ModelIntegrityError`
     **without unpickling**;
  2. `joblib.load`;
  3. `validate_model`.
- **`validate_model`** checks:
  - the structure and format version;
  - that the pipeline is a fitted `Pipeline` that includes its `preprocess`
    `ColumnTransformer` (a bare classifier is rejected);
  - classes `[0, 1]`;
  - a threshold strictly between 0 and 1;
  - that the feature columns equal both the columns the pipeline was fitted on
    and the configured schema, with the same roles;
  - the scikit-learn version (a mismatch is an error unless
    `allow_version_mismatch=True`, because pickles are only supported on the
    version that wrote them);
  - that the 5 reference rows still get their saved probabilities (tolerance
    1e-9).

**Security.** joblib files are pickles, and unpickling can run arbitrary
code. Only load artifacts this project built or that come from a trusted
source. The SHA-256 check catches corruption and accidentally swapped files
before anything is unpickled. It does not stop someone who can rewrite both
files, so keep `models/` writable only by the training job. Packaging itself
loads `models/random_forest.joblib`, a file this project wrote.

## 4. Inference

`predict(records, model=None, threshold=None)` accepts a DataFrame, one dict
or a list of dicts. It returns one row per record, in input order:

| Column | Meaning |
|---|---|
| `customerID` | passed through if given; never used as a feature |
| `churn_probability` | model score for class 1 (churn) |
| `churn_prediction` | 1 if `churn_probability >= threshold`, else 0 |
| `churn_label` | `Yes` / `No` |
| `threshold` | the stored 0.50, or the override |
| `imputed_features` | columns that were missing and filled by the training-fitted imputers |
| `unseen_categories` | `column=value` pairs not seen in training |

`predict_one(record)` returns the same fields as a plain dict.

**Same schema as training.** `prepare_input` builds exactly the training
columns in training order, with the same row-wise rules as
`src/data/clean_data.py`:

- surrounding whitespace is stripped;
- `SeniorCitizen` 0/1 becomes No/Yes;
- text numbers are parsed;
- a blank `TotalCharges` with `tenure == 0` becomes 0.0.

A test cleans raw rows with `clean_raw_data` and with `prepare_input` and gets
identical feature frames. Another test gets identical probabilities from
`predict` and from the raw pipeline on the training rows.

**Input handling:**

| Case | Behaviour |
|---|---|
| required column absent | `InvalidInputError` naming every absent column |
| extra columns, including `Churn` | dropped and listed in `PreparedInput.dropped_columns` |
| value `None` / NaN / blank | allowed; imputed by the pipeline (median / most frequent, learned on training rows) and reported in `imputed_features` |
| every feature of a row missing | `InvalidInputError` |
| text in a numeric column, negative or infinite number, boolean as number, non-text category | `InvalidInputError` |
| empty input, wrong type, duplicated column names | `InvalidInputError` |
| unseen category (e.g. `PaymentMethod="Crypto wallet"`) | scored, because the one-hot block becomes all zeros; reported in `unseen_categories` and logged as a warning |

All problems in a batch are collected and raised together, each with its row
label, so a caller can fix the file in one pass. The CLI exits with code 2 and
prints them.

**Probabilities are not calibrated.** The decision was to keep the evaluated
model unchanged. The models use balanced class weights, so `churn_probability`
over-states the churn frequency. It is valid for ranking and for comparison
with the threshold, which was chosen on this same scale. Calibrating
(e.g. `CalibratedClassifierCV` on the training split) would produce a
different model from the one evaluated in Milestone 5, so it would need its
own evaluation. It is left as an optional extension.

## 5. Executed results

`python scripts/package_model.py`:

```
Packaged random_forest with threshold 0.50 (19 input features, steps: preprocess -> model).
  wrote models/churn_model.joblib
  wrote models/churn_model.json
```

`python scripts/predict.py --input <csv>` on 6 raw rows from the downloaded
file. The rows were sent unchanged, including `SeniorCitizen` 0/1, text
`TotalCharges` and the `Churn` column. Row 2 had its `PaymentMethod` changed to
an unseen value, row 3 had a blank `Contract`, and rows 5–6 have `tenure == 0`
and a blank `TotalCharges`:

```
WARNING row 1 has categories not seen in training: {'PaymentMethod': 'Crypto wallet'}
model random_forest at threshold 0.50: 2 of 6 customers flagged as likely to churn
customerID  churn_probability  churn_prediction churn_label  threshold imputed_features           unseen_categories
7590-VHVEG           0.710275                 1         Yes        0.5
5575-GNVDE           0.116177                 0          No        0.5                  PaymentMethod=Crypto wallet
3668-QPYBK           0.635145                 1         Yes        0.5         Contract
7795-CFOCW           0.087793                 0          No        0.5
4472-LVYGI           0.206043                 0          No        0.5
3115-CZMZD           0.191390                 0          No        0.5
```

**Re-packaging gives different bytes but the same model.** Running
`package_model.py` twice produced different SHA-256 values
(`45336c57…` then `b03fec4a…`). This was investigated: each part of the
pipeline (forest, trees, each transformer) pickles to identical bytes after a
reload, but the whole pipeline does not, because pickle's sharing of repeated
objects changes after a reload (15 bytes of difference in the
`ColumnTransformer`). Predictions are identical, and the reference-row and
training-row tests confirm it. So the SHA-256 identifies one specific
packaging run, not the model's content. Equivalence is checked by predictions.

## 6. Tests

`tests/test_model_persistence.py`, 149 tests. Most run on both a Random Forest
pipeline without the engineering step and a Logistic Regression pipeline with
it. Both are fitted on a synthetic 300-row frame with the real schema and
category levels, so no data files are needed.

- **Config:** real values; 5 invalid `inference` settings rejected.
- **Bundle:** complete pipeline (preprocess + model, and engineer for LR);
  threshold, schema and aliases stored; known categories from the training
  rows; reference rows; a pipeline fitted on a different schema is refused;
  metadata is pure JSON.
- **Save/load:** artifact + sidecar + matching SHA-256, no temp file left;
  loaded bundle valid; **predictions identical before and after
  serialisation**; imputer statistics and encoder categories identical;
  default path from config; missing file; an invalid bundle is never written.
- **Integrity:** tampered file, missing sidecar and wrong explicit hash all
  raise `ModelIntegrityError`. `joblib.load` is patched to fail, which proves
  the file is never unpickled.
- **Validation:** 11 broken-bundle cases (not a dict, missing key, wrong
  version, bare classifier, pipeline without preprocessing, threshold 0 or a
  boolean, reordered columns, missing categories, old scikit-learn, changed
  reference predictions), an unfitted pipeline, schema different from the
  config, and an explicit version-mismatch override.
- **Prediction:** class and probability, label and threshold consistent;
  identical to the raw pipeline on training rows; threshold override; dict,
  list and DataFrame input; column order and extra columns ignored; ID optional
  and never a feature; index kept; `predict_one`; default model from config.
- **Cleaning parity:** `prepare_input` equals `clean_raw_data` on raw rows;
  `SeniorCitizen` 1/"1"/1.0/"Yes" equivalent; numbers given as text.
- **Missing/invalid:** 4 kinds of blank imputed and reported; `TotalCharges`
  rule for new vs billed customers; missing columns; 6 invalid-value cases;
  all problems reported together; all-missing row; 5 malformed inputs;
  duplicated columns.
- **Unseen categories:** scored, reported and logged; shown to become an
  all-zero one-hot block.
- **Packaging and CLI:** recommended model + its threshold + test metrics;
  model/threshold chosen in config; missing evaluation record; missing trained
  pipeline; `train --package`; CSV in → CSV out; invalid CSV → exit code 2.
- **Real artifact** (skipped if not built): it is the recommended model with
  its selected threshold, the source pipeline hash matches, and it gives
  identical probabilities to `random_forest.joblib` on all 5,634 training
  rows, with nothing imputed and nothing unseen.

Full suite: see §7.

## 7. Test run

```
pytest --cov=src --cov-report=term
```

Result: **336 passed** (187 before this milestone + 149 new), 0 failed,
0 skipped (156 s). Line coverage of `src/` is 96%; `src/models/predict.py` 96%, `src/models/train.py` 94%.

## 8. Outstanding issues

- **Probabilities are uncalibrated** (§4). Calibration is optional future work
  and needs its own evaluation.
- **Pickle security** depends on keeping `models/` trusted; the checksum is a
  corruption guard, not a signature. A non-pickle format (e.g. skops or ONNX)
  would remove the code-execution risk but adds a dependency.
- **The artifact is tied to scikit-learn 1.7.2.** Loading under another
  version is refused by default; re-package after upgrading.
- **Artifact bytes are not reproducible** across re-packaging (§5).
  Predictions are.
- A missing `tenure` gets the median tenure, but `tenure_group` (LR only) is
  then imputed separately by the most-frequent band, so the two may disagree.
  This doesn't affect the deployed Random Forest, which does not use
  engineered features.
- `models/*.joblib|json` stay git-ignored. Rebuild them with the four commands
  in §1.
