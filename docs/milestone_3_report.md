# Milestone 3: Feature engineering and leakage prevention

The full, generated audit is **`reports/data_validation_report.md`**: target and
feature definitions, split sizes, class balance, the leakage checks and the
strategy. This page summarises the work and the decisions.

## 1. Review of the Milestone 2 preprocessing

| Finding | Risk | Fix in this milestone |
|---|---|---|
| The split was drawn inside a notebook and never saved | a later training script could re-draw a different split, and a test row could drift into training | the split is frozen once by `scripts/prepare_data.py` into `data/processed/{train,test}.csv` + `split_manifest.json` (ID fingerprints); `load_split` verifies them |
| Nothing stopped code from reading the test set | test data used for selection or tuning | `load_split("test")` raises `HeldOutTestAccessError` unless `final_evaluation=True` |
| Cleaning runs before the split | "preprocessing before splitting" | it is row-wise and learns nothing; a test proves cleaning a subset equals cleaning everything for those rows |
| The tenure bands in the EDA helper stop at 72 months | a customer with 73+ months would get no band at prediction time | the model feature `tenure_group` has an open-ended `61+` band |
| Learned preprocessing | – | already inside a `ColumnTransformer`; now preceded by the engineering step in one `Pipeline` (`build_feature_pipeline`) |

## 2. Target and features

- `y` = `Churn`: 1 = churned, 0 = retained.
- `X` = the 19 configured input columns.
- `customerID` is excluded. It is unique per row, so it has no generalisable signal and no business meaning as a predictor. It is kept next to `X` in the split files for traceability.

## 3. Split

`train_test_split(test_size=0.20, random_state=42, stratify=y)`:

| Set | Rows | Churned | Retained | Churn rate |
|---|---:|---:|---:|---:|
| all | 7,043 | 1,869 | 5,174 | 26.54% |
| train | 5,634 | 1,495 | 4,139 | 26.54% |
| test | 1,409 | 374 | 1,035 | 26.54% |

## 4. Feature engineering

`src/features/feature_engineering.py` defines `ChurnFeatureEngineer`, a stateless
transformer and the first step of the model pipeline:
- It learns nothing in `fit`.
- Every constant is a fixed business rule.
- Each value comes from the same row's own inputs, so it is available when a current customer is scored.
- It never sees the target. A test confirms fitting with different `y` gives an identical output.

Five candidates were implemented and evaluated with repeated stratified
5-fold cross-validation on the **training split only**
(`notebooks/03_feature_engineering.ipynb`):

| Feature | Logistic Regression (paired Δ ROC-AUC, folds better) | Random Forest | Decision |
|---|---|---|---|
| `tenure_group` | **+0.0019**, 11/15 | −0.0007, 6/15 | **enabled**: the only feature with a consistent gain for the linear model, which cannot bend `tenure` into steps by itself |
| `monthly_charge_change` | −0.0004, 0/15 | −0.0005, 5/15 | off: no signal (univariate AUC 0.500; same distribution for both classes) |
| `contract_months` | −0.0001, 4/15 | −0.0004, 7/15 | off: duplicates the `Contract` one-hot columns |
| `is_auto_payment` | −0.0001, 4/15 | −0.0007, 3/15 | off: duplicates the `PaymentMethod` one-hot columns |
| `addon_service_count` | −0.0001, 3/15 | −0.0008, 1/15 | off: the six add-on columns already carry it, and churn is not monotonic in the count. Customers with 0 add-ons churn at 20.9%, because that group includes everyone without internet, against 45.8% at 1 add-on |
| collapse "No … service" levels | −0.0001, 4/15 | −0.0006, 3/15 | **enabled**: no loss for the linear model; it removes 7 perfectly collinear columns, which makes coefficients readable |

**Reading these numbers honestly**
- Every effect is tiny next to the fold-to-fold spread (SD ≈ 0.012). Feature engineering is **not** where this dataset's performance comes from. The raw features already capture almost all of the signal.
- The 15 folds come from 3 repeats of the same data, so they are not independent. "11/15 better" is consistent evidence, not a significance test.
- Random Forest gains nothing from any engineered feature, because trees already split `tenure` and the categories themselves. Whether a model uses the engineering step can be decided per model in Milestone 4 (`build_feature_pipeline(engineer_features=...)`), again with cross-validation on the training split.
- The disabled features stay in the code, tests and documentation, so a later experiment can switch them on in `configs/config.yaml` without new code.

## 5. Leakage audit result

**PASSED**: 9 PASS, 1 WARN, 0 FAIL (from `scripts/prepare_data.py`).

| Check | Result |
|---|---|
| identifier and target excluded from `X` | PASS |
| no row in both splits | PASS |
| no customer ID in both splits | PASS |
| feature-identical rows across the split | **WARN**: 13 of 1,409 test rows (0.92%) match a training row from a *different* customer. Labels agree in only 53% of pairs, so they don't give the model the answer. Kept and documented. |
| split size 0.20 | PASS |
| stratified class balance (±1 pp) | PASS: 26.54% / 26.54% / 26.54% |
| split reproducible with the same seed | PASS |
| target-leakage screen | PASS: strongest single feature `Contract`, univariate AUC 0.740 (threshold 0.95) |
| engineered features use input columns only | PASS |
| preprocessing fitted on training rows only | PASS: scaler saw 5,634 rows, not 7,043 |

**Residual risk:** the dataset is a single snapshot. For churners, `tenure` and
`TotalCharges` stop at the month they left. That matches how active customers
would be scored, but "short tenure → churn" partly reflects that cut-off. It is
inherent to the data, not a pipeline leak.

## 6. Tests

`pytest`: 121 passed, 97% line coverage of `src/`. The 38 new tests cover:
- every engineered feature and its edge cases
- statelessness, row independence and target independence
- the full pipeline (45 / 46 / 49 columns, depending on settings)
- each audit check passing on clean data *and* failing on a split that has the problem it targets
- the frozen split: round trip, manifest, test-set guard and tamper detection
