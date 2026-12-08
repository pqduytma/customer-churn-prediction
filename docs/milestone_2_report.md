# Milestone 2: Data cleaning, EDA and preprocessing

## Implementation

| Part | Module / artifact |
|---|---|
| Cleaning (logged, row-wise) | `src/data/clean_data.py`, `scripts/clean_data.py` → `reports/data_cleaning.md` |
| Identifier exclusion, features/target | `split_features_target` (explicit selection from config) |
| Train/test split | `src/data/split_data.py`: stratified, `test_size` 0.2, seed 42 |
| EDA helpers | `src/visualization/eda.py` |
| Preprocessing | `src/features/preprocessing.py` (`ColumnTransformer` inside a `Pipeline`) |
| Notebook | `notebooks/02_data_preprocessing.ipynb` (executed, outputs saved) |
| Figures | `reports/figures/02_01` … `02_14` |
| Settings | `configs/config.yaml`: `split.test_size` and `preprocessing.*` |

**Change to Milestone 1 behaviour:** an exact duplicate row (ID included) is now a
validation *warning*, not an error, so cleaning can drop the copy with a logged
count. An ID shared by rows that *differ* is still an error.

## Leakage prevention

1. Cleaning learns no statistic: every rule depends on one row only.
2. The split happens before EDA and before anything is fitted.
3. Imputation values, scaling mean and standard deviation, and one-hot category
   lists are learned by `fit` on `X_train` only. Tests assert that the fitted
   values equal the training statistics, and that transforming different data
   leaves them unchanged. They also check that pooling the test rows *would*
   have changed them, so the first two tests can catch a leak.
4. The notebook's leakage audit shows the fitted means equal the training means,
   not the full-data or test means.

## Figures

| # | File | Shows |
|---|---|---|
| 1 | `02_01_churn_distribution.png` | customers by churn status |
| 2 | `02_02_churn_percentage.png` | churn share (100% bar) |
| 3 | `02_03_churn_by_gender.png` | churn rate by gender |
| 4 | `02_04_churn_by_senior_citizen.png` | churn rate by senior status |
| 5 | `02_05_churn_by_contract.png` | churn rate by contract |
| 6 | `02_06_churn_by_tenure.png` | churn rate by tenure band + tenure density by class |
| 7 | `02_07_churn_by_internet_service.png` | churn rate by internet service |
| 8 | `02_08_churn_by_payment_method.png` | churn rate by payment method |
| 9 | `02_09_monthly_charges_vs_churn.png` | MonthlyCharges density + box plot by class |
| 10 | `02_10_total_charges_vs_churn.png` | TotalCharges density + box plot by class |
| – | `02_11_numerical_distributions.png` | numerical histograms |
| – | `02_12_categorical_distributions.png` | customers per level, 16 categorical features |
| – | `02_13_numerical_correlation.png` | Pearson / Spearman heatmaps incl. target |
| – | `02_14_categorical_association.png` | Cramér's V of each categorical feature with churn |

## Data quality issues

| Issue | Evidence | Handling | Where |
|---|---|---|---|
| `TotalCharges` stored as text | dtype `object`, because of 11 values equal to `' '` | converted to `float64` | `clean_data._clean_total_charges` |
| Blank `TotalCharges` | 11 rows, **all** with `tenure == 0`, and every `tenure == 0` row is blank | set to `0.0`: not billed yet, so this is a fact, not an estimate | same, logged as `total_charges_new_customers` |
| Blank `TotalCharges` on billed customers | 0 rows in this file | would stay NaN for the training-fitted median imputer (tested) | `total_charges_unexplained_blanks` |
| Exact duplicate rows | 0 | would be dropped with a logged count (tested) | `drop_exact_duplicates` |
| Rows identical except `customerID` | 42 rows in 20 groups, all `tenure == 1` | **kept**: distinct IDs, plausible same-plan new customers | `keep_lookalike_customers` |
| `SeniorCitizen` encoded 0/1 | only binary column not coded Yes/No | mapped to `No`/`Yes`, treated as categorical | `senior_citizen_labels` |
| Target as text | `Churn` ∈ {`Yes`, `No`}, no other values | `Yes → 1`, `No → 0` | `encode_target` |
| Identifier | `customerID` unique per row | kept in the cleaned file for traceability, excluded from `X` by explicit feature selection | `split_features_target` |
| Invalid values | validation found 0 errors (ranges, types, labels, IDs) | a file with errors is rejected, never silently repaired (tested) | `validate_raw_data` |

**Records removed: 0 of 7,043.** Every cleaning rule is row-wise and deterministic. All learned statistics (median, mode, mean/std, category lists) are fitted later on the training split only.

## Business observations

All figures below are from the training split (5,634 customers, 26.5% churn). They describe **association, not causation**: a segment with high churn is a place to look, not proof of why customers leave.

1. **Contract length is the strongest single signal** (Cramér's V 0.41). Month-to-month customers churn at **42.7%**, against 11.1% on one-year and **2.9%** on two-year contracts. *Interpretation:* converting month-to-month customers to longer terms, for example through a discount for committing, is the most obvious retention lever to test.
2. **Churn is concentrated early in the relationship.** In the first 12 months **47.3%** churn. This falls steadily to **6.8%** for customers past 5 years, and churners' median tenure is 10 months against 38 for retained customers. *Interpretation:* onboarding and the first-year experience matter most. A customer who stays past year one is much less likely to leave.
3. **Fiber optic customers churn more (42.1%) than DSL customers (18.7%)**, and customers without internet churn least (7.2%). *Interpretation:* this may point to price or service-quality issues with the fiber product. It interacts with price, so see point 5.
4. **Electronic check payers churn at 45.7%.** Automatic payment methods sit at 14.9–16.2%. *Interpretation:* moving customers to automatic payment may reduce friction. Payment method may also simply mark less-committed customers, so this needs testing rather than assuming.
5. **Churners pay more per month.** Their median `MonthlyCharges` is 79.95 against 64.40. Their lower `TotalCharges` (median 740 vs 1,686) mostly reflects shorter tenure, not lower spending.
6. **Missing add-on services go with higher churn.** Customers without `OnlineSecurity` or `TechSupport` churn at about 42%; with those services, rates are far lower (Cramér's V 0.35 and 0.34). The "No internet service" level is low-churn (7.2%) across all add-ons because it marks the same customers.
7. **Senior citizens churn at 41.1% vs 23.7%.** They are 16% of customers.
8. **Weak or no signal:** `gender` (26.6% vs 26.4%, V = 0.00), `PhoneService` (V = 0.01) and `MultipleLines` (V = 0.04). Expect little from them in modelling.

**Correlation and modelling notes**
- `TotalCharges` is strongly correlated with `tenure` (Spearman 0.89) and moderately with `MonthlyCharges` (0.64), because it is roughly their product. Regularised linear models cope with this, but coefficients of these three must not be read in isolation.
- `TotalCharges` is right-skewed (skew 0.95). That is one reason for median imputation. Scaling handles the magnitude, and a log transform is an option to evaluate in Milestone 3.
- The one-hot output has 46 columns: 3 numerical + 43 category levels.
