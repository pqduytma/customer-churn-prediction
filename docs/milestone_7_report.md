# Milestone 7: Automated testing and technical documentation

This milestone checks the whole workflow end to end and maps every testing
requirement to the tests that cover it. The README was rewritten and its
instructions were reproduced in a fresh environment. Every result below comes
from executed commands.

## 1. What changed

| File | Change |
|---|---|
| `tests/test_integration.py` | **new**, 14 tests: the complete workflow (load → validate → clean/split/audit → train → evaluate → package → reload → predict) on a synthetic raw file and on the real training customers |
| `tests/test_preprocessing.py` | +2 tests: output is finite and numeric, with one column per feature name; one-hot blocks are binary with exactly one level per known row (zero for unseen) |
| `tests/test_evaluation.py` | +5 tests: confusion counts form the 2×2 matrix over every row (also when only one class is predicted); churn = 1 is the positive class; text labels are rejected; test probabilities are in [0, 1], labels are 0/1, and positives are the churners |
| `pyproject.toml` | registers the `integration` marker (`pytest -m integration`) |
| `README.md` | rewritten: 16 sections (the 14 required, plus testing and generated reports), dataset attribution, real commands and results |
| `docs/milestone_7_report.md`, `docs/PROJECT_CONTEXT.md` | this report; status updated |

No production code changed in this milestone.

## 2. Requirement → test traceability

File abbreviations:
- `load`: `test_load_data.py`
- `val`: `test_data_validation.py`
- `clean`: `test_clean_data.py`
- `prep`: `test_prepare_data.py`
- `leak`: `test_leakage_audit.py`
- `pre`: `test_preprocessing.py`
- `train`: `test_training.py`
- `eval`: `test_evaluation.py`
- `pers`: `test_model_persistence.py`
- `int`: `test_integration.py`

| Requirement | Covered by (examples) |
|---|---|
| **Data:** dataset loads correctly | load `test_real_file_loads_with_expected_shape`, `test_real_file_matches_the_pinned_checksum`, `test_keeps_blanks_as_text…`; int `test_load_and_validate` |
| required columns exist | val `test_missing_and_unexpected_columns_are_errors`; load `test_every_column_has_exactly_one_role` |
| target values are valid | val `test_labels_other_than_yes_no_are_errors`; clean `test_target_is_binary_with_known_rate`, `test_types_target_and_labels` |
| missing values are handled | val `test_blank_total_charges_is_a_warning_not_an_error`; clean `test_blank_total_charges_for_new_customer_becomes_zero`, `…existing_customer_is_left_for_the_imputer`; pre `TestMissingValues`; pers `TestMissingAndInvalidInput` |
| duplicate records are detected | val `TestDuplicates` (3 tests); clean `test_exact_duplicate_is_dropped_and_logged`, `test_lookalike_customers_are_kept_and_logged` |
| **Preprocessing:** numerical transformations | pre `test_numerical_columns_are_standardised_on_training_data`, `test_numerical_missing_value_gets_the_training_median`, `test_scaling_can_be_turned_off` |
| categorical transformations | pre `test_output_columns_are_scaled_numbers_then_one_hot_levels`, `test_categorical_missing_value_gets_the_training_mode`, `TestChurnFeatureEngineer` |
| unknown categories handled | pre `test_unseen_category_is_encoded_as_all_zeros_without_error`, `test_new_customer_with_unseen_values_is_transformed_safely`; pers `TestUnseenCategories` |
| output contains valid values | pre **`TestOutputValues`** (new) |
| no target leakage | pre `TestNoLeakage` (4), `test_learned_steps_see_only_training_rows`, `test_ignores_the_target`; leak (8 tests); prep `test_full_leakage_audit_passes_on_the_real_split`; int `test_split_and_leakage_audit` |
| **Training:** models train successfully | train `test_both_models_train_and_predict_probabilities`, `test_training_is_reproducible`; int `test_training` |
| training returns fitted estimators | train `test_selected_candidate_is_the_fitted_one`, `test_models_share_preprocessing_and_are_fitted_on_training_rows_only`, `test_outputs_are_saved_and_the_saved_pipelines_reload` |
| predictions have expected shape | train `test_both_models_train_and_predict_probabilities` (`(n, 2)`); int `test_training` |
| predicted classes are valid | same tests: `predict()` ⊆ {0, 1} |
| **Evaluation:** metrics calculated correctly | eval `test_hand_computed_values`, `test_curve_matches_classification_metrics`, **`test_churn_1_is_the_positive_class`** (new), `test_both_models_scored_on_the_same_rows_with_correct_metrics` |
| confusion matrix has expected dimensions | eval **`test_counts_form_the_2x2_matrix_over_every_row`**, **`test_matrix_stays_2x2_when_only_one_class_is_predicted`** (new); int `test_evaluation` |
| probabilities within [0, 1] | eval **`test_probabilities_are_valid_and_labels_are_0_1`** (new); train, pers, int |
| evaluation uses the correct target labels | eval **`test_churn_1_is_the_positive_class`**, **`test_labels_must_be_0_1_not_yes_no`**, **`test_probabilities_are_valid_and_labels_are_0_1`** (new); clean `test_types_target_and_labels` (Yes → 1) |
| **Persistence:** model saves | pers `test_save_writes_artifact_and_sidecar`, `test_invalid_bundle_is_never_saved` |
| model reloads | pers `test_load_returns_a_valid_bundle`, `TestIntegrityChecks`, `TestValidateModel` |
| predictions consistent before/after reload | pers `test_predictions_identical_before_and_after_serialisation`, `test_loaded_preprocessing_statistics_are_the_fitted_ones`; int `test_persistence` |
| **Integration:** complete workflow | int, all 14 (§3) |

## 3. Integration test

`tests/test_integration.py` calls the same functions as the scripts, in the
same order, with the real config. Only the search grid is smaller (LR: 2
candidates, RF: 1; 3-fold CV) and the bootstrap uses 200 resamples. All output
goes to a temporary folder. The full workflow runs once per source, and then
seven tests check one stage each:

| Test | Checks |
|---|---|
| `test_every_stage_ran_in_order` | load → validate → preprocess → train → evaluate → persist → inference |
| `test_load_and_validate` | all 21 columns, no validation errors, Yes/No target, unique IDs |
| `test_split_and_leakage_audit` | nothing dropped, 20% test share, disjoint IDs, audit has no FAIL, split files written |
| `test_training` | both models fitted on training rows only, `(n, 2)` probabilities, classes ⊆ {0, 1}, models and report written |
| `test_evaluation` | thresholds fixed before the test split is loaded, probabilities in [0, 1], confusion counts sum to the test size, metrics in [0, 1], ROC-AUC > 0.7, report and figures written |
| `test_persistence` | packaged model = recommended model + its threshold, SHA-256 matches the sidecar, reloaded predictions identical |
| `test_inference_on_raw_records_reproduces_the_evaluation` | **raw text rows** of the held-out customers through `predict()` give exactly the evaluation's probabilities (tolerance 1e-12) and true-positive count; no imputed or unseen values |

Sources:
- **synthetic**: an 800-row raw file in the real format (text `TotalCharges`
  with 8 blanks at tenure 0, `SeniorCitizen` 0/1, structural "No internet
  service" levels), with a noisy target. It always runs.
- **real_training_customers**: the real raw rows of the 5,634 training
  customers. It is skipped until the data is downloaded and split.

The suite still **never reads the real held-out test split**: the workflow
splits the training customers again, and its own "test" part is made of
training customers.

Runtime: 33 s for both sources (setup 25 s synthetic, 8 s real).

## 4. Repository hygiene

- **Secrets:** a `git grep` of all tracked files for keys, tokens, passwords
  and private-key headers found nothing. There is no `.env` or credential file.
- **Large or generated artifacts:**
  - The repository tracks about 3.0 MB.
  - The largest file is `notebooks/02_data_preprocessing.ipynb` (820 KB, saved
    plot outputs); it is the only blob over 500 KB in the history.
  - No dataset CSV, `.joblib` or `.pkl` file is tracked.
  - `data/raw/`, `data/processed/*.csv` and `models/*` are git-ignored, except
    `.gitkeep` and `split_manifest.json`.
  - The committed `reports/` (figures and metric tables, under 1 MB) are
    intentional: they document the results.
- **Personal information:** `docs/PROJECT_CONTEXT.md` names the local Windows
  path `C:\Users\<user>\…`. It is not a secret, but it reveals a username if
  the repository is published. This is left for the final audit to decide.

## 5. Reproducibility run

The README commands were run in order in a fresh copy of the repository
(tracked and new files only: no data, models or virtual environment), with a
new Python 3.12.10 virtual environment:

| Step (README section) | Result |
|---|---|
| `py -3.12 -m venv .venv`, `pip install -r requirements.txt`, `pip install -e .` (§7) | OK, 3 min 30 s (downloads included) |
| `download_data.py` | 970,457 bytes, SHA-256 `16320c9c…5e91` verified |
| `investigate_data.py`, `clean_data.py` | 7,043 → 7,043 rows, reports written |
| `prepare_data.py` | split and audit written, exit 0 |
| `train_models.py` (§8) | exit 0, **4 min 53 s** |
| `evaluate_models.py` (§9) | exit 0, 51 s |
| `package_model.py` (§10) | `random_forest`, threshold 0.50 |
| `predict.py --input new_customers.csv --output predictions.csv` (§11) | 5 customers scored, 3 flagged |
| `pytest --cov=src` | **357 passed**, 96% coverage |

Outputs compared with the committed ones:
- 12 of the 17 regenerated text, CSV and JSON outputs and all 4 regenerated
  evaluation figures are **byte-identical** (the 18 notebook figures were not
  re-executed),
  including the evaluation metrics, the evaluation report and the split
  manifest.
- `models/random_forest.joblib` is byte-identical, and both models give
  identical probabilities on all 5,634 training rows.
- The only differences are in 5 training outputs: `fit_time` /
  `mean_fit_time` and the fit-time column of the training report, which are
  wall-clock durations.

This also confirms that training and evaluation are deterministic across
fresh environments.

## 6. Test results

```
pytest --cov=src --cov-report=term
```

**357 passed, 0 failed, 0 skipped** in 186 s, with **96% line coverage** of
`src/` (336 after Milestone 6). `pytest -m integration`: 14 passed in 32 s.

| File | Tests |
|---|---:|
| test_model_persistence | 149 |
| test_preprocessing | 37 (+2) |
| test_evaluation | 36 (+5) |
| test_training | 35 |
| test_data_validation | 25 |
| test_clean_data | 16 |
| test_integration | 14 (new) |
| test_load_data | 13 |
| test_prepare_data | 11 |
| test_eda | 8 |
| test_leakage_audit | 8 |
| test_profile_data | 5 |
| **Total** | **357** |

Coverage per module ranges from 94% (`evaluate.py`, `evaluation_report.py`,
`train.py`) to 100%. The uncovered lines are mostly command-line printing and
defensive error branches.

## 7. Outstanding issues

- The local path in `docs/PROJECT_CONTEXT.md` (§4).
- The dataset's own licence is not stated separately from the source
  repository's Apache-2.0 licence. The README states exactly that, and
  attributes and links the source without redistributing the file.
- There is no CI configuration: tests run locally only. A workflow file is
  listed as a future improvement.
- The integration test uses a reduced grid, so it checks that the workflow
  works and stays consistent, not the final model's quality. The full
  configuration was exercised by the reproducibility run (§5).
