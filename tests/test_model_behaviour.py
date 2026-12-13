"""Behavioural tests on the packaged model: did it learn sensible relationships?

The other tests check the plumbing. These check the trained model itself, the
way a reviewer would: on made-up customers (no row of the dataset, so the test
split is not read), change one thing and check the score moves the expected
way. They guard against a retrain that silently learns something odd.

The expectations come from the data exploration (notebook 02): month-to-month
contracts, short tenure and missing support services go with more churn, and
gender carries almost no signal. A random forest is not perfectly smooth, so
small reversals within a tolerance are allowed; the tolerances are well below
the effects measured on the committed model (noted next to each).

They need the packaged artifact and skip without it (the CI ``tests`` job
trains no model; the ``full-pipeline`` job and local runs have one).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.predict import load_model, predict

INTERNET_EXTRAS = ("OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
                   "StreamingMovies")
TENURES = (1, 6, 12, 24, 36, 48, 60, 72)

# Allowed slack and required effects. Committed model, worst case over the profiles below:
STEP_SLACK = 0.02          # largest rise between neighbouring tenures / contracts: +0.008
SUPPORT_SLACK = 0.02       # adding tech support or online security: always lowered the score (-0.032 or more)
GENDER_LIMIT = 0.05        # largest effect of gender: 0.010
MIN_CONTRACT_EFFECT = 0.10  # month-to-month minus two-year: at least 0.159
MIN_TENURE_EFFECT = 0.10   # tenure 1 minus tenure 72: at least 0.26


def customer(**changes) -> dict:
    """A made-up customer; TotalCharges always follows tenure x MonthlyCharges."""
    record = {"customerID": "TEST-0001", "gender": "Female", "SeniorCitizen": 0, "Partner": "No",
              "Dependents": "No", "tenure": 12, "PhoneService": "Yes", "MultipleLines": "No",
              "InternetService": "Fiber optic", **{extra: "No" for extra in INTERNET_EXTRAS},
              "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
              "MonthlyCharges": 80.0}
    record.update(changes)
    record["TotalCharges"] = f"{record['tenure'] * record['MonthlyCharges']:.2f}"
    return record


PROFILES = {
    "fiber, new, electronic check": customer(),
    "fiber, senior, streaming": customer(SeniorCitizen=1, StreamingTV="Yes", StreamingMovies="Yes",
                                         MonthlyCharges=100.0, tenure=24),
    "DSL, family, card": customer(InternetService="DSL", Partner="Yes", Dependents="Yes", tenure=30,
                                  PaymentMethod="Credit card (automatic)", MonthlyCharges=55.0, PaperlessBilling="No"),
    "DSL, mailed check": customer(InternetService="DSL", PaymentMethod="Mailed check", MonthlyCharges=45.0, tenure=6),
    "phone only": customer(InternetService="No", MonthlyCharges=20.0, tenure=18, PaymentMethod="Mailed check",
                           **{extra: "No internet service" for extra in INTERNET_EXTRAS}),
    "fiber, long-standing, bank": customer(tenure=50, Partner="Yes", PaymentMethod="Bank transfer (automatic)",
                                           MonthlyCharges=95.0, OnlineBackup="Yes"),
}
WITH_INTERNET = [name for name, c in PROFILES.items() if c["InternetService"] != "No"]


@pytest.fixture(scope="module")
def model(config):
    path = config.models_dir / config.inference.artifact
    if not path.is_file():
        pytest.skip("models/churn_model.joblib not built; run scripts/package_model.py")
    return load_model(path, config)


def scores(model, records) -> np.ndarray:
    return predict(list(records), model)["churn_score"].to_numpy()


def _without_total(record):
    return {k: v for k, v in record.items() if k != "TotalCharges"}


@pytest.mark.parametrize("profile", PROFILES)
class TestDirectionalExpectations:
    def test_longer_contracts_do_not_raise_the_score(self, model, profile):
        base = _without_total(PROFILES[profile])
        monthly, one_year, two_year = scores(model, [customer(**{**base, "Contract": c})
                                                     for c in ("Month-to-month", "One year", "Two year")])
        assert one_year <= monthly + STEP_SLACK and two_year <= one_year + STEP_SLACK
        assert monthly - two_year >= MIN_CONTRACT_EFFECT

    def test_longer_tenure_does_not_raise_the_score(self, model, profile):
        base = _without_total(PROFILES[profile])
        sweep = scores(model, [customer(**{**base, "tenure": t}) for t in TENURES])
        steps = np.diff(sweep)
        assert steps.max() <= STEP_SLACK, f"tenure {TENURES} gave {np.round(sweep, 3).tolist()}"
        assert sweep[0] - sweep[-1] >= MIN_TENURE_EFFECT

    def test_gender_barely_matters(self, model, profile):
        female, male = scores(model, [{**PROFILES[profile], "gender": g} for g in ("Female", "Male")])
        assert abs(female - male) <= GENDER_LIMIT


@pytest.mark.parametrize("profile", WITH_INTERNET)
@pytest.mark.parametrize("service", ["TechSupport", "OnlineSecurity"])
def test_support_services_do_not_raise_the_score(model, profile, service):
    without, with_service = scores(model, [{**PROFILES[profile], service: v} for v in ("No", "Yes")])
    assert with_service <= without + SUPPORT_SLACK


class TestInvariance:
    def test_the_customer_id_does_not_matter(self, model):
        records = list(PROFILES.values())
        renamed = [{**r, "customerID": f"OTHER-{i}"} for i, r in enumerate(records)]
        np.testing.assert_array_equal(scores(model, records), scores(model, renamed))

    def test_a_customer_scores_the_same_alone_or_in_a_batch(self, model):
        records = list(PROFILES.values())
        alone = np.concatenate([scores(model, [r]) for r in records])
        np.testing.assert_allclose(scores(model, records), alone, rtol=0, atol=1e-12)

    def test_row_order_does_not_matter(self, model):
        records = [{**r, "customerID": name} for name, r in PROFILES.items()]
        forward = predict(records, model).set_index("customerID")
        backward = predict(records[::-1], model).set_index("customerID")
        pd.testing.assert_frame_equal(forward, backward.loc[forward.index])

    def test_the_outputs_tell_one_story(self, model):
        """Higher score -> higher probability -> same or higher band, for every profile and tenure."""
        records = [customer(**{**_without_total(p), "tenure": t}) for p in PROFILES.values() for t in TENURES]
        out = predict(records, model).sort_values("churn_score")
        order = {band["name"]: i for i, band in enumerate(model["risk_bands"])}
        assert out["churn_probability"].is_monotonic_increasing
        assert out["risk_band"].map(order).is_monotonic_increasing
