"""Explainable, leakage-free engineered features for the churn model.

``ChurnFeatureEngineer`` is a scikit-learn transformer that adds the features
listed in :data:`ENGINEERED_FEATURES`. It is **stateless**: ``fit`` learns
nothing from the data (no thresholds, no target statistics). Every band edge
and mapping is a fixed business constant. Each feature is computed from the
same row's own columns, all of which exist when a current customer is scored.
None uses the target, and none uses information from after the snapshot.

It still lives *inside* the model pipeline, so training and inference cannot
drift apart: whatever is engineered for training is engineered identically for
a new customer.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ADDON_SERVICES = (
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)
NO_SERVICE_LEVELS = {"No internet service": "No", "No phone service": "No"}
COLLAPSIBLE_COLUMNS = (*ADDON_SERVICES, "MultipleLines")
CONTRACT_MONTHS = {"Month-to-month": 1, "One year": 12, "Two year": 24}
AUTOMATIC_PAYMENT_MARKER = "(automatic)"

# Yearly bands; the last is open-ended so a customer beyond 72 months still gets a band.
TENURE_GROUP_EDGES = (0, 12, 24, 36, 48, 60, np.inf)
TENURE_GROUP_LABELS = ("0-12", "13-24", "25-36", "37-48", "49-60", "61+")

REQUIRED_INPUT_COLUMNS = ("tenure", "MonthlyCharges", "TotalCharges", "Contract", "PaymentMethod", *COLLAPSIBLE_COLUMNS)


@dataclass(frozen=True)
class FeatureDefinition:
    name: str
    kind: str  # "numerical" or "categorical"
    definition: str
    rationale: str
    source_columns: tuple[str, ...]


ENGINEERED_FEATURES: tuple[FeatureDefinition, ...] = (
    FeatureDefinition(
        "tenure_group", "categorical",
        "tenure in months, bucketed into yearly bands 0-12, 13-24, 25-36, 37-48, 49-60, 61+",
        "churn falls in steps by customer age (47% in year one vs 7% after five years); "
        "bands let a linear model capture that non-linear shape",
        ("tenure",),
    ),
    FeatureDefinition(
        "monthly_charge_change", "numerical",
        "MonthlyCharges - TotalCharges / tenure (0 when tenure is 0): the current monthly "
        "charge minus the average monthly charge paid so far",
        "positive means the customer now pays more than their historical average (a price "
        "rise or upgrade); TotalCharges/tenure alone is redundant (corr 0.996 with MonthlyCharges)",
        ("MonthlyCharges", "TotalCharges", "tenure"),
    ),
    FeatureDefinition(
        "contract_months", "numerical",
        "commitment length of the contract: Month-to-month = 1, One year = 12, Two year = 24",
        "gives the contract its natural order, from shortest to longest commitment",
        ("Contract",),
    ),
    FeatureDefinition(
        "is_auto_payment", "numerical",
        "1 if PaymentMethod is an automatic method (bank transfer or credit card), else 0",
        "automatic payers churn at 15-16% vs 19-46% for manual methods",
        ("PaymentMethod",),
    ),
    FeatureDefinition(
        "addon_service_count", "numerical",
        "number of the 6 internet add-on services the customer has (0-6)",
        "customers with fewer add-ons, especially without security or support, churn more; "
        "the count summarises service adoption in one number",
        ADDON_SERVICES,
    ),
)

FEATURES_BY_NAME = {f.name: f for f in ENGINEERED_FEATURES}
ALL_ENGINEERED = tuple(FEATURES_BY_NAME)


def check_feature_names(names) -> tuple[str, ...]:
    unknown = [n for n in names if n not in FEATURES_BY_NAME]
    if unknown:
        raise ValueError(f"unknown engineered features {unknown}; available: {list(ALL_ENGINEERED)}")
    return tuple(names)


def engineered_columns(names, kind: str) -> tuple[str, ...]:
    """Selected engineered feature names of one kind ("numerical" or "categorical"), in catalog order."""
    selected = set(check_feature_names(names))
    return tuple(f.name for f in ENGINEERED_FEATURES if f.name in selected and f.kind == kind)


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add the engineered features; optionally collapse the "No ... service" levels.

    Parameters
    ----------
    features:
        Names from :data:`ENGINEERED_FEATURES` to add (default: all of them).
    collapse_no_service_levels:
        Replace "No internet service" / "No phone service" with "No" in the add-on
        and MultipleLines columns. Those levels repeat ``InternetService == "No"`` /
        ``PhoneService == "No"`` exactly (verified in Milestone 1), so the replacement
        loses no information and removes 7 perfectly collinear one-hot columns.
    """

    def __init__(self, features: tuple[str, ...] = ALL_ENGINEERED, collapse_no_service_levels: bool = True) -> None:
        self.features = features
        self.collapse_no_service_levels = collapse_no_service_levels

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> ChurnFeatureEngineer:
        # Stateless by design: nothing is learned, so fitting on any rows is safe.
        check_feature_names(self.features)
        self._check_columns(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check_columns(X)
        out = X.copy()
        selected = set(check_feature_names(self.features))
        tenure = out["tenure"].astype(float)

        if "tenure_group" in selected:
            out["tenure_group"] = pd.cut(
                tenure, bins=list(TENURE_GROUP_EDGES), labels=list(TENURE_GROUP_LABELS), include_lowest=True
            ).astype(object)

        if "monthly_charge_change" in selected:
            average_so_far = out["TotalCharges"] / tenure.where(tenure > 0)
            out["monthly_charge_change"] = np.where(tenure > 0, out["MonthlyCharges"] - average_so_far, 0.0)
            # A missing TotalCharges on a billed customer stays missing for the imputer.
            out.loc[(tenure > 0) & out["TotalCharges"].isna(), "monthly_charge_change"] = np.nan

        if "contract_months" in selected:
            out["contract_months"] = out["Contract"].map(CONTRACT_MONTHS).astype(float)

        if "is_auto_payment" in selected:
            out["is_auto_payment"] = (
                out["PaymentMethod"].astype(str).str.contains(AUTOMATIC_PAYMENT_MARKER, regex=False).astype(float)
            )
            out.loc[out["PaymentMethod"].isna(), "is_auto_payment"] = np.nan

        if "addon_service_count" in selected:
            out["addon_service_count"] = (out[list(ADDON_SERVICES)] == "Yes").sum(axis=1).astype(float)

        if self.collapse_no_service_levels:
            for column in COLLAPSIBLE_COLUMNS:
                # mask, not replace: replace on a column that is entirely missing (one customer with a
                # blank) downcasts it and warns, a pandas behaviour deprecated for pandas 3. The result is
                # the same; the column keeps its object dtype. Found by tests/test_properties.py.
                values = out[column]
                out[column] = values.mask(values.isin(list(NO_SERVICE_LEVELS)), values.map(NO_SERVICE_LEVELS))
        return out

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        base = list(self.feature_names_in_ if input_features is None else input_features)
        selected = set(self.features)
        return np.asarray(base + [f.name for f in ENGINEERED_FEATURES if f.name in selected], dtype=object)

    @staticmethod
    def _check_columns(X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("ChurnFeatureEngineer expects a pandas DataFrame with named columns")
        missing = [c for c in REQUIRED_INPUT_COLUMNS if c not in X.columns]
        if missing:
            raise ValueError(f"ChurnFeatureEngineer is missing input columns: {missing}")
