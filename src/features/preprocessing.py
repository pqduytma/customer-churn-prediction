"""Reusable scikit-learn preprocessing for the churn features.

``build_preprocessor`` returns an *unfitted* ``ColumnTransformer``:

* numerical features: ``SimpleImputer`` then (optionally) ``StandardScaler``
* categorical features: ``SimpleImputer`` then ``OneHotEncoder(handle_unknown="ignore")``

It is meant to be the first step of a ``Pipeline`` whose last step is a model.
Calling ``pipeline.fit(X_train, y_train)`` then learns the imputation values,
scaling statistics and category lists from the training rows only, and
``predict`` on new data only *applies* them. Inside cross-validation the same
holds per fold. Columns not listed as features (e.g. ``customerID``) are
dropped (``remainder="drop"``).

Unseen categories at prediction time become an all-zero block for that column
instead of an error. The encoder does not drop a reference level: with
``handle_unknown="ignore"`` a dropped level would be indistinguishable from an
unseen one, and the linear models used later are regularised, so the redundant
column is harmless.
"""
from __future__ import annotations

from collections.abc import Sequence

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import PreprocessingConfig, ProjectConfig, get_config

CATEGORICAL_FILL_VALUE = "missing"


def build_numerical_pipeline(imputation: str = "median", scale: bool = True) -> Pipeline:
    steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy=imputation))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)


def build_categorical_pipeline(imputation: str = "most_frequent") -> Pipeline:
    imputer = SimpleImputer(
        strategy=imputation,
        fill_value=CATEGORICAL_FILL_VALUE if imputation == "constant" else None,
    )
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return Pipeline([("imputer", imputer), ("encoder", encoder)])


def build_preprocessor(
    numerical_features: Sequence[str],
    categorical_features: Sequence[str],
    settings: PreprocessingConfig | None = None,
) -> ColumnTransformer:
    """An unfitted ColumnTransformer for the given feature lists."""
    overlap = set(numerical_features) & set(categorical_features)
    if overlap:
        raise ValueError(f"features listed as both numerical and categorical: {sorted(overlap)}")
    settings = settings or PreprocessingConfig("median", "most_frequent", True)
    return ColumnTransformer(
        transformers=[
            (
                "numerical",
                build_numerical_pipeline(settings.numerical_imputation, settings.scale_numerical),
                list(numerical_features),
            ),
            (
                "categorical",
                build_categorical_pipeline(settings.categorical_imputation),
                list(categorical_features),
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_preprocessor_from_config(config: ProjectConfig | None = None) -> ColumnTransformer:
    config = config or get_config()
    return build_preprocessor(
        config.schema.numerical_features,
        config.schema.categorical_features,
        config.preprocessing,
    )


def get_feature_names(fitted_preprocessor: ColumnTransformer) -> list[str]:
    """Output column names, e.g. ``numerical__tenure``, ``categorical__Contract_Two year``."""
    return list(fitted_preprocessor.get_feature_names_out())
