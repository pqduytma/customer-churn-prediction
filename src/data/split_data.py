"""Stratified, seeded train/test split.

The split happens before anything is fitted. The test set is then left alone
until final evaluation: EDA that informs modelling choices and every fitted
preprocessing statistic use the training split only.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class DataSplit:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def split_train_test(
    X: pd.DataFrame, y: pd.Series, test_size: float, random_seed: int
) -> DataSplit:
    """Stratify on the target so both splits keep the same churn rate."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_seed, stratify=y
    )
    return DataSplit(X_train, X_test, y_train, y_test)
