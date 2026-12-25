"""Deterministic holdout evaluation with preprocessing fitted on training data only."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .datasets import DatasetStore


# Train a random forest with preprocessing and score it on held-out data.
def evaluate(store: DatasetStore, file_name: str, target: str, task: str) -> dict:
    """Fit preprocessing and a seeded random forest on training data, then return holdout metrics."""
    if task not in {"classification", "regression"}:
        raise ValueError("Task must be classification or regression.")
    X, y = store.training_data(file_name, target)
    if task == "classification":
        counts = y.value_counts()
        if len(counts) < 2 or counts.min() < 2:
            raise ValueError("Classification needs at least two classes with two rows each.")
        stratify = y
        estimator = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1)
    else:
        if not pd.api.types.is_numeric_dtype(y) or not np.isfinite(y).all():
            raise ValueError("Regression requires a finite numeric target.")
        if y.nunique() < 2:
            raise ValueError("Regression requires a nonconstant target.")
        stratify = None
        estimator = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1)
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    transforms = []
    if numeric:
        transforms.append(
            ("numeric", SimpleImputer(strategy="median", keep_empty_features=True), numeric)
        )
    if categorical:
        transforms.append(
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(strategy="most_frequent", keep_empty_features=True),
                        ),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            )
        )
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify,
    )
    pipeline = Pipeline([("preprocess", ColumnTransformer(transforms)), ("model", estimator)])
    pipeline.fit(X_train, y_train)
    predicted = pipeline.predict(X_test)
    scores = (
        {"accuracy": float(accuracy_score(y_test, predicted))}
        if task == "classification"
        else {
            "r2_score": float(r2_score(y_test, predicted)),
            "mean_squared_error": float(mean_squared_error(y_test, predicted)),
        }
    )
    return {
        "file_name": file_name,
        "target_column": target,
        "task": task,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "random_state": 42,
        "metrics": scores,
    }
