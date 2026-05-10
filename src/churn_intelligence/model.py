from __future__ import annotations

from dataclasses import dataclass

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from churn_intelligence.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET


@dataclass(frozen=True)
class TrainingResult:
    metrics: dict[str, float]
    model: Pipeline


def train_churn_model(features: pd.DataFrame, seed: int = 42) -> TrainingResult:
    """Train a baseline churn classifier.

    Random Forest is a practical first model: it handles non-linear behavior,
    works well on mixed business features, and exposes feature importance.
    """
    x = features[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = features[TARGET]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, stratify=y, random_state=seed
    )

    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    classifier = RandomForestClassifier(
        n_estimators=250,
        min_samples_leaf=8,
        random_state=seed,
        class_weight="balanced",
    )
    model = Pipeline(steps=[("preprocess", preprocessing), ("classifier", classifier)])
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]
    metrics = {
        "accuracy": round(accuracy_score(y_test, predictions), 3),
        "precision": round(precision_score(y_test, predictions), 3),
        "recall": round(recall_score(y_test, predictions), 3),
        "roc_auc": round(roc_auc_score(y_test, probabilities), 3),
    }

    return TrainingResult(metrics=metrics, model=model)


def save_model(model: Pipeline, path) -> None:
    joblib.dump(model, path)


def load_model(path) -> Pipeline:
    return joblib.load(path)


def score_customers(model: Pipeline, features: pd.DataFrame) -> pd.DataFrame:
    scored = features.copy()
    x = scored[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    scored["churn_probability"] = model.predict_proba(x)[:, 1]
    scored["risk_segment"] = pd.cut(
        scored["churn_probability"],
        bins=[0, 0.35, 0.65, 1],
        labels=["low", "medium", "high"],
        include_lowest=True,
    )
    return scored
