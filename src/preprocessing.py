"""Preprocessing utilities for baseline and improved models."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET = "over_reliance"

BASELINE_FEATURES = [
    "difficulty",
    "time_pressure",
    "self_confidence",
    "hint_requested",
    "ai_suggestion_available",
    "ai_confidence_score",
    "accepted_ai_suggestion",
    "subject",
]

IMPROVED_FEATURES = BASELINE_FEATURES + [
    "prior_ai_accuracy",
    "prior_acceptance_rate",
    "ai_suggestion_correct",
    "trust_gap",
    "uncertainty_pressure",
]


@dataclass
class PreparedData:
    """Container for train/test splits and feature metadata."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    baseline_features: List[str]
    improved_features: List[str]


def add_trust_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create lightweight trust-dynamics features.

    ``trust_gap`` captures the difference between model-provided confidence and
    learner self-confidence. ``uncertainty_pressure`` combines low learner
    confidence with time pressure, a plausible condition for over-reliance.
    """
    out = df.copy()
    out["trust_gap"] = out["ai_confidence_score"] - out["self_confidence"]
    out["uncertainty_pressure"] = (1 - out["self_confidence"]) * out["time_pressure"]
    return out


def make_preprocessor(feature_names: List[str]) -> ColumnTransformer:
    """Build a column transformer for numeric and categorical columns."""
    categorical = [col for col in feature_names if col == "subject"]
    numeric = [col for col in feature_names if col not in categorical]
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )


def load_and_prepare(
    csv_path: str = "data/synthetic_tutor_logs.csv",
    test_size: float = 0.25,
    random_state: int = 42,
) -> PreparedData:
    """Load data, add derived features, and create a stratified split."""
    df = pd.read_csv(csv_path)
    df = add_trust_features(df)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return PreparedData(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        baseline_features=BASELINE_FEATURES,
        improved_features=IMPROVED_FEATURES,
    )
