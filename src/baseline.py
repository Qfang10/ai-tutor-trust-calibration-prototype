"""Baseline model for over-reliance prediction."""
from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.preprocessing import make_preprocessor


def build_baseline_model(feature_names: list[str]) -> Pipeline:
    """Build a simple logistic regression baseline with static interaction features."""
    return Pipeline(
        steps=[
            ("preprocess", make_preprocessor(feature_names)),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
