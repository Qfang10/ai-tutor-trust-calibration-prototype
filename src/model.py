"""Improved lightweight model for AI tutor over-reliance detection."""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.preprocessing import make_preprocessor


def build_improved_model(feature_names: list[str], random_state: int = 42) -> Pipeline:
    """Build an improved model using temporal trust-calibration features.

    The improved method remains laptop-friendly. It uses a random forest on
    engineered trust dynamics, avoiding heavy neural architectures.
    """
    return Pipeline(
        steps=[
            ("preprocess", make_preprocessor(feature_names)),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=160,
                    max_depth=6,
                    min_samples_leaf=10,
                    class_weight="balanced_subsample",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )
