"""Evaluation metrics for over-reliance detection."""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_classifier(model, X_test: pd.DataFrame, y_test: pd.Series, threshold: float = 0.5) -> Dict[str, float]:
    """Evaluate a probabilistic binary classifier."""
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, proba),
        "average_precision": average_precision_score(y_test, proba),
        "brier_score": brier_score_loss(y_test, proba),
        "positive_rate": float(np.mean(pred)),
    }


def metrics_to_frame(metrics: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Convert nested metric dictionaries into a readable table."""
    return pd.DataFrame(metrics).T.round(4)
