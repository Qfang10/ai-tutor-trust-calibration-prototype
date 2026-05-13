"""Visualization helpers for experiment outputs."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay


def plot_metric_comparison(metrics_df: pd.DataFrame, output_path: str | Path) -> Path:
    """Save a compact bar chart comparing core metrics."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["precision", "recall", "f1", "roc_auc", "average_precision"]
    ax = metrics_df[columns].plot(kind="bar", figsize=(9, 5), rot=0)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Over-reliance detection metrics")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()
    return output_path


def plot_probability_diagnostics(models: dict, X_test: pd.DataFrame, y_test: pd.Series, output_dir: str | Path) -> list[Path]:
    """Save ROC, precision-recall, and calibration diagnostic plots."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    ax = plt.figure(figsize=(7, 5)).gca()
    for name, model in models.items():
        RocCurveDisplay.from_estimator(model, X_test[name], y_test, ax=ax, name=name)
    ax.set_title("ROC curves")
    roc_path = output_dir / "roc_curves.png"
    plt.tight_layout()
    plt.savefig(roc_path, dpi=160)
    plt.close()
    saved.append(roc_path)

    ax = plt.figure(figsize=(7, 5)).gca()
    for name, model in models.items():
        PrecisionRecallDisplay.from_estimator(model, X_test[name], y_test, ax=ax, name=name)
    ax.set_title("Precision-recall curves")
    pr_path = output_dir / "precision_recall_curves.png"
    plt.tight_layout()
    plt.savefig(pr_path, dpi=160)
    plt.close()
    saved.append(pr_path)

    ax = plt.figure(figsize=(7, 5)).gca()
    for name, model in models.items():
        proba = model.predict_proba(X_test[name])[:, 1]
        prob_true, prob_pred = calibration_curve(y_test, proba, n_bins=8, strategy="quantile")
        ax.plot(prob_pred, prob_true, marker="o", label=name)
    ax.plot([0, 1], [0, 1], linestyle="--", label="perfect calibration")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed event rate")
    ax.set_title("Calibration curve")
    ax.legend()
    cal_path = output_dir / "calibration_curve.png"
    plt.tight_layout()
    plt.savefig(cal_path, dpi=160)
    plt.close()
    saved.append(cal_path)

    return saved
