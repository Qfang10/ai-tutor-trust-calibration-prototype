"""Run the reproducible AI tutor over-reliance experiment."""
from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import build_baseline_model
from src.data_generator import save_dataset
from src.evaluation import evaluate_classifier, metrics_to_frame
from src.model import build_improved_model
from src.preprocessing import load_and_prepare
from src.visualization import plot_metric_comparison, plot_probability_diagnostics


def main() -> None:
    data_path = PROJECT_ROOT / "data" / "synthetic_tutor_logs.csv"
    outputs_dir = PROJECT_ROOT / "outputs"
    figures_dir = outputs_dir / "figures"
    outputs_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    save_dataset(data_path, n_students=300, interactions_per_student=16, random_state=42)
    prepared = load_and_prepare(str(data_path), test_size=0.25, random_state=42)

    baseline = build_baseline_model(prepared.baseline_features)
    improved = build_improved_model(prepared.improved_features, random_state=42)

    X_train_baseline = prepared.X_train[prepared.baseline_features]
    X_test_baseline = prepared.X_test[prepared.baseline_features]
    X_train_improved = prepared.X_train[prepared.improved_features]
    X_test_improved = prepared.X_test[prepared.improved_features]

    baseline.fit(X_train_baseline, prepared.y_train)
    improved.fit(X_train_improved, prepared.y_train)

    metrics = {
        "baseline_logistic": evaluate_classifier(baseline, X_test_baseline, prepared.y_test),
        "improved_trust_features_rf": evaluate_classifier(improved, X_test_improved, prepared.y_test),
    }
    metrics_df = metrics_to_frame(metrics)
    metrics_path = outputs_dir / "metrics.csv"
    metrics_df.to_csv(metrics_path)

    plot_metric_comparison(metrics_df, figures_dir / "metric_comparison.png")
    plot_probability_diagnostics(
        models={"baseline_logistic": baseline, "improved_trust_features_rf": improved},
        X_test={"baseline_logistic": X_test_baseline, "improved_trust_features_rf": X_test_improved},
        y_test=prepared.y_test,
        output_dir=figures_dir,
    )

    print("Experiment complete.")
    print(f"Dataset: {data_path}")
    print(f"Metrics: {metrics_path}")
    print(metrics_df)


if __name__ == "__main__":
    main()
