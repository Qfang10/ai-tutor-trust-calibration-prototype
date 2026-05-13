"""Basic tests for the trust calibration prototype."""
from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import build_baseline_model
from src.data_generator import generate_synthetic_tutor_logs
from src.preprocessing import BASELINE_FEATURES, add_trust_features


def test_generator_has_expected_columns() -> None:
    df = generate_synthetic_tutor_logs(n_students=5, interactions_per_student=4, random_state=7)
    expected = {
        "student_id",
        "interaction_index",
        "subject",
        "difficulty",
        "self_confidence",
        "ai_confidence_score",
        "accepted_ai_suggestion",
        "over_reliance",
    }
    assert expected.issubset(df.columns)
    assert len(df) == 20
    assert set(df["over_reliance"].unique()).issubset({0, 1})


def test_trust_feature_engineering() -> None:
    df = generate_synthetic_tutor_logs(n_students=3, interactions_per_student=3, random_state=8)
    out = add_trust_features(df)
    assert "trust_gap" in out.columns
    assert "uncertainty_pressure" in out.columns
    assert out["trust_gap"].notna().all()


def test_baseline_model_fits_small_sample() -> None:
    df = generate_synthetic_tutor_logs(n_students=30, interactions_per_student=5, random_state=9)
    X = df[BASELINE_FEATURES]
    y = df["over_reliance"]
    model = build_baseline_model(BASELINE_FEATURES)
    model.fit(X, y)
    preds = model.predict(X.head(5))
    assert len(preds) == 5
