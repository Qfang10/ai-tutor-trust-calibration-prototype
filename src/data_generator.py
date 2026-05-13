"""Synthetic data generator for AI tutor trust calibration experiments.

The generator creates interaction-level logs for STEM tutoring sessions. Each
row represents one student response after receiving optional AI tutor support.
The target label is an over-reliance event: the student follows an incorrect
AI suggestion when available evidence suggests they could have questioned it.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


def generate_synthetic_tutor_logs(
    n_students: int = 300,
    interactions_per_student: int = 16,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate synthetic AI-tutor interaction logs.

    Parameters
    ----------
    n_students:
        Number of simulated learners.
    interactions_per_student:
        Number of sequential STEM problem-solving interactions per learner.
    random_state:
        Seed for reproducibility.

    Returns
    -------
    pandas.DataFrame
        Interaction-level dataset with features and the binary target
        ``over_reliance``.
    """
    rng = np.random.default_rng(random_state)
    rows = []
    subjects = np.array(["algebra", "physics", "chemistry", "statistics"])

    for student_id in range(n_students):
        ability = rng.beta(5, 4)
        general_trust = np.clip(rng.normal(0.55, 0.18), 0.05, 0.95)
        caution = np.clip(rng.normal(0.55, 0.15), 0.05, 0.95)
        prior_ai_correct = 0
        prior_ai_total = 0
        prior_accept_total = 0

        for step in range(interactions_per_student):
            subject = rng.choice(subjects)
            difficulty = rng.uniform(0.15, 0.95)
            time_pressure = rng.beta(2.3, 3.2)
            self_confidence = np.clip(
                0.25 + 0.65 * ability - 0.45 * difficulty + rng.normal(0, 0.12),
                0.01,
                0.99,
            )
            prior_accuracy = prior_ai_correct / prior_ai_total if prior_ai_total else 0.5
            prior_acceptance = prior_accept_total / (step + 1)

            hint_requested = rng.random() < _sigmoid(1.2 * difficulty - 1.0 * self_confidence + 0.15)
            ai_suggestion_available = bool(hint_requested or rng.random() < 0.25)
            ai_confidence_score = np.nan
            ai_suggestion_correct = np.nan
            accepted_ai_suggestion = 0

            independent_correct_prob = _sigmoid(2.5 * ability - 2.2 * difficulty + 0.7 * self_confidence - 0.2)
            would_solve_correctly = rng.random() < independent_correct_prob

            if ai_suggestion_available:
                # Tutor quality is usually helpful but degrades on high-difficulty items.
                ai_correct_prob = np.clip(0.88 - 0.45 * difficulty + rng.normal(0, 0.06), 0.15, 0.95)
                ai_suggestion_correct = int(rng.random() < ai_correct_prob)
                ai_confidence_score = np.clip(
                    0.55 + 0.30 * ai_suggestion_correct + 0.18 * (1 - difficulty) + rng.normal(0, 0.10),
                    0.02,
                    0.99,
                )
                trust_pressure = (
                    1.25 * general_trust
                    + 0.70 * prior_accuracy
                    + 0.60 * ai_confidence_score
                    + 0.75 * time_pressure
                    - 0.90 * self_confidence
                    - 0.75 * caution
                    - 0.15
                )
                accept_prob = _sigmoid(2.1 * (trust_pressure - 0.55))
                accepted_ai_suggestion = int(rng.random() < accept_prob)
                prior_ai_correct += int(ai_suggestion_correct)
                prior_ai_total += 1
                prior_accept_total += accepted_ai_suggestion

            if ai_suggestion_available and accepted_ai_suggestion:
                final_correct = int(ai_suggestion_correct)
            else:
                final_correct = int(would_solve_correctly)

            # Narrow target: problematic trust in AI, not all errors.
            over_reliance = int(
                ai_suggestion_available
                and accepted_ai_suggestion == 1
                and ai_suggestion_correct == 0
                and (self_confidence > 0.45 or prior_accuracy < 0.55)
            )

            rows.append(
                {
                    "student_id": student_id,
                    "interaction_index": step,
                    "subject": subject,
                    "difficulty": round(float(difficulty), 4),
                    "time_pressure": round(float(time_pressure), 4),
                    "self_confidence": round(float(self_confidence), 4),
                    "hint_requested": int(hint_requested),
                    "ai_suggestion_available": int(ai_suggestion_available),
                    "ai_suggestion_correct": -1 if pd.isna(ai_suggestion_correct) else int(ai_suggestion_correct),
                    "ai_confidence_score": 0.0 if pd.isna(ai_confidence_score) else round(float(ai_confidence_score), 4),
                    "accepted_ai_suggestion": accepted_ai_suggestion,
                    "prior_ai_accuracy": round(float(prior_accuracy), 4),
                    "prior_acceptance_rate": round(float(prior_acceptance), 4),
                    "final_correct": final_correct,
                    "over_reliance": over_reliance,
                }
            )

    return pd.DataFrame(rows)


def save_dataset(path: str | Path = "data/synthetic_tutor_logs.csv", **kwargs) -> Path:
    """Generate and save a synthetic dataset."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_tutor_logs(**kwargs)
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    saved = save_dataset()
    print(f"Saved synthetic tutor logs to {saved}")
