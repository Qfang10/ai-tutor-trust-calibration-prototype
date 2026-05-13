# Methodology

## Research question

This prototype asks whether trust-calibration-aware interaction features can improve detection of student over-reliance on AI tutor suggestions in STEM problem-solving sessions.

## Synthetic data design

The dataset is generated at the interaction level. Each row represents one student working on one STEM problem with possible AI tutor support. The generator simulates:

- learner ability,
- problem difficulty,
- time pressure,
- learner self-confidence,
- whether the learner requests help,
- whether the AI tutor provides a suggestion,
- whether the AI suggestion is correct,
- AI confidence score,
- whether the learner accepts the AI suggestion,
- prior AI accuracy observed by that learner,
- prior acceptance behavior,
- final answer correctness,
- an over-reliance label.

The data-generating process is not intended to represent a validated psychological model. It is a controlled simulation for testing a reproducible technical pipeline.

## Label definition

The binary target `over_reliance` is defined as:

1. an AI suggestion is available,
2. the student accepts the suggestion,
3. the suggestion is incorrect,
4. the student has a plausible basis for questioning the suggestion, represented by either moderate self-confidence or weak prior AI reliability.

This definition is intentionally narrow. It avoids labeling every incorrect answer as over-reliance.

## Baseline method

The baseline is logistic regression with class balancing. It uses static features available at a single interaction:

- problem difficulty,
- time pressure,
- self-confidence,
- hint request,
- AI suggestion availability,
- AI confidence score,
- acceptance of AI suggestion,
- STEM subject.

This baseline is interpretable and easy to reproduce.

## Improved method

The improved method is a random forest classifier using the baseline features plus trust-dynamics features:

- prior AI accuracy observed by the student,
- prior AI acceptance rate,
- `trust_gap = ai_confidence_score - self_confidence`,
- `uncertainty_pressure = (1 - self_confidence) * time_pressure`,
- AI suggestion correctness indicator from the simulated log.

The improved method is still lightweight and runs within a few minutes on a laptop.

## Evaluation metrics

The experiment reports:

- accuracy,
- precision,
- recall,
- F1,
- ROC-AUC,
- average precision,
- Brier score,
- predicted positive rate.

Plots include metric comparison, ROC curves, precision-recall curves, and calibration curves.

## Reproducibility

The main experiment is run with a fixed random seed in `experiments/run_experiment.py`. All outputs are regenerated from code rather than stored as fixed results.
