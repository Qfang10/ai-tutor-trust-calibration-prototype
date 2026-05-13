# Research Positioning

## Relation to the person's field

The person's background shown in the provided material centers on AI-supported education, LLM integration in tutoring and feedback, student trust, over-reliance, and intelligent educational assessment. This prototype is aligned with that background because it focuses on a measurable problem at the intersection of AI tutoring and learning analytics: identifying moments when students may over-trust AI-provided support during STEM problem solving.

The project also reflects interest in algorithmic support for educational assessment. Instead of treating AI tutoring as only a content-generation tool, it models learner interaction patterns and evaluates whether trust-related features add predictive value.

## Practical relevance of the problem

LLM-based tutors can generate explanations, hints, and feedback, but their outputs may be incomplete or incorrect. A student who accepts incorrect AI guidance without verification may experience a learning breakdown even if the overall tool is useful. Measuring over-reliance can help researchers study when students benefit from AI assistance and when additional scaffolding, verification prompts, or assessment design changes may be needed.

This prototype keeps the problem intentionally small: it does not attempt to build a complete tutor or classroom platform. It studies one technical question about detecting over-reliance from interaction logs.

## Demonstration of technical implementation ability

The repository demonstrates the ability to translate a research idea into a reproducible technical implementation by including:

- a documented synthetic data-generation process,
- a clear operational definition of the target event,
- a baseline model,
- an improved model with trust-dynamics features,
- standard evaluation metrics,
- visual diagnostics,
- a single experiment script that regenerates data and results,
- tests for core functionality,
- methodology and limitation documentation.

The implementation uses lightweight Python tools and is designed to run locally within a few minutes. This makes it suitable as a focused research prototype rather than a broad industry system.
