"""Configuration and core scoring formula for the MMR stronger summarization system."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MMRConfig:
    """Hyperparameters for MMR sentence selection."""

    max_summary_sentences: int = 3
    lambda_relevance: float = 0.70


DEFAULT_MMR_CONFIG = MMRConfig()


def mmr_score(relevance: float, redundancy: float, lambda_relevance: float) -> float:
    """Return Maximal Marginal Relevance score.

    Formula:
        MMR = lambda * relevance - (1 - lambda) * redundancy
    """

    if not 0.0 <= lambda_relevance <= 1.0:
        raise ValueError("lambda_relevance must be in [0, 1].")
    return (lambda_relevance * relevance) - ((1.0 - lambda_relevance) * redundancy)
