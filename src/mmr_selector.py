"""MMR sentence selection utilities for extractive summarization."""

from __future__ import annotations

from typing import Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from src.mmr_config import DEFAULT_MMR_CONFIG, MMRConfig, mmr_score
except ModuleNotFoundError:
    from mmr_config import DEFAULT_MMR_CONFIG, MMRConfig, mmr_score


def _sentence_vectors(article_sentences: list[str]) -> np.ndarray:
    vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
    matrix = vectorizer.fit_transform(article_sentences)
    return matrix.toarray()


def _relevance_scores(sentence_vectors: np.ndarray) -> np.ndarray:
    centroid = sentence_vectors.mean(axis=0, keepdims=True)
    return cosine_similarity(sentence_vectors, centroid).ravel()


def _candidate_redundancy(
    candidate_index: int,
    selected_indices: Iterable[int],
    sentence_vectors: np.ndarray,
) -> float:
    selected = list(selected_indices)
    if not selected:
        return 0.0

    candidate_vector = sentence_vectors[candidate_index].reshape(1, -1)
    selected_vectors = sentence_vectors[selected]
    similarities = cosine_similarity(candidate_vector, selected_vectors).ravel()
    return float(np.max(similarities))


def select_mmr_sentences(
    article_sentences: list[str],
    config: MMRConfig = DEFAULT_MMR_CONFIG,
) -> dict[str, object]:
    """Select sentence indices via greedy MMR.

    Returns diagnostics needed for downstream analysis:
      - relevance_scores: sentence-to-document relevance values
      - selection_steps: per-iteration candidate scores and chosen sentence
      - selected_indices: final chosen sentence indices (original document order)
      - selected_indices_by_mmr: selection order from greedy MMR
    """

    if not article_sentences:
        raise ValueError("article_sentences must not be empty")
    if any(not sentence.strip() for sentence in article_sentences):
        raise ValueError("article_sentences must not contain empty strings")

    max_sentences = min(config.max_summary_sentences, len(article_sentences))
    sentence_vectors = _sentence_vectors(article_sentences)
    relevance_scores = _relevance_scores(sentence_vectors)

    selected_by_mmr: list[int] = []
    remaining = set(range(len(article_sentences)))
    selection_steps: list[dict[str, object]] = []

    while len(selected_by_mmr) < max_sentences:
        candidates: list[dict[str, float | int]] = []
        for candidate_index in sorted(remaining):
            redundancy = _candidate_redundancy(candidate_index, selected_by_mmr, sentence_vectors)
            relevance = float(relevance_scores[candidate_index])
            score = float(mmr_score(relevance, redundancy, config.lambda_relevance))
            candidates.append(
                {
                    "sentence_index": candidate_index,
                    "relevance": relevance,
                    "redundancy": redundancy,
                    "mmr_score": score,
                }
            )

        best_candidate = max(
            candidates,
            key=lambda item: (
                float(item["mmr_score"]),
                float(item["relevance"]),
                -int(item["sentence_index"]),
            ),
        )
        selected_index = int(best_candidate["sentence_index"])
        selected_by_mmr.append(selected_index)
        remaining.remove(selected_index)

        selection_steps.append(
            {
                "step": len(selected_by_mmr),
                "selected_sentence_index": selected_index,
                "candidates": candidates,
            }
        )

    selected_indices = sorted(selected_by_mmr)
    selected_sentences = [article_sentences[index] for index in selected_indices]
    return {
        "selected_indices": selected_indices,
        "selected_indices_by_mmr": selected_by_mmr,
        "selected_sentences": selected_sentences,
        "relevance_scores": [float(value) for value in relevance_scores],
        "selection_steps": selection_steps,
        "config": {
            "max_summary_sentences": config.max_summary_sentences,
            "lambda_relevance": config.lambda_relevance,
        },
    }
