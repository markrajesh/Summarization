"""Build TF-IDF extractive summaries for the preprocessed dataset splits."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
SEED = 42
MAX_SUMMARY_SENTENCES = 3

INPUT_SPLIT_FILES = {
    "dev": DATA_DIR / "xsum_dev_preprocessed.jsonl",
    "test": DATA_DIR / "xsum_test_preprocessed.jsonl",
}

OUTPUT_PREDICTION_FILES = {
    "dev": RESULTS_DIR / "baseline_tfidf_dev_predictions.jsonl",
    "test": RESULTS_DIR / "baseline_tfidf_test_predictions.jsonl",
}

OUTPUT_META_PATH = RESULTS_DIR / "baseline_tfidf_metadata.json"


def _load_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def _select_top_sentences(article_sentences: list[str], max_sentences: int) -> tuple[list[int], list[float]]:
    if not article_sentences:
        raise ValueError("article_sentences is empty; cannot build summary")

    if len(article_sentences) <= max_sentences:
        selected_indices = list(range(len(article_sentences)))
        selected_scores = [1.0] * len(article_sentences)
        return selected_indices, selected_scores

    vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
    sentence_vectors = vectorizer.fit_transform(article_sentences)
    article_centroid = np.asarray(sentence_vectors.mean(axis=0))
    relevance_scores = cosine_similarity(sentence_vectors, article_centroid).ravel()

    ranked_indices = np.argsort(relevance_scores)[::-1][:max_sentences]
    selected_indices = sorted(int(index) for index in ranked_indices)
    selected_scores = [float(relevance_scores[index]) for index in selected_indices]
    return selected_indices, selected_scores


def _build_prediction_row(row: dict[str, object]) -> dict[str, object]:
    row_id = str(row.get("id", "")).strip()
    reference_summary = row.get("reference_summary", "")
    article_sentences = row.get("article_sentences", [])

    if not row_id:
        raise ValueError("Row is missing id")
    if not isinstance(reference_summary, str):
        raise ValueError(f"Row {row_id}: reference_summary must be a string")
    if not isinstance(article_sentences, list) or not all(
        isinstance(sentence, str) for sentence in article_sentences
    ):
        raise ValueError(f"Row {row_id}: article_sentences must be a list[str]")

    selected_indices, selected_scores = _select_top_sentences(article_sentences, MAX_SUMMARY_SENTENCES)
    selected_sentences = [article_sentences[index].strip() for index in selected_indices if article_sentences[index]]
    prediction_summary = " ".join(selected_sentences).strip()
    if not prediction_summary:
        raise ValueError(f"Row {row_id}: generated empty prediction summary")

    return {
        "id": row_id,
        "prediction_summary": prediction_summary,
        "reference_summary": reference_summary.strip(),
        "selected_sentence_indices": selected_indices,
        "selected_sentence_scores": selected_scores,
        "num_selected_sentences": len(selected_indices),
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    split_stats: dict[str, dict[str, int]] = {}

    for split_name, input_path in INPUT_SPLIT_FILES.items():
        if not input_path.exists():
            raise FileNotFoundError(f"Required input file not found: {input_path}")

        rows = _load_jsonl(input_path)
        prediction_rows = [_build_prediction_row(row) for row in rows]
        output_path = OUTPUT_PREDICTION_FILES[split_name]
        _write_jsonl(output_path, prediction_rows)

        split_stats[split_name] = {
            "input_rows": len(rows),
            "output_rows": len(prediction_rows),
        }

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": "tfidf_sentence_ranking",
        "max_summary_sentences": MAX_SUMMARY_SENTENCES,
        "seed": SEED,
        "input_files": {split: str(path) for split, path in INPUT_SPLIT_FILES.items()},
        "output_files": {split: str(path) for split, path in OUTPUT_PREDICTION_FILES.items()},
        "stats_by_split": split_stats,
    }

    with OUTPUT_META_PATH.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print("TF-IDF baseline generation complete.")
    for split in ("dev", "test"):
        stats = split_stats[split]
        print(f"{split}: input={stats['input_rows']} output={stats['output_rows']}")
    print(f"Metadata: {OUTPUT_META_PATH}")


if __name__ == "__main__":
    main()
