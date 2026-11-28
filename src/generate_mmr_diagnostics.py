"""Generate sentence-level diagnostic artifacts for the MMR stronger system."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

try:
    from src.mmr_config import DEFAULT_MMR_CONFIG
    from src.mmr_selector import select_mmr_sentences
except ModuleNotFoundError:
    from mmr_config import DEFAULT_MMR_CONFIG
    from mmr_selector import select_mmr_sentences


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
SEED = 42

INPUT_SPLIT_FILES = {
    "train": DATA_DIR / "xsum_train_preprocessed.jsonl",
    "dev": DATA_DIR / "xsum_dev_preprocessed.jsonl",
    "test": DATA_DIR / "xsum_test_preprocessed.jsonl",
}

OUTPUT_DIAGNOSTIC_FILES = {
    "train": RESULTS_DIR / "mmr_train_diagnostics.jsonl",
    "dev": RESULTS_DIR / "mmr_dev_diagnostics.jsonl",
    "test": RESULTS_DIR / "mmr_test_diagnostics.jsonl",
}

OUTPUT_REPRESENTATIVE_PATH = RESULTS_DIR / "mmr_representative_examples.json"
OUTPUT_META_PATH = RESULTS_DIR / "mmr_diagnostics_metadata.json"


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


def _build_sentence_diagnostics(
    article_sentences: list[str],
    relevance_scores: list[float],
    selection_steps: list[dict[str, object]],
) -> list[dict[str, object]]:
    selected_step_by_index: dict[int, int] = {}
    max_redundancy_by_index = {index: 0.0 for index in range(len(article_sentences))}
    max_mmr_by_index = {index: float("-inf") for index in range(len(article_sentences))}

    for step in selection_steps:
        step_number = int(step["step"])
        selected_index = int(step["selected_sentence_index"])
        selected_step_by_index[selected_index] = step_number

        candidates = step["candidates"]
        if not isinstance(candidates, list):
            raise ValueError("selection_steps candidates must be a list")

        for candidate in candidates:
            sentence_index = int(candidate["sentence_index"])
            redundancy = float(candidate["redundancy"])
            mmr_value = float(candidate["mmr_score"])
            max_redundancy_by_index[sentence_index] = max(max_redundancy_by_index[sentence_index], redundancy)
            max_mmr_by_index[sentence_index] = max(max_mmr_by_index[sentence_index], mmr_value)

    sentence_diagnostics: list[dict[str, object]] = []
    for index, sentence in enumerate(article_sentences):
        max_mmr_value = max_mmr_by_index[index]
        if max_mmr_value == float("-inf"):
            max_mmr_value = 0.0

        sentence_diagnostics.append(
            {
                "sentence_index": index,
                "sentence_text": sentence,
                "relevance_score": float(relevance_scores[index]),
                "max_redundancy_score": float(max_redundancy_by_index[index]),
                "max_mmr_score": float(max_mmr_value),
                "is_selected": index in selected_step_by_index,
                "selected_at_step": selected_step_by_index.get(index),
            }
        )

    return sentence_diagnostics


def _build_diagnostic_row(row: dict[str, object]) -> dict[str, object]:
    row_id = str(row.get("id", "")).strip()
    reference_summary = row.get("reference_summary", "")
    article_sentences = row.get("article_sentences", [])

    if not row_id:
        raise ValueError("Row is missing id")
    if not isinstance(reference_summary, str):
        raise ValueError(f"Row {row_id}: reference_summary must be a string")
    if not isinstance(article_sentences, list) or not all(isinstance(sentence, str) for sentence in article_sentences):
        raise ValueError(f"Row {row_id}: article_sentences must be a list[str]")

    selection = select_mmr_sentences(article_sentences, config=DEFAULT_MMR_CONFIG)
    selected_indices = [int(index) for index in selection["selected_indices"]]
    selected_index_set = set(selected_indices)
    rejected_indices = [index for index in range(len(article_sentences)) if index not in selected_index_set]

    selected_sentences = [article_sentences[index] for index in selected_indices]
    prediction_summary = " ".join(sentence.strip() for sentence in selected_sentences if sentence.strip()).strip()
    if not prediction_summary:
        raise ValueError(f"Row {row_id}: generated empty prediction summary")

    relevance_scores = selection["relevance_scores"]
    selection_steps = selection["selection_steps"]
    if not isinstance(relevance_scores, list) or not isinstance(selection_steps, list):
        raise ValueError(f"Row {row_id}: invalid selection diagnostics payload")

    sentence_diagnostics = _build_sentence_diagnostics(article_sentences, relevance_scores, selection_steps)

    return {
        "id": row_id,
        "num_article_sentences": len(article_sentences),
        "prediction_summary": prediction_summary,
        "reference_summary": reference_summary.strip(),
        "selected_sentence_indices": selected_indices,
        "rejected_sentence_indices": rejected_indices,
        "sentence_level_diagnostics": sentence_diagnostics,
        "selection_steps": selection_steps,
        "config": selection["config"],
    }


def _pick_representative_examples(
    split_name: str,
    diagnostic_rows: list[dict[str, object]],
    target_count: int = 3,
) -> list[dict[str, object]]:
    if not diagnostic_rows:
        return []

    sentence_counts = np.array([int(row["num_article_sentences"]) for row in diagnostic_rows], dtype=float)
    quantiles = np.linspace(0.25, 0.75, target_count)
    targets = np.quantile(sentence_counts, quantiles)

    chosen_indices: list[int] = []
    for target in targets:
        ranked = sorted(
            range(len(diagnostic_rows)),
            key=lambda idx: (
                abs(int(diagnostic_rows[idx]["num_article_sentences"]) - target),
                int(diagnostic_rows[idx]["num_article_sentences"]),
                idx,
            ),
        )
        for idx in ranked:
            if idx not in chosen_indices:
                chosen_indices.append(idx)
                break

    representatives: list[dict[str, object]] = []
    for idx in chosen_indices:
        row = diagnostic_rows[idx]
        sentence_diagnostics = row["sentence_level_diagnostics"]
        if not isinstance(sentence_diagnostics, list):
            raise ValueError("sentence_level_diagnostics must be a list")

        selected_sentences = [
            item["sentence_text"]
            for item in sentence_diagnostics
            if isinstance(item, dict) and item.get("is_selected") is True
        ]

        representatives.append(
            {
                "split": split_name,
                "id": row["id"],
                "num_article_sentences": row["num_article_sentences"],
                "selected_sentence_indices": row["selected_sentence_indices"],
                "rejected_sentence_count": len(row["rejected_sentence_indices"]),
                "selected_sentences": selected_sentences,
                "prediction_summary": row["prediction_summary"],
                "reference_summary": row["reference_summary"],
            }
        )

    return representatives


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    stats_by_split: dict[str, dict[str, int]] = {}
    representative_examples: list[dict[str, object]] = []

    for split_name, input_path in INPUT_SPLIT_FILES.items():
        if not input_path.exists():
            raise FileNotFoundError(f"Required input file not found: {input_path}")

        rows = _load_jsonl(input_path)
        diagnostics = [_build_diagnostic_row(row) for row in rows]
        output_path = OUTPUT_DIAGNOSTIC_FILES[split_name]
        _write_jsonl(output_path, diagnostics)

        stats_by_split[split_name] = {
            "input_rows": len(rows),
            "diagnostic_rows": len(diagnostics),
        }

        if split_name == "dev":
            representative_examples = _pick_representative_examples(split_name, diagnostics, target_count=3)

    with OUTPUT_REPRESENTATIVE_PATH.open("w", encoding="utf-8") as file:
        json.dump(representative_examples, file, indent=2, ensure_ascii=False)

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "method": "mmr_tfidf_sentence_selection",
        "config": {
            "lambda_relevance": DEFAULT_MMR_CONFIG.lambda_relevance,
            "max_summary_sentences": DEFAULT_MMR_CONFIG.max_summary_sentences,
        },
        "input_files": {split: str(path) for split, path in INPUT_SPLIT_FILES.items()},
        "output_diagnostic_files": {split: str(path) for split, path in OUTPUT_DIAGNOSTIC_FILES.items()},
        "representative_examples_file": str(OUTPUT_REPRESENTATIVE_PATH),
        "stats_by_split": stats_by_split,
    }
    with OUTPUT_META_PATH.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print("MMR diagnostics generation complete.")
    for split in ("train", "dev", "test"):
        stats = stats_by_split[split]
        print(f"{split}: input={stats['input_rows']} diagnostics={stats['diagnostic_rows']}")
    print(f"Representative examples: {OUTPUT_REPRESENTATIVE_PATH}")
    print(f"Metadata: {OUTPUT_META_PATH}")


if __name__ == "__main__":
    main()
