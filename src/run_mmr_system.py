"""Generate stronger-system summaries using MMR for train/dev/test splits."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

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

OUTPUT_PREDICTION_FILES = {
    "train": RESULTS_DIR / "mmr_train_predictions.jsonl",
    "dev": RESULTS_DIR / "mmr_dev_predictions.jsonl",
    "test": RESULTS_DIR / "mmr_test_predictions.jsonl",
}

OUTPUT_META_PATH = RESULTS_DIR / "mmr_predictions_metadata.json"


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


def _build_prediction_row(row: dict[str, object]) -> dict[str, object]:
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
    selected_indices = selection["selected_indices"]
    if not isinstance(selected_indices, list):
        raise ValueError(f"Row {row_id}: selected_indices must be a list")

    selected_sentences = [article_sentences[index].strip() for index in selected_indices if article_sentences[index]]
    prediction_summary = " ".join(selected_sentences).strip()
    if not prediction_summary:
        raise ValueError(f"Row {row_id}: generated empty prediction summary")

    return {
        "id": row_id,
        "prediction_summary": prediction_summary,
        "reference_summary": reference_summary.strip(),
        "selected_sentence_indices": selected_indices,
        "selected_sentence_indices_by_mmr": selection["selected_indices_by_mmr"],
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
        "method": "mmr_tfidf_sentence_selection",
        "seed": SEED,
        "config": {
            "lambda_relevance": DEFAULT_MMR_CONFIG.lambda_relevance,
            "max_summary_sentences": DEFAULT_MMR_CONFIG.max_summary_sentences,
        },
        "input_files": {split: str(path) for split, path in INPUT_SPLIT_FILES.items()},
        "output_files": {split: str(path) for split, path in OUTPUT_PREDICTION_FILES.items()},
        "stats_by_split": split_stats,
    }

    with OUTPUT_META_PATH.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print("MMR summary generation complete.")
    for split in ("train", "dev", "test"):
        stats = split_stats[split]
        print(f"{split}: input={stats['input_rows']} output={stats['output_rows']}")
    print(f"Metadata: {OUTPUT_META_PATH}")


if __name__ == "__main__":
    main()
