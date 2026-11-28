"""Generate stronger-system summaries using MMR for train/dev/test splits."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

try:
    from src.mmr_config import DEFAULT_MMR_CONFIG, MMRConfig
    from src.mmr_selector import select_mmr_sentences
except ModuleNotFoundError:
    from mmr_config import DEFAULT_MMR_CONFIG, MMRConfig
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

DEFAULT_OUTPUT_TAG = "mmr"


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


def _build_prediction_row(row: dict[str, object], config: MMRConfig) -> dict[str, object]:
    row_id = str(row.get("id", "")).strip()
    reference_summary = row.get("reference_summary", "")
    article_sentences = row.get("article_sentences", [])

    if not row_id:
        raise ValueError("Row is missing id")
    if not isinstance(reference_summary, str):
        raise ValueError(f"Row {row_id}: reference_summary must be a string")
    if not isinstance(article_sentences, list) or not all(isinstance(sentence, str) for sentence in article_sentences):
        raise ValueError(f"Row {row_id}: article_sentences must be a list[str]")

    selection = select_mmr_sentences(article_sentences, config=config)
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


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate MMR summaries for selected data splits.")
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "dev", "test"),
        default=("train", "dev", "test"),
        help="Data splits to process (default: train dev test).",
    )
    parser.add_argument(
        "--lambda-relevance",
        type=float,
        default=DEFAULT_MMR_CONFIG.lambda_relevance,
        help=f"MMR relevance weight in [0,1] (default: {DEFAULT_MMR_CONFIG.lambda_relevance}).",
    )
    parser.add_argument(
        "--max-summary-sentences",
        type=int,
        default=DEFAULT_MMR_CONFIG.max_summary_sentences,
        help=f"Maximum extracted summary sentences (default: {DEFAULT_MMR_CONFIG.max_summary_sentences}).",
    )
    parser.add_argument(
        "--output-tag",
        default=DEFAULT_OUTPUT_TAG,
        help=(
            "Prefix used for output files. "
            "Example: output-tag=mmr_ai_lambda_0_80 writes mmr_ai_lambda_0_80_dev_predictions.jsonl."
        ),
    )
    return parser


def _output_prediction_files(output_tag: str, splits: list[str]) -> dict[str, Path]:
    return {split: RESULTS_DIR / f"{output_tag}_{split}_predictions.jsonl" for split in splits}


def _output_metadata_path(output_tag: str) -> Path:
    return RESULTS_DIR / f"{output_tag}_predictions_metadata.json"


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()

    if not 0.0 <= args.lambda_relevance <= 1.0:
        raise ValueError("--lambda-relevance must be in [0, 1].")
    if args.max_summary_sentences <= 0:
        raise ValueError("--max-summary-sentences must be > 0.")

    config = MMRConfig(
        lambda_relevance=float(args.lambda_relevance),
        max_summary_sentences=int(args.max_summary_sentences),
    )
    selected_splits = list(dict.fromkeys(args.splits))
    output_tag = str(args.output_tag).strip()
    if not output_tag:
        raise ValueError("--output-tag must not be empty.")

    output_prediction_files = _output_prediction_files(output_tag, selected_splits)
    output_meta_path = _output_metadata_path(output_tag)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    split_stats: dict[str, dict[str, int]] = {}
    for split_name in selected_splits:
        input_path = INPUT_SPLIT_FILES[split_name]
        if not input_path.exists():
            raise FileNotFoundError(f"Required input file not found: {input_path}")

        rows = _load_jsonl(input_path)
        prediction_rows = [_build_prediction_row(row, config=config) for row in rows]
        output_path = output_prediction_files[split_name]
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
            "lambda_relevance": config.lambda_relevance,
            "max_summary_sentences": config.max_summary_sentences,
        },
        "input_files": {split: str(INPUT_SPLIT_FILES[split]) for split in selected_splits},
        "output_files": {split: str(path) for split, path in output_prediction_files.items()},
        "stats_by_split": split_stats,
        "output_tag": output_tag,
    }

    with output_meta_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print("MMR summary generation complete.")
    print(f"Config: lambda={config.lambda_relevance:.4f}, max_summary_sentences={config.max_summary_sentences}")
    for split in selected_splits:
        stats = split_stats[split]
        print(f"{split}: input={stats['input_rows']} output={stats['output_rows']}")
    print(f"Metadata: {output_meta_path}")


if __name__ == "__main__":
    main()
