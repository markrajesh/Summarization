"""Download and validate a reproducible XSum subset for the project."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from datasets import Dataset, load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DATA_PATH = DATA_DIR / "xsum_subset_2000.jsonl"
OUTPUT_META_PATH = DATA_DIR / "xsum_subset_2000_metadata.json"
DATASET_NAME = "EdinburghNLP/xsum"
DATASET_URL = "https://huggingface.co/datasets/EdinburghNLP/xsum"
SPLIT = "train"
TARGET_SIZE = 2000
SEED = 42


def _validate_row(row: dict[str, str]) -> bool:
    article = row.get("article", "").strip()
    reference_summary = row.get("reference_summary", "").strip()
    return bool(article and reference_summary)


def _normalize_subset(dataset: Dataset, target_size: int) -> tuple[list[dict[str, str]], int]:
    normalized_rows: list[dict[str, str]] = []
    skipped_rows = 0

    for index, row in enumerate(dataset):
        article = row.get("document", "")
        reference_summary = row.get("summary", "")
        row_id = row.get("id", str(index))

        normalized_row = {
            "id": str(row_id),
            "article": str(article),
            "reference_summary": str(reference_summary),
        }
        if not _validate_row(normalized_row):
            skipped_rows += 1
            continue
        normalized_rows.append(normalized_row)
        if len(normalized_rows) == target_size:
            break

    if len(normalized_rows) < target_size:
        raise ValueError(
            f"Could not collect {target_size} valid rows. "
            f"Collected {len(normalized_rows)} after skipping {skipped_rows} rows."
        )

    return normalized_rows, skipped_rows


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(DATASET_NAME, split=SPLIT)
    shuffled_dataset = dataset.shuffle(seed=SEED)
    normalized_rows, skipped_rows = _normalize_subset(shuffled_dataset, TARGET_SIZE)

    with OUTPUT_DATA_PATH.open("w", encoding="utf-8") as output_file:
        for row in normalized_rows:
            output_file.write(json.dumps(row, ensure_ascii=False) + "\n")

    metadata = {
        "dataset_name": DATASET_NAME,
        "dataset_url": DATASET_URL,
        "split": SPLIT,
        "target_size": TARGET_SIZE,
        "actual_size": len(normalized_rows),
        "skipped_invalid_rows": skipped_rows,
        "shuffle_seed": SEED,
        "output_data_file": str(OUTPUT_DATA_PATH),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "fields": ["id", "article", "reference_summary"],
    }

    with OUTPUT_META_PATH.open("w", encoding="utf-8") as metadata_file:
        json.dump(metadata, metadata_file, indent=2)

    print("Dataset preparation complete.")
    print(f"Saved subset: {OUTPUT_DATA_PATH}")
    print(f"Saved metadata: {OUTPUT_META_PATH}")
    print(f"Rows saved: {len(normalized_rows)}")
    print(f"Rows skipped (empty article/summary): {skipped_rows}")


if __name__ == "__main__":
    main()
