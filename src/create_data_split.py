"""Create a reproducible train/dev/test split for the prepared dataset."""

from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
INPUT_DATA_PATH = DATA_DIR / "xsum_subset_2000.jsonl"
TRAIN_PATH = DATA_DIR / "xsum_train.jsonl"
DEV_PATH = DATA_DIR / "xsum_dev.jsonl"
TEST_PATH = DATA_DIR / "xsum_test.jsonl"
SPLIT_INDEX_PATH = DATA_DIR / "xsum_split_indices.json"
SPLIT_META_PATH = DATA_DIR / "xsum_split_metadata.json"
SEED = 42
TRAIN_RATIO = 0.70
DEV_RATIO = 0.15
TEST_RATIO = 0.15


def _load_jsonl(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    if not INPUT_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Input dataset file not found: {INPUT_DATA_PATH}. Run prepare_dataset.py first."
        )

    rows = _load_jsonl(INPUT_DATA_PATH)
    total_rows = len(rows)
    if total_rows == 0:
        raise ValueError(f"Input dataset file is empty: {INPUT_DATA_PATH}")

    indices = list(range(total_rows))
    random.Random(SEED).shuffle(indices)

    train_count = int(total_rows * TRAIN_RATIO)
    dev_count = int(total_rows * DEV_RATIO)
    test_count = total_rows - train_count - dev_count

    train_indices = indices[:train_count]
    dev_indices = indices[train_count : train_count + dev_count]
    test_indices = indices[train_count + dev_count :]

    train_rows = [rows[index] for index in train_indices]
    dev_rows = [rows[index] for index in dev_indices]
    test_rows = [rows[index] for index in test_indices]

    _write_jsonl(TRAIN_PATH, train_rows)
    _write_jsonl(DEV_PATH, dev_rows)
    _write_jsonl(TEST_PATH, test_rows)

    split_indices = {
        "seed": SEED,
        "source_file": str(INPUT_DATA_PATH),
        "train_indices": train_indices,
        "dev_indices": dev_indices,
        "test_indices": test_indices,
    }
    with SPLIT_INDEX_PATH.open("w", encoding="utf-8") as file:
        json.dump(split_indices, file, indent=2)

    split_metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_file": str(INPUT_DATA_PATH),
        "seed": SEED,
        "ratios": {
            "train": TRAIN_RATIO,
            "dev": DEV_RATIO,
            "test": TEST_RATIO,
        },
        "counts": {
            "total": total_rows,
            "train": len(train_rows),
            "dev": len(dev_rows),
            "test": len(test_rows),
        },
        "output_files": {
            "train": str(TRAIN_PATH),
            "dev": str(DEV_PATH),
            "test": str(TEST_PATH),
            "indices": str(SPLIT_INDEX_PATH),
        },
    }
    with SPLIT_META_PATH.open("w", encoding="utf-8") as file:
        json.dump(split_metadata, file, indent=2)

    print("Data split complete.")
    print(f"Train: {len(train_rows)} -> {TRAIN_PATH}")
    print(f"Dev: {len(dev_rows)} -> {DEV_PATH}")
    print(f"Test: {len(test_rows)} -> {TEST_PATH}")
    print(f"Indices: {SPLIT_INDEX_PATH}")
    print(f"Metadata: {SPLIT_META_PATH}")


if __name__ == "__main__":
    main()
