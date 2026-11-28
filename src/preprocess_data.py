"""Preprocess dataset splits with consistent cleaning and sentence tokenization."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import nltk
from nltk.tokenize import sent_tokenize


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
SEED = 42

SPLIT_FILES = {
    "train": DATA_DIR / "xsum_train.jsonl",
    "dev": DATA_DIR / "xsum_dev.jsonl",
    "test": DATA_DIR / "xsum_test.jsonl",
}

OUTPUT_SPLIT_FILES = {
    "train": DATA_DIR / "xsum_train_preprocessed.jsonl",
    "dev": DATA_DIR / "xsum_dev_preprocessed.jsonl",
    "test": DATA_DIR / "xsum_test_preprocessed.jsonl",
}

OUTPUT_META_PATH = DATA_DIR / "xsum_preprocessing_metadata.json"
WHITESPACE_RE = re.compile(r"\s+")


@dataclass
class SplitStats:
    input_rows: int = 0
    output_rows: int = 0
    dropped_rows: int = 0


def _ensure_nltk_tokenizer() -> None:
    """Download the sentence tokenizer data required by the installed NLTK version."""
    resources = ("tokenizers/punkt_tab", "tokenizers/punkt")
    missing = False

    for resource in resources:
        try:
            nltk.data.find(resource)
        except LookupError:
            missing = True

    if missing:
        # Newer NLTK releases require punkt_tab; punkt is kept for compatibility.
        nltk.download("punkt_tab", quiet=True)
        nltk.download("punkt", quiet=True)

    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        try:
            nltk.data.find("tokenizers/punkt")
        except LookupError:
            raise RuntimeError(
                "NLTK sentence tokenizer data is unavailable. "
                "Run: python -c \"import nltk; nltk.download('punkt_tab'); nltk.download('punkt')\""
            )


def _normalize_text(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")
    normalized = normalized.replace("“", '"').replace("”", '"')
    normalized = normalized.replace("’", "'").replace("‘", "'")
    normalized = WHITESPACE_RE.sub(" ", normalized)
    return normalized.strip()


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


def _preprocess_row(row: dict[str, object]) -> dict[str, object] | None:
    row_id = str(row.get("id", "")).strip()
    article_raw = row.get("article", "")
    summary_raw = row.get("reference_summary", "")

    if not row_id or not isinstance(article_raw, str) or not isinstance(summary_raw, str):
        return None

    article_clean = _normalize_text(article_raw)
    summary_clean = _normalize_text(summary_raw)
    if not article_clean or not summary_clean:
        return None

    article_sentences = [sentence.strip() for sentence in sent_tokenize(article_clean) if sentence.strip()]
    if not article_sentences:
        return None

    return {
        "id": row_id,
        "article": article_clean,
        "reference_summary": summary_clean,
        "article_sentences": article_sentences,
        "num_article_sentences": len(article_sentences),
    }


def main() -> None:
    _ensure_nltk_tokenizer()

    summary_stats: dict[str, dict[str, int]] = {}
    total_input_rows = 0
    total_output_rows = 0

    for split_name, input_path in SPLIT_FILES.items():
        output_path = OUTPUT_SPLIT_FILES[split_name]
        if not input_path.exists():
            raise FileNotFoundError(f"Required split file not found: {input_path}")

        stats = SplitStats()
        rows = _load_jsonl(input_path)
        stats.input_rows = len(rows)
        total_input_rows += stats.input_rows

        processed_rows: list[dict[str, object]] = []
        for row in rows:
            processed_row = _preprocess_row(row)
            if processed_row is None:
                stats.dropped_rows += 1
                continue
            processed_rows.append(processed_row)

        stats.output_rows = len(processed_rows)
        total_output_rows += stats.output_rows
        _write_jsonl(output_path, processed_rows)

        summary_stats[split_name] = {
            "input_rows": stats.input_rows,
            "output_rows": stats.output_rows,
            "dropped_rows": stats.dropped_rows,
        }

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "input_files": {split: str(path) for split, path in SPLIT_FILES.items()},
        "output_files": {split: str(path) for split, path in OUTPUT_SPLIT_FILES.items()},
        "stats_by_split": summary_stats,
        "total_input_rows": total_input_rows,
        "total_output_rows": total_output_rows,
        "total_dropped_rows": total_input_rows - total_output_rows,
        "preprocessing": {
            "text_normalization": "line break/tab cleanup, quote normalization, whitespace collapse",
            "tokenizer": "nltk.sent_tokenize",
        },
    }

    with OUTPUT_META_PATH.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print("Preprocessing complete.")
    for split in ("train", "dev", "test"):
        split_stats = summary_stats[split]
        print(
            f"{split}: input={split_stats['input_rows']} "
            f"output={split_stats['output_rows']} dropped={split_stats['dropped_rows']}"
        )
    print(f"Metadata: {OUTPUT_META_PATH}")


if __name__ == "__main__":
    main()
