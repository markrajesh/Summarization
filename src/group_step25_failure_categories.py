"""Group Step 24 failure examples into recurring categories for Step 25."""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

STEP24_INPUT_PATH = RESULTS_DIR / "step24_representative_test_examples.json"
OUTPUT_JSON_PATH = RESULTS_DIR / "step25_failure_categories.json"
OUTPUT_CSV_PATH = RESULTS_DIR / "step25_failure_categories_table.csv"

MIN_FAILURES_REQUIRED = 3
MIN_RECURRING_CATEGORY_COUNT = 2

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9']+")
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "that",
    "the",
    "to",
    "was",
    "were",
    "will",
    "with",
}


def _tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_PATTERN.findall(text)]


def _content_tokens(text: str) -> list[str]:
    return [token for token in _tokenize(text) if token not in STOPWORDS]


def _load_step24_payload(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError("Step 24 payload must be a JSON object.")
    return payload


def _build_failure_metrics(example: dict[str, Any]) -> dict[str, Any]:
    example_id = str(example.get("id", "")).strip()
    reference = str(example.get("reference_summary", "")).strip()
    prediction = str(example.get("prediction_summary", "")).strip()
    num_article_sentences = int(example.get("num_article_sentences", 0))
    selected_indices = example.get("selected_sentence_indices", [])
    rouge = example.get("rouge", {})

    if not example_id:
        raise ValueError("Failure example missing id.")
    if not reference or not prediction:
        raise ValueError(f"Failure example {example_id} is missing summary text.")
    if not isinstance(selected_indices, list):
        raise ValueError(f"Failure example {example_id} has invalid selected_sentence_indices.")
    if not isinstance(rouge, dict):
        raise ValueError(f"Failure example {example_id} has invalid rouge metrics.")

    ref_tokens = _tokenize(reference)
    pred_tokens = _tokenize(prediction)
    ref_content = _content_tokens(reference)
    pred_content = _content_tokens(prediction)
    ref_content_set = set(ref_content)
    pred_content_set = set(pred_content)

    pred_to_ref_ratio = (len(pred_tokens) / len(ref_tokens)) if ref_tokens else 0.0
    content_overlap_count = len(ref_content_set & pred_content_set)
    content_recall = (
        content_overlap_count / len(ref_content_set) if ref_content_set else 0.0
    )
    selected_span = (
        max(int(index) for index in selected_indices) - min(int(index) for index in selected_indices)
        if selected_indices
        else 0
    )

    return {
        "id": example_id,
        "num_article_sentences": num_article_sentences,
        "selected_sentence_indices": [int(index) for index in selected_indices],
        "selected_index_span": selected_span,
        "reference_summary": reference,
        "prediction_summary": prediction,
        "rouge": {
            "rouge1_f1": float(rouge.get("rouge1_f1", 0.0)),
            "rouge2_f1": float(rouge.get("rouge2_f1", 0.0)),
            "rougeL_f1": float(rouge.get("rougeL_f1", 0.0)),
            "composite_f1_mean": float(rouge.get("composite_f1_mean", 0.0)),
        },
        "derived_metrics": {
            "reference_token_count": len(ref_tokens),
            "prediction_token_count": len(pred_tokens),
            "prediction_to_reference_token_ratio": pred_to_ref_ratio,
            "reference_content_unique_count": len(ref_content_set),
            "prediction_content_unique_count": len(pred_content_set),
            "content_overlap_unique_count": content_overlap_count,
            "content_overlap_recall": content_recall,
        },
    }


def _assign_categories(failure: dict[str, Any]) -> list[str]:
    derived = failure["derived_metrics"]
    rouge = failure["rouge"]
    num_article_sentences = int(failure["num_article_sentences"])
    selected_span = int(failure["selected_index_span"])

    categories: list[str] = []

    if float(derived["prediction_to_reference_token_ratio"]) >= 2.5:
        categories.append("compression_mismatch")

    if (
        float(derived["content_overlap_recall"]) < 0.35
        or float(rouge["rouge1_f1"]) < 0.08
    ):
        categories.append("focus_mismatch_low_overlap")

    if num_article_sentences >= 35 and selected_span >= 15:
        categories.append("long_document_salience_drift")

    if not categories:
        categories.append("other_failure")

    return categories


def _write_csv(path: Path, failures: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "id",
                "assigned_categories",
                "num_article_sentences",
                "selected_sentence_indices",
                "selected_index_span",
                "composite_f1_mean",
                "rouge1_f1",
                "prediction_to_reference_token_ratio",
                "content_overlap_recall",
            ]
        )

        for row in failures:
            writer.writerow(
                [
                    row["id"],
                    "|".join(row["assigned_categories"]),
                    row["num_article_sentences"],
                    json.dumps(row["selected_sentence_indices"]),
                    row["selected_index_span"],
                    f"{float(row['rouge']['composite_f1_mean']):.6f}",
                    f"{float(row['rouge']['rouge1_f1']):.6f}",
                    f"{float(row['derived_metrics']['prediction_to_reference_token_ratio']):.6f}",
                    f"{float(row['derived_metrics']['content_overlap_recall']):.6f}",
                ]
            )


def main() -> None:
    step24_payload = _load_step24_payload(STEP24_INPUT_PATH)
    selected_examples = step24_payload.get("selected_examples", [])
    if not isinstance(selected_examples, list):
        raise ValueError("Step 24 payload selected_examples must be a list.")

    failure_examples = [
        row
        for row in selected_examples
        if isinstance(row, dict) and bool(row.get("is_failure")) is True
    ]
    if len(failure_examples) < MIN_FAILURES_REQUIRED:
        raise ValueError(
            f"Step 24 must provide at least {MIN_FAILURES_REQUIRED} failures, got {len(failure_examples)}."
        )

    failure_rows: list[dict[str, Any]] = []
    category_counts: dict[str, int] = {}
    for raw_example in failure_examples:
        failure = _build_failure_metrics(raw_example)
        categories = _assign_categories(failure)
        failure["assigned_categories"] = categories
        failure_rows.append(failure)
        for category in categories:
            category_counts[category] = category_counts.get(category, 0) + 1

    recurring_categories = sorted(
        [
            category
            for category, count in category_counts.items()
            if count >= MIN_RECURRING_CATEGORY_COUNT
        ]
    )
    if len(recurring_categories) < 2:
        raise ValueError(
            "Step 25 requires at least 2 recurring failure categories (count >= 2)."
        )

    category_definitions = {
        "compression_mismatch": (
            "Predicted extractive summary is much longer than the concise reference "
            "(prediction/reference token ratio >= 2.5), indicating poor compression."
        ),
        "focus_mismatch_low_overlap": (
            "Predicted summary under-covers reference key content "
            "(low content-token overlap recall or very low ROUGE-1), indicating focus drift."
        ),
        "long_document_salience_drift": (
            "On long articles, selected sentences are widely separated and may track local details "
            "instead of the global headline claim (num sentences >= 35 and selected span >= 15)."
        ),
        "other_failure": "Fallback category when no primary rule fires.",
    }

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "task": "step_25_group_failures_into_categories",
        "input_file": str(STEP24_INPUT_PATH),
        "selection_basis_note": (
            "Failure set comes from Step 24 representative test selection using bottom composite-ROUGE band."
        ),
        "category_rules": {
            "compression_mismatch": "prediction_to_reference_token_ratio >= 2.5",
            "focus_mismatch_low_overlap": "content_overlap_recall < 0.35 OR rouge1_f1 < 0.08",
            "long_document_salience_drift": "num_article_sentences >= 35 AND selected_index_span >= 15",
        },
        "category_definitions": category_definitions,
        "failure_count": len(failure_rows),
        "category_counts": category_counts,
        "recurring_categories": recurring_categories,
        "failures": failure_rows,
    }

    with OUTPUT_JSON_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
    _write_csv(OUTPUT_CSV_PATH, failure_rows)

    print("Step 25 failure grouping complete.")
    print(f"Failures analyzed: {len(failure_rows)}")
    print(f"Recurring categories: {', '.join(recurring_categories)}")
    print(f"JSON: {OUTPUT_JSON_PATH}")
    print(f"CSV: {OUTPUT_CSV_PATH}")


if __name__ == "__main__":
    main()
