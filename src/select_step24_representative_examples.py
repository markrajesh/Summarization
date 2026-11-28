"""Select 8 representative test examples for Step 24 error analysis."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rouge_score import rouge_scorer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
SEED = 42

TEST_PREPROCESSED_PATH = DATA_DIR / "xsum_test_preprocessed.jsonl"
TEST_PREDICTIONS_PATH = RESULTS_DIR / "mmr_ai_final_lambda_0_70_test_predictions.jsonl"
TEST_DIAGNOSTICS_PATH = RESULTS_DIR / "mmr_test_diagnostics.jsonl"

OUTPUT_JSON_PATH = RESULTS_DIR / "step24_representative_test_examples.json"
OUTPUT_CSV_PATH = RESULTS_DIR / "step24_representative_test_examples_table.csv"

ROUGE_KEYS = ("rouge1", "rouge2", "rougeL")

TARGET_TOTAL_EXAMPLES = 8
TARGET_FAILURE_EXAMPLES = 3
TARGET_STRONG_EXAMPLES = 3
TARGET_MID_EXAMPLES = 2

FAILURE_PERCENTILE = 0.20
STRONG_PERCENTILE = 0.80
MID_LOW_PERCENTILE = 0.45
MID_HIGH_PERCENTILE = 0.55


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError(f"Expected JSON object rows in {path}")
            rows.append(payload)
    return rows


def _percentile(values: list[float], q: float) -> float:
    if not values:
        raise ValueError("Cannot compute percentile of empty values.")
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0,1].")

    sorted_values = sorted(values)
    if len(sorted_values) == 1:
        return sorted_values[0]

    position = q * (len(sorted_values) - 1)
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(sorted_values) - 1)
    weight = position - lower_index
    lower_value = sorted_values[lower_index]
    upper_value = sorted_values[upper_index]
    return lower_value + (upper_value - lower_value) * weight


def _build_scored_examples(
    predictions: list[dict[str, Any]],
    test_rows_by_id: dict[str, dict[str, Any]],
    diagnostics_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    scorer = rouge_scorer.RougeScorer(list(ROUGE_KEYS), use_stemmer=True)
    scored: list[dict[str, Any]] = []

    for row in predictions:
        example_id = str(row.get("id", "")).strip()
        prediction_summary = str(row.get("prediction_summary", "")).strip()
        reference_summary = str(row.get("reference_summary", "")).strip()
        if not example_id:
            raise ValueError("Prediction row missing id.")
        if not prediction_summary or not reference_summary:
            raise ValueError(f"Prediction row {example_id} is missing summary text.")
        if example_id not in test_rows_by_id:
            raise ValueError(f"Prediction id not found in preprocessed test split: {example_id}")
        if example_id not in diagnostics_by_id:
            raise ValueError(f"Prediction id not found in diagnostics split: {example_id}")

        score = scorer.score(reference_summary, prediction_summary)
        rouge1_f1 = float(score["rouge1"].fmeasure)
        rouge2_f1 = float(score["rouge2"].fmeasure)
        rougel_f1 = float(score["rougeL"].fmeasure)
        composite_f1 = (rouge1_f1 + rouge2_f1 + rougel_f1) / 3.0

        test_row = test_rows_by_id[example_id]
        diagnostic_row = diagnostics_by_id[example_id]

        article = str(test_row.get("article", "")).strip()
        article_sentences = test_row.get("article_sentences", [])
        selected_indices = diagnostic_row.get("selected_sentence_indices", [])

        if not article:
            raise ValueError(f"Test row {example_id} missing article.")
        if not isinstance(article_sentences, list):
            raise ValueError(f"Test row {example_id} has invalid article_sentences.")
        if not isinstance(selected_indices, list):
            raise ValueError(f"Diagnostics row {example_id} has invalid selected_sentence_indices.")

        scored.append(
            {
                "id": example_id,
                "article": article,
                "reference_summary": reference_summary,
                "prediction_summary": prediction_summary,
                "num_article_sentences": int(diagnostic_row.get("num_article_sentences", len(article_sentences))),
                "selected_sentence_indices": [int(index) for index in selected_indices],
                "rouge": {
                    "rouge1_f1": rouge1_f1,
                    "rouge2_f1": rouge2_f1,
                    "rougeL_f1": rougel_f1,
                    "composite_f1_mean": composite_f1,
                },
            }
        )

    return scored


def _pick_failures(scored: list[dict[str, Any]], failure_threshold: float) -> list[dict[str, Any]]:
    failures = [
        row
        for row in scored
        if float(row["rouge"]["composite_f1_mean"]) <= failure_threshold
    ]
    failures = sorted(
        failures,
        key=lambda row: (
            float(row["rouge"]["composite_f1_mean"]),
            str(row["id"]),
        ),
    )
    if len(failures) < TARGET_FAILURE_EXAMPLES:
        raise ValueError("Not enough failure examples available for Step 24 selection.")
    return failures[:TARGET_FAILURE_EXAMPLES]


def _pick_strong(
    scored: list[dict[str, Any]],
    selected_ids: set[str],
    strong_threshold: float,
) -> list[dict[str, Any]]:
    strong = [
        row
        for row in scored
        if str(row["id"]) not in selected_ids
        and float(row["rouge"]["composite_f1_mean"]) >= strong_threshold
    ]
    strong = sorted(
        strong,
        key=lambda row: (
            -float(row["rouge"]["composite_f1_mean"]),
            str(row["id"]),
        ),
    )
    if len(strong) < TARGET_STRONG_EXAMPLES:
        raise ValueError("Not enough strong examples available for Step 24 selection.")
    return strong[:TARGET_STRONG_EXAMPLES]


def _pick_middle(
    scored: list[dict[str, Any]],
    selected_ids: set[str],
    median_score: float,
    mid_low: float,
    mid_high: float,
) -> list[dict[str, Any]]:
    middle = [
        row
        for row in scored
        if str(row["id"]) not in selected_ids
        and mid_low <= float(row["rouge"]["composite_f1_mean"]) <= mid_high
    ]
    middle = sorted(
        middle,
        key=lambda row: (
            abs(float(row["rouge"]["composite_f1_mean"]) - median_score),
            str(row["id"]),
        ),
    )
    if len(middle) < TARGET_MID_EXAMPLES:
        raise ValueError("Not enough middle-band examples available for Step 24 selection.")
    return middle[:TARGET_MID_EXAMPLES]


def _write_table(path: Path, selected_examples: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "rank",
                "id",
                "selection_group",
                "is_failure",
                "rouge1_f1",
                "rouge2_f1",
                "rougeL_f1",
                "composite_f1_mean",
                "num_article_sentences",
                "selected_sentence_indices",
            ]
        )
        for rank, row in enumerate(selected_examples, start=1):
            rouge = row["rouge"]
            writer.writerow(
                [
                    rank,
                    row["id"],
                    row["selection_group"],
                    row["is_failure"],
                    f"{float(rouge['rouge1_f1']):.6f}",
                    f"{float(rouge['rouge2_f1']):.6f}",
                    f"{float(rouge['rougeL_f1']):.6f}",
                    f"{float(rouge['composite_f1_mean']):.6f}",
                    int(row["num_article_sentences"]),
                    json.dumps(row["selected_sentence_indices"]),
                ]
            )


def main() -> None:
    test_rows = _load_jsonl(TEST_PREPROCESSED_PATH)
    predictions = _load_jsonl(TEST_PREDICTIONS_PATH)
    diagnostics = _load_jsonl(TEST_DIAGNOSTICS_PATH)

    test_rows_by_id = {str(row.get("id", "")).strip(): row for row in test_rows}
    diagnostics_by_id = {str(row.get("id", "")).strip(): row for row in diagnostics}

    scored_examples = _build_scored_examples(predictions, test_rows_by_id, diagnostics_by_id)
    if len(scored_examples) < TARGET_TOTAL_EXAMPLES:
        raise ValueError("Not enough examples to select Step 24 representative set.")

    scores = [float(row["rouge"]["composite_f1_mean"]) for row in scored_examples]
    failure_threshold = _percentile(scores, FAILURE_PERCENTILE)
    strong_threshold = _percentile(scores, STRONG_PERCENTILE)
    mid_low = _percentile(scores, MID_LOW_PERCENTILE)
    mid_high = _percentile(scores, MID_HIGH_PERCENTILE)
    median_score = _percentile(scores, 0.50)

    failure_examples = _pick_failures(scored_examples, failure_threshold)
    selected_ids = {str(row["id"]) for row in failure_examples}

    strong_examples = _pick_strong(scored_examples, selected_ids, strong_threshold)
    selected_ids.update(str(row["id"]) for row in strong_examples)

    middle_examples = _pick_middle(scored_examples, selected_ids, median_score, mid_low, mid_high)

    selected_examples: list[dict[str, Any]] = []
    for group_name, rows in (
        ("failure", failure_examples),
        ("strong", strong_examples),
        ("middle", middle_examples),
    ):
        for row in rows:
            row_copy = dict(row)
            row_copy["selection_group"] = group_name
            row_copy["is_failure"] = group_name == "failure"
            selected_examples.append(row_copy)

    if len(selected_examples) != TARGET_TOTAL_EXAMPLES:
        raise ValueError(
            f"Expected {TARGET_TOTAL_EXAMPLES} selected examples, got {len(selected_examples)}."
        )

    selected_examples = sorted(
        selected_examples,
        key=lambda row: (
            row["selection_group"] != "failure",
            row["selection_group"] != "middle",
            float(row["rouge"]["composite_f1_mean"]),
            str(row["id"]),
        ),
    )

    failure_count = sum(1 for row in selected_examples if bool(row["is_failure"]))
    if failure_count < TARGET_FAILURE_EXAMPLES:
        raise ValueError("Step 24 requires at least 3 failures in the representative set.")

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "task": "step_24_select_representative_test_examples",
        "seed": SEED,
        "selection_method": (
            "Compute per-example ROUGE-1/ROUGE-2/ROUGE-L F1 on frozen final test predictions, "
            "then use composite mean F1 percentile bands: bottom 20% (failures), top 20% (strong), "
            "and middle 45%-55% (typical). Select exactly 3 failures (lowest composite), "
            "3 strong examples (highest composite), and 2 middle examples (closest to median)."
        ),
        "input_files": {
            "test_preprocessed": str(TEST_PREPROCESSED_PATH),
            "test_predictions": str(TEST_PREDICTIONS_PATH),
            "test_diagnostics": str(TEST_DIAGNOSTICS_PATH),
        },
        "selection_thresholds": {
            "failure_composite_f1_max_p20": failure_threshold,
            "strong_composite_f1_min_p80": strong_threshold,
            "middle_composite_f1_min_p45": mid_low,
            "middle_composite_f1_max_p55": mid_high,
            "median_composite_f1_p50": median_score,
        },
        "selection_counts": {
            "total_selected": len(selected_examples),
            "failure_selected": failure_count,
            "strong_selected": sum(1 for row in selected_examples if row["selection_group"] == "strong"),
            "middle_selected": sum(1 for row in selected_examples if row["selection_group"] == "middle"),
        },
        "selected_examples": selected_examples,
    }

    with OUTPUT_JSON_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
    _write_table(OUTPUT_CSV_PATH, selected_examples)

    print("Step 24 representative selection complete.")
    print(
        f"Selected {len(selected_examples)} examples "
        f"(failures={failure_count}, strong={TARGET_STRONG_EXAMPLES}, middle={TARGET_MID_EXAMPLES})."
    )
    print(f"JSON: {OUTPUT_JSON_PATH}")
    print(f"CSV: {OUTPUT_CSV_PATH}")


if __name__ == "__main__":
    main()
