"""Run Step 28 depth experiment by varying summary-length factor (max selected sentences)."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rouge_score import rouge_scorer

try:
    from src.mmr_config import DEFAULT_MMR_CONFIG, MMRConfig
    from src.mmr_selector import select_mmr_sentences
except ModuleNotFoundError:
    from mmr_config import DEFAULT_MMR_CONFIG, MMRConfig
    from mmr_selector import select_mmr_sentences


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

DEV_INPUT_PATH = DATA_DIR / "xsum_dev_preprocessed.jsonl"
OUTPUT_JSON_PATH = RESULTS_DIR / "step28_depth_experiment.json"
OUTPUT_CSV_PATH = RESULTS_DIR / "step28_depth_experiment_table.csv"

ROUGE_KEYS = ("rouge1", "rouge2", "rougeL")
SUMMARY_LENGTH_VALUES = (1, 2, 3, 4)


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


def _token_count(text: str) -> int:
    return len(text.split())


def _evaluate_length_setting(rows: list[dict[str, Any]], max_summary_sentences: int) -> dict[str, Any]:
    scorer = rouge_scorer.RougeScorer(list(ROUGE_KEYS), use_stemmer=True)
    rouge_sums = {key: 0.0 for key in ROUGE_KEYS}

    prediction_token_sum = 0
    reference_token_sum = 0
    used_sentence_sum = 0

    config = MMRConfig(
        lambda_relevance=DEFAULT_MMR_CONFIG.lambda_relevance,
        max_summary_sentences=max_summary_sentences,
    )

    for row in rows:
        article_sentences = row.get("article_sentences", [])
        reference_summary = str(row.get("reference_summary", "")).strip()
        if not isinstance(article_sentences, list) or not all(
            isinstance(item, str) for item in article_sentences
        ):
            raise ValueError("article_sentences must be list[str].")
        if not reference_summary:
            raise ValueError("reference_summary must be non-empty.")

        selection = select_mmr_sentences(article_sentences, config=config)
        selected_indices = selection["selected_indices"]
        selected_sentences = [
            article_sentences[int(index)].strip()
            for index in selected_indices
            if article_sentences[int(index)].strip()
        ]
        prediction_summary = " ".join(selected_sentences).strip()
        if not prediction_summary:
            raise ValueError("Generated empty summary during Step 28 experiment.")

        scores = scorer.score(reference_summary, prediction_summary)
        for key in ROUGE_KEYS:
            rouge_sums[key] += float(scores[key].fmeasure)

        prediction_token_sum += _token_count(prediction_summary)
        reference_token_sum += _token_count(reference_summary)
        used_sentence_sum += len(selected_indices)

    count = len(rows)
    if count == 0:
        raise ValueError("Cannot evaluate empty row set.")

    return {
        "max_summary_sentences": max_summary_sentences,
        "rouge": {key: rouge_sums[key] / count for key in ROUGE_KEYS},
        "avg_prediction_tokens": prediction_token_sum / count,
        "avg_reference_tokens": reference_token_sum / count,
        "avg_prediction_to_reference_token_ratio": (
            (prediction_token_sum / count) / (reference_token_sum / count)
            if reference_token_sum > 0
            else 0.0
        ),
        "avg_selected_sentence_count": used_sentence_sum / count,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "max_summary_sentences",
                "rouge1_f1",
                "rouge2_f1",
                "rougeL_f1",
                "avg_prediction_tokens",
                "avg_reference_tokens",
                "avg_prediction_to_reference_token_ratio",
                "avg_selected_sentence_count",
            ]
        )
        for row in rows:
            rouge = row["rouge"]
            writer.writerow(
                [
                    row["max_summary_sentences"],
                    f"{float(rouge['rouge1']):.6f}",
                    f"{float(rouge['rouge2']):.6f}",
                    f"{float(rouge['rougeL']):.6f}",
                    f"{float(row['avg_prediction_tokens']):.6f}",
                    f"{float(row['avg_reference_tokens']):.6f}",
                    f"{float(row['avg_prediction_to_reference_token_ratio']):.6f}",
                    f"{float(row['avg_selected_sentence_count']):.6f}",
                ]
            )


def main() -> None:
    dev_rows = _load_jsonl(DEV_INPUT_PATH)

    results = [
        _evaluate_length_setting(dev_rows, max_summary_sentences=value)
        for value in SUMMARY_LENGTH_VALUES
    ]

    best_by_rouge1 = max(results, key=lambda row: float(row["rouge"]["rouge1"]))
    best_by_rougel = max(results, key=lambda row: float(row["rouge"]["rougeL"]))

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "task": "step_28_depth_experiment",
        "split": "dev",
        "input_file": str(DEV_INPUT_PATH),
        "factor": "max_summary_sentences",
        "fixed_settings": {
            "method": "mmr_tfidf_sentence_selection",
            "lambda_relevance": DEFAULT_MMR_CONFIG.lambda_relevance,
        },
        "hypothesis": (
            "Reducing extracted sentence count from 3 to 1-2 should improve compression and "
            "focus, but may reduce coverage; increasing beyond 3 may increase coverage but hurt precision."
        ),
        "results": results,
        "decision_summary": {
            "best_by_rouge1": {
                "max_summary_sentences": best_by_rouge1["max_summary_sentences"],
                "rouge1_f1": best_by_rouge1["rouge"]["rouge1"],
            },
            "best_by_rougeL": {
                "max_summary_sentences": best_by_rougel["max_summary_sentences"],
                "rougeL_f1": best_by_rougel["rouge"]["rougeL"],
            },
            "interpretation": (
                "This depth experiment isolates summary length only and shows the trade-off between "
                "coverage metrics and compression ratio on dev data."
            ),
        },
    }

    with OUTPUT_JSON_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    _write_csv(OUTPUT_CSV_PATH, results)

    print("Step 28 depth experiment complete.")
    print(f"Best ROUGE-1 at max_summary_sentences={best_by_rouge1['max_summary_sentences']}")
    print(f"Best ROUGE-L at max_summary_sentences={best_by_rougel['max_summary_sentences']}")
    print(f"JSON: {OUTPUT_JSON_PATH}")
    print(f"CSV: {OUTPUT_CSV_PATH}")


if __name__ == "__main__":
    main()
