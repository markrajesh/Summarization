"""Evaluate TF-IDF baseline summaries with ROUGE metrics."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from rouge_score import rouge_scorer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
SEED = 42

PREDICTION_FILES = {
    "dev": RESULTS_DIR / "baseline_tfidf_dev_predictions.jsonl",
    "test": RESULTS_DIR / "baseline_tfidf_test_predictions.jsonl",
}

OUTPUT_JSON_PATH = RESULTS_DIR / "baseline_rouge_scores.json"
OUTPUT_CSV_PATH = RESULTS_DIR / "baseline_rouge_scores_table.csv"

ROUGE_KEYS = ("rouge1", "rouge2", "rougeL")


def _load_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _evaluate_split(rows: list[dict[str, object]]) -> dict[str, float]:
    if not rows:
        raise ValueError("Cannot evaluate empty prediction rows.")

    scorer = rouge_scorer.RougeScorer(list(ROUGE_KEYS), use_stemmer=True)
    sums = {key: 0.0 for key in ROUGE_KEYS}

    for row in rows:
        prediction = str(row.get("prediction_summary", "")).strip()
        reference = str(row.get("reference_summary", "")).strip()
        if not prediction or not reference:
            raise ValueError("Each row must include non-empty prediction_summary and reference_summary.")

        score = scorer.score(reference, prediction)
        for key in ROUGE_KEYS:
            sums[key] += score[key].fmeasure

    count = len(rows)
    return {key: sums[key] / count for key in ROUGE_KEYS}


def _write_csv_table(path: Path, metrics_by_split: dict[str, dict[str, float]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "rouge1_f1", "rouge2_f1", "rougeL_f1"])
        for split in ("dev", "test"):
            metrics = metrics_by_split[split]
            writer.writerow(
                [
                    split,
                    f"{metrics['rouge1']:.6f}",
                    f"{metrics['rouge2']:.6f}",
                    f"{metrics['rougeL']:.6f}",
                ]
            )


def main() -> None:
    metrics_by_split: dict[str, dict[str, float]] = {}
    counts_by_split: dict[str, int] = {}

    for split, path in PREDICTION_FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"Required prediction file not found: {path}")
        rows = _load_jsonl(path)
        counts_by_split[split] = len(rows)
        metrics_by_split[split] = _evaluate_split(rows)

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "metric_definition": "Average ROUGE F1 with stemming across examples",
        "prediction_files": {split: str(path) for split, path in PREDICTION_FILES.items()},
        "example_counts": counts_by_split,
        "metrics_by_split": metrics_by_split,
    }

    with OUTPUT_JSON_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    _write_csv_table(OUTPUT_CSV_PATH, metrics_by_split)

    print("Baseline ROUGE evaluation complete.")
    for split in ("dev", "test"):
        metrics = metrics_by_split[split]
        print(
            f"{split}: "
            f"ROUGE-1={metrics['rouge1']:.4f}, "
            f"ROUGE-2={metrics['rouge2']:.4f}, "
            f"ROUGE-L={metrics['rougeL']:.4f}"
        )
    print(f"JSON report: {OUTPUT_JSON_PATH}")
    print(f"CSV table: {OUTPUT_CSV_PATH}")


if __name__ == "__main__":
    main()
