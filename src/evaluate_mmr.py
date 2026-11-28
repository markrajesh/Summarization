"""Evaluate MMR summaries and compare ROUGE against the TF-IDF baseline."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from rouge_score import rouge_scorer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
SEED = 42

ROUGE_KEYS = ("rouge1", "rouge2", "rougeL")
SIMILARITY_DELTA_THRESHOLD = 0.002

MMR_PREDICTION_FILES = {
    "dev": RESULTS_DIR / "mmr_dev_predictions.jsonl",
    "test": RESULTS_DIR / "mmr_test_predictions.jsonl",
}

BASELINE_REPORT_PATH = RESULTS_DIR / "baseline_rouge_scores.json"

OUTPUT_MMR_JSON_PATH = RESULTS_DIR / "mmr_rouge_scores.json"
OUTPUT_MMR_CSV_PATH = RESULTS_DIR / "mmr_rouge_scores_table.csv"
OUTPUT_COMPARISON_JSON_PATH = RESULTS_DIR / "mmr_vs_baseline_comparison.json"
OUTPUT_COMPARISON_CSV_PATH = RESULTS_DIR / "mmr_vs_baseline_comparison_table.csv"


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


def _write_metric_csv(path: Path, metrics_by_split: dict[str, dict[str, float]]) -> None:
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


def _delta_status(delta: float) -> str:
    if delta > SIMILARITY_DELTA_THRESHOLD:
        return "improves"
    if delta < -SIMILARITY_DELTA_THRESHOLD:
        return "weakens"
    return "stays_similar"


def _build_comparison(
    baseline_metrics: dict[str, dict[str, float]],
    mmr_metrics: dict[str, dict[str, float]],
) -> dict[str, dict[str, dict[str, float | str]]]:
    comparison: dict[str, dict[str, dict[str, float | str]]] = {}
    for split in ("dev", "test"):
        comparison[split] = {}
        for key in ROUGE_KEYS:
            baseline_value = float(baseline_metrics[split][key])
            mmr_value = float(mmr_metrics[split][key])
            delta = mmr_value - baseline_value
            comparison[split][key] = {
                "baseline": baseline_value,
                "mmr": mmr_value,
                "delta_mmr_minus_baseline": delta,
                "status": _delta_status(delta),
            }
    return comparison


def _write_comparison_csv(path: Path, comparison: dict[str, dict[str, dict[str, float | str]]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "split",
                "metric",
                "baseline_f1",
                "mmr_f1",
                "delta_mmr_minus_baseline",
                "status",
            ]
        )

        for split in ("dev", "test"):
            for key in ROUGE_KEYS:
                row = comparison[split][key]
                writer.writerow(
                    [
                        split,
                        key,
                        f"{float(row['baseline']):.6f}",
                        f"{float(row['mmr']):.6f}",
                        f"{float(row['delta_mmr_minus_baseline']):.6f}",
                        str(row["status"]),
                    ]
                )


def main() -> None:
    if not BASELINE_REPORT_PATH.exists():
        raise FileNotFoundError(
            f"Baseline report not found: {BASELINE_REPORT_PATH}. Run evaluate_baseline.py first."
        )

    with BASELINE_REPORT_PATH.open("r", encoding="utf-8") as file:
        baseline_report = json.load(file)
    baseline_metrics = baseline_report.get("metrics_by_split")
    if not isinstance(baseline_metrics, dict):
        raise ValueError("Baseline report is missing a valid metrics_by_split object.")

    mmr_metrics_by_split: dict[str, dict[str, float]] = {}
    mmr_counts_by_split: dict[str, int] = {}

    for split, path in MMR_PREDICTION_FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"Required MMR prediction file not found: {path}")
        rows = _load_jsonl(path)
        mmr_counts_by_split[split] = len(rows)
        mmr_metrics_by_split[split] = _evaluate_split(rows)

    mmr_report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "metric_definition": "Average ROUGE F1 with stemming across examples",
        "prediction_files": {split: str(path) for split, path in MMR_PREDICTION_FILES.items()},
        "example_counts": mmr_counts_by_split,
        "metrics_by_split": mmr_metrics_by_split,
    }
    with OUTPUT_MMR_JSON_PATH.open("w", encoding="utf-8") as file:
        json.dump(mmr_report, file, indent=2)
    _write_metric_csv(OUTPUT_MMR_CSV_PATH, mmr_metrics_by_split)

    comparison = _build_comparison(baseline_metrics, mmr_metrics_by_split)
    comparison_report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "similarity_delta_threshold": SIMILARITY_DELTA_THRESHOLD,
        "baseline_report": str(BASELINE_REPORT_PATH),
        "mmr_report": str(OUTPUT_MMR_JSON_PATH),
        "comparison_by_split": comparison,
    }
    with OUTPUT_COMPARISON_JSON_PATH.open("w", encoding="utf-8") as file:
        json.dump(comparison_report, file, indent=2)
    _write_comparison_csv(OUTPUT_COMPARISON_CSV_PATH, comparison)

    print("MMR ROUGE evaluation complete.")
    for split in ("dev", "test"):
        metrics = mmr_metrics_by_split[split]
        print(
            f"{split}: "
            f"ROUGE-1={metrics['rouge1']:.4f}, "
            f"ROUGE-2={metrics['rouge2']:.4f}, "
            f"ROUGE-L={metrics['rougeL']:.4f}"
        )
    print("Comparison vs baseline:")
    for split in ("dev", "test"):
        for key in ROUGE_KEYS:
            row = comparison[split][key]
            print(
                f"{split} {key}: "
                f"delta={float(row['delta_mmr_minus_baseline']):+.4f} "
                f"({row['status']})"
            )
    print(f"MMR JSON report: {OUTPUT_MMR_JSON_PATH}")
    print(f"MMR CSV table: {OUTPUT_MMR_CSV_PATH}")
    print(f"Comparison JSON: {OUTPUT_COMPARISON_JSON_PATH}")
    print(f"Comparison CSV: {OUTPUT_COMPARISON_CSV_PATH}")


if __name__ == "__main__":
    main()
