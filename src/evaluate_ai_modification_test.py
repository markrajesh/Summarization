"""Evaluate frozen AI-modified system on test split with 3-way comparison."""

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

SYSTEM_FILES = {
    "baseline_tfidf": RESULTS_DIR / "baseline_tfidf_test_predictions.jsonl",
    "stronger_mmr_lambda_0_70": RESULTS_DIR / "mmr_test_predictions.jsonl",
    "ai_modified_final_lambda_0_70": RESULTS_DIR / "mmr_ai_final_lambda_0_70_test_predictions.jsonl",
}

OUTPUT_JSON = RESULTS_DIR / "ai_mod_test_evaluation.json"
OUTPUT_TABLE_CSV = RESULTS_DIR / "ai_mod_test_3way_comparison_table.csv"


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


def _delta_status(delta: float) -> str:
    if delta > SIMILARITY_DELTA_THRESHOLD:
        return "improves"
    if delta < -SIMILARITY_DELTA_THRESHOLD:
        return "weakens"
    return "stays_similar"


def _build_metric_comparison(
    metrics_by_system: dict[str, dict[str, float]],
) -> dict[str, dict[str, float | str]]:
    baseline = metrics_by_system["baseline_tfidf"]
    stronger = metrics_by_system["stronger_mmr_lambda_0_70"]
    ai_final = metrics_by_system["ai_modified_final_lambda_0_70"]

    comparison: dict[str, dict[str, float | str]] = {}
    for metric in ROUGE_KEYS:
        baseline_value = float(baseline[metric])
        stronger_value = float(stronger[metric])
        ai_final_value = float(ai_final[metric])
        delta_vs_baseline = ai_final_value - baseline_value
        delta_vs_stronger = ai_final_value - stronger_value
        comparison[metric] = {
            "baseline": baseline_value,
            "stronger": stronger_value,
            "ai_modified_final": ai_final_value,
            "delta_ai_minus_baseline": delta_vs_baseline,
            "status_vs_baseline": _delta_status(delta_vs_baseline),
            "delta_ai_minus_stronger": delta_vs_stronger,
            "status_vs_stronger": _delta_status(delta_vs_stronger),
        }
    return comparison


def _write_table_csv(path: Path, comparison: dict[str, dict[str, float | str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "split",
                "metric",
                "baseline_f1",
                "stronger_f1",
                "ai_modified_final_f1",
                "delta_ai_minus_baseline",
                "status_vs_baseline",
                "delta_ai_minus_stronger",
                "status_vs_stronger",
            ]
        )
        for metric in ROUGE_KEYS:
            row = comparison[metric]
            writer.writerow(
                [
                    "test",
                    metric,
                    f"{float(row['baseline']):.6f}",
                    f"{float(row['stronger']):.6f}",
                    f"{float(row['ai_modified_final']):.6f}",
                    f"{float(row['delta_ai_minus_baseline']):.6f}",
                    str(row["status_vs_baseline"]),
                    f"{float(row['delta_ai_minus_stronger']):.6f}",
                    str(row["status_vs_stronger"]),
                ]
            )


def main() -> None:
    metrics_by_system: dict[str, dict[str, float]] = {}
    counts_by_system: dict[str, int] = {}

    for system_name, path in SYSTEM_FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")
        rows = _load_jsonl(path)
        counts_by_system[system_name] = len(rows)
        metrics_by_system[system_name] = _evaluate_split(rows)

    comparison = _build_metric_comparison(metrics_by_system)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "split": "test",
        "similarity_delta_threshold": SIMILARITY_DELTA_THRESHOLD,
        "system_files": {name: str(path) for name, path in SYSTEM_FILES.items()},
        "row_counts": counts_by_system,
        "metrics_by_system": metrics_by_system,
        "metric_comparison": comparison,
        "uncertainty_note": (
            "This extractive pipeline is deterministic for fixed data/config; repeated runs are not required."
        ),
    }

    with OUTPUT_JSON.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    _write_table_csv(OUTPUT_TABLE_CSV, comparison)

    print("Step 20 test evaluation complete.")
    for system_name in SYSTEM_FILES:
        metrics = metrics_by_system[system_name]
        print(
            f"{system_name}: "
            f"ROUGE-1={metrics['rouge1']:.4f}, "
            f"ROUGE-2={metrics['rouge2']:.4f}, "
            f"ROUGE-L={metrics['rougeL']:.4f}"
        )
    print("AI-modified final comparison on test:")
    for metric in ROUGE_KEYS:
        row = comparison[metric]
        print(
            f"{metric}: "
            f"vs baseline {float(row['delta_ai_minus_baseline']):+.4f} ({row['status_vs_baseline']}), "
            f"vs stronger {float(row['delta_ai_minus_stronger']):+.4f} ({row['status_vs_stronger']})"
        )
    print(f"JSON: {OUTPUT_JSON}")
    print(f"3-way CSV: {OUTPUT_TABLE_CSV}")


if __name__ == "__main__":
    main()
