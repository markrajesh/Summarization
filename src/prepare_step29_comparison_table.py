"""Prepare Step 29 final comparison table and interpretation summary."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

INPUT_STEP20_EVALUATION_PATH = RESULTS_DIR / "ai_mod_test_evaluation.json"
OUTPUT_STEP29_JSON_PATH = RESULTS_DIR / "step29_comparison_summary.json"
OUTPUT_STEP29_CSV_PATH = RESULTS_DIR / "step29_comparison_table.csv"

ROUGE_KEYS = ("rouge1", "rouge2", "rougeL")


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def _build_interpretation(status: str, delta: float) -> str:
    if status == "improves":
        return f"AI-modified improves this metric by {delta:+.4f} vs baseline."
    if status == "weakens":
        return f"AI-modified degrades this metric by {delta:+.4f} vs baseline."
    return f"AI-modified is similar to baseline ({delta:+.4f})."


def _write_csv(path: Path, metric_rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "split",
                "metric",
                "baseline_f1",
                "stronger_f1",
                "ai_modified_f1",
                "delta_ai_minus_baseline",
                "status_vs_baseline",
                "delta_ai_minus_stronger",
                "status_vs_stronger",
                "short_interpretation",
            ]
        )
        for row in metric_rows:
            writer.writerow(
                [
                    row["split"],
                    row["metric"],
                    f"{float(row['baseline_f1']):.6f}",
                    f"{float(row['stronger_f1']):.6f}",
                    f"{float(row['ai_modified_f1']):.6f}",
                    f"{float(row['delta_ai_minus_baseline']):.6f}",
                    row["status_vs_baseline"],
                    f"{float(row['delta_ai_minus_stronger']):.6f}",
                    row["status_vs_stronger"],
                    row["short_interpretation"],
                ]
            )


def main() -> None:
    step20 = _load_json(INPUT_STEP20_EVALUATION_PATH)

    split = str(step20.get("split", "test"))
    threshold = float(step20.get("similarity_delta_threshold", 0.002))
    comparison = step20.get("metric_comparison", {})
    if not isinstance(comparison, dict):
        raise ValueError("Step 20 evaluation must include metric_comparison.")

    metric_rows: list[dict[str, Any]] = []
    counts_vs_baseline = {"improves": 0, "stays_similar": 0, "weakens": 0}
    counts_vs_stronger = {"improves": 0, "stays_similar": 0, "weakens": 0}

    for metric in ROUGE_KEYS:
        metric_row = comparison.get(metric)
        if not isinstance(metric_row, dict):
            raise ValueError(f"Missing metric comparison row for {metric}.")

        baseline_value = float(metric_row["baseline"])
        stronger_value = float(metric_row["stronger"])
        ai_value = float(metric_row["ai_modified_final"])
        delta_vs_baseline = float(metric_row["delta_ai_minus_baseline"])
        status_vs_baseline = str(metric_row["status_vs_baseline"])
        delta_vs_stronger = float(metric_row["delta_ai_minus_stronger"])
        status_vs_stronger = str(metric_row["status_vs_stronger"])

        if status_vs_baseline not in counts_vs_baseline:
            raise ValueError(f"Unexpected baseline status for {metric}: {status_vs_baseline}")
        if status_vs_stronger not in counts_vs_stronger:
            raise ValueError(f"Unexpected stronger status for {metric}: {status_vs_stronger}")

        counts_vs_baseline[status_vs_baseline] += 1
        counts_vs_stronger[status_vs_stronger] += 1

        metric_rows.append(
            {
                "split": split,
                "metric": metric,
                "baseline_f1": baseline_value,
                "stronger_f1": stronger_value,
                "ai_modified_f1": ai_value,
                "delta_ai_minus_baseline": delta_vs_baseline,
                "status_vs_baseline": status_vs_baseline,
                "delta_ai_minus_stronger": delta_vs_stronger,
                "status_vs_stronger": status_vs_stronger,
                "short_interpretation": _build_interpretation(status_vs_baseline, delta_vs_baseline),
            }
        )

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "task": "step_29_prepare_comparison_table",
        "input_source": str(INPUT_STEP20_EVALUATION_PATH),
        "split": split,
        "similarity_delta_threshold": threshold,
        "comparison_rows": metric_rows,
        "status_counts": {
            "vs_baseline": counts_vs_baseline,
            "vs_stronger": counts_vs_stronger,
        },
        "overall_interpretation": (
            "On test data, the final AI-modified system improves one metric (ROUGE-1), stays "
            "similar on ROUGE-2 and ROUGE-L vs baseline, and stays similar to the stronger system "
            "on all ROUGE metrics."
        ),
    }

    with OUTPUT_STEP29_JSON_PATH.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    _write_csv(OUTPUT_STEP29_CSV_PATH, metric_rows)

    print("Step 29 comparison summary complete.")
    print(f"JSON: {OUTPUT_STEP29_JSON_PATH}")
    print(f"CSV: {OUTPUT_STEP29_CSV_PATH}")


if __name__ == "__main__":
    main()
