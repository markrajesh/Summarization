"""Evaluate AI-modified dev predictions against baseline and stronger systems."""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from rouge_score import rouge_scorer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
SEED = 42

SIMILARITY_DELTA_THRESHOLD = 0.002
ROUGE_KEYS = ("rouge1", "rouge2", "rougeL")

SYSTEM_FILES = {
    "baseline_tfidf": RESULTS_DIR / "baseline_tfidf_dev_predictions.jsonl",
    "stronger_mmr_lambda_0_70": RESULTS_DIR / "mmr_dev_predictions.jsonl",
    "ai_modified_mmr_lambda_0_80": RESULTS_DIR / "mmr_ai_lambda_0_80_dev_predictions.jsonl",
}

OUTPUT_JSON = RESULTS_DIR / "ai_mod_dev_comparison.json"
OUTPUT_METRICS_CSV = RESULTS_DIR / "ai_mod_dev_metrics_table.csv"
OUTPUT_COMPARISON_CSV = RESULTS_DIR / "ai_mod_dev_vs_stronger_table.csv"


def _load_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _tokenize_words(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


def _repetition_ratio(text: str) -> float:
    tokens = _tokenize_words(text)
    if not tokens:
        return 0.0
    unique = len(set(tokens))
    return 1.0 - (unique / len(tokens))


def _score_system(rows: list[dict[str, object]]) -> dict[str, float]:
    if not rows:
        raise ValueError("Cannot evaluate empty rows.")

    scorer = rouge_scorer.RougeScorer(list(ROUGE_KEYS), use_stemmer=True)
    rouge_f1_sums = {key: 0.0 for key in ROUGE_KEYS}
    rouge_recall_sums = {"rouge1": 0.0, "rougeL": 0.0}
    repetition_sum = 0.0

    for row in rows:
        prediction = str(row.get("prediction_summary", "")).strip()
        reference = str(row.get("reference_summary", "")).strip()
        if not prediction or not reference:
            raise ValueError("Each row must include non-empty prediction_summary and reference_summary.")

        score = scorer.score(reference, prediction)
        for key in ROUGE_KEYS:
            rouge_f1_sums[key] += score[key].fmeasure
        rouge_recall_sums["rouge1"] += score["rouge1"].recall
        rouge_recall_sums["rougeL"] += score["rougeL"].recall
        repetition_sum += _repetition_ratio(prediction)

    count = float(len(rows))
    avg_rouge_f1 = {key: rouge_f1_sums[key] / count for key in ROUGE_KEYS}
    avg_coverage_proxy = rouge_recall_sums["rouge1"] / count
    avg_missing_info_proxy = 1.0 - (rouge_recall_sums["rougeL"] / count)
    avg_redundancy_proxy = repetition_sum / count

    return {
        **avg_rouge_f1,
        "coverage_proxy_rouge1_recall": avg_coverage_proxy,
        "redundancy_proxy_repeated_unigram_ratio": avg_redundancy_proxy,
        "missing_info_proxy_one_minus_rougeL_recall": avg_missing_info_proxy,
    }


def _delta_status(delta: float) -> str:
    if delta > SIMILARITY_DELTA_THRESHOLD:
        return "improves"
    if delta < -SIMILARITY_DELTA_THRESHOLD:
        return "weakens"
    return "stays_similar"


def _write_metrics_csv(path: Path, metrics: dict[str, dict[str, float]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "system",
                "rouge1_f1",
                "rouge2_f1",
                "rougeL_f1",
                "coverage_proxy_rouge1_recall",
                "redundancy_proxy_repeated_unigram_ratio",
                "missing_info_proxy_one_minus_rougeL_recall",
            ]
        )
        for system_name in SYSTEM_FILES:
            row = metrics[system_name]
            writer.writerow(
                [
                    system_name,
                    f"{row['rouge1']:.6f}",
                    f"{row['rouge2']:.6f}",
                    f"{row['rougeL']:.6f}",
                    f"{row['coverage_proxy_rouge1_recall']:.6f}",
                    f"{row['redundancy_proxy_repeated_unigram_ratio']:.6f}",
                    f"{row['missing_info_proxy_one_minus_rougeL_recall']:.6f}",
                ]
            )


def _write_comparison_csv(path: Path, comparison: dict[str, dict[str, float | str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["metric", "stronger_value", "ai_modified_value", "delta_ai_minus_stronger", "status"])
        ordered_metrics = [
            "rouge1",
            "rouge2",
            "rougeL",
            "coverage_proxy_rouge1_recall",
            "redundancy_proxy_repeated_unigram_ratio",
            "missing_info_proxy_one_minus_rougeL_recall",
        ]
        for metric in ordered_metrics:
            row = comparison[metric]
            writer.writerow(
                [
                    metric,
                    f"{float(row['stronger']):.6f}",
                    f"{float(row['ai_modified']):.6f}",
                    f"{float(row['delta_ai_minus_stronger']):.6f}",
                    str(row["status"]),
                ]
            )


def main() -> None:
    metrics_by_system: dict[str, dict[str, float]] = {}
    row_counts: dict[str, int] = {}

    for system_name, path in SYSTEM_FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")
        rows = _load_jsonl(path)
        row_counts[system_name] = len(rows)
        metrics_by_system[system_name] = _score_system(rows)

    stronger = metrics_by_system["stronger_mmr_lambda_0_70"]
    ai_mod = metrics_by_system["ai_modified_mmr_lambda_0_80"]
    metric_directions = {
        "rouge1": "higher_is_better",
        "rouge2": "higher_is_better",
        "rougeL": "higher_is_better",
        "coverage_proxy_rouge1_recall": "higher_is_better",
        "redundancy_proxy_repeated_unigram_ratio": "lower_is_better",
        "missing_info_proxy_one_minus_rougeL_recall": "lower_is_better",
    }

    comparison_vs_stronger: dict[str, dict[str, float | str]] = {}
    for metric_name, direction in metric_directions.items():
        stronger_value = float(stronger[metric_name])
        ai_value = float(ai_mod[metric_name])
        delta = ai_value - stronger_value

        if direction == "lower_is_better":
            status = _delta_status(-delta)
        else:
            status = _delta_status(delta)

        comparison_vs_stronger[metric_name] = {
            "stronger": stronger_value,
            "ai_modified": ai_value,
            "delta_ai_minus_stronger": delta,
            "direction": direction,
            "status": status,
        }

    decision = "keep"
    if any(comparison_vs_stronger[metric]["status"] == "weakens" for metric in ROUGE_KEYS):
        decision = "modify_or_reject"

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "split": "dev",
        "similarity_delta_threshold": SIMILARITY_DELTA_THRESHOLD,
        "system_files": {key: str(value) for key, value in SYSTEM_FILES.items()},
        "row_counts": row_counts,
        "metrics_by_system": metrics_by_system,
        "qualitative_proxies_note": (
            "Coverage/redundancy/missing-info values are lightweight proxies for quick diagnostics, "
            "not a replacement for manual failure analysis."
        ),
        "comparison_ai_vs_stronger": comparison_vs_stronger,
        "step18_decision": decision,
    }

    with OUTPUT_JSON.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    _write_metrics_csv(OUTPUT_METRICS_CSV, metrics_by_system)
    _write_comparison_csv(OUTPUT_COMPARISON_CSV, comparison_vs_stronger)

    print("Step 18 dev comparison complete.")
    for system_name in SYSTEM_FILES:
        row = metrics_by_system[system_name]
        print(
            f"{system_name}: "
            f"R1={row['rouge1']:.4f}, R2={row['rouge2']:.4f}, RL={row['rougeL']:.4f}, "
            f"CoverageProxy={row['coverage_proxy_rouge1_recall']:.4f}, "
            f"RedundancyProxy={row['redundancy_proxy_repeated_unigram_ratio']:.4f}, "
            f"MissingInfoProxy={row['missing_info_proxy_one_minus_rougeL_recall']:.4f}"
        )
    print(f"Step 18 decision: {decision}")
    print(f"JSON: {OUTPUT_JSON}")
    print(f"Metrics CSV: {OUTPUT_METRICS_CSV}")
    print(f"Comparison CSV: {OUTPUT_COMPARISON_CSV}")


if __name__ == "__main__":
    main()
