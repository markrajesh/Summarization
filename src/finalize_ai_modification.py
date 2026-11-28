"""Finalize Step 19 AI-modified system configuration using dev-only evidence."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

STEP16_RECORD_PATH = RESULTS_DIR / "ai_step16_decision_record.json"
STEP18_REPORT_PATH = RESULTS_DIR / "ai_mod_dev_comparison.json"
OUTPUT_PATH = RESULTS_DIR / "ai_mod_finalization.json"

FROZEN_CONFIG = {
    "method": "mmr_tfidf_sentence_selection",
    "lambda_relevance": 0.70,
    "max_summary_sentences": 3,
}


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def main() -> None:
    step16_record = _load_json(STEP16_RECORD_PATH)
    step18_report = _load_json(STEP18_REPORT_PATH)

    decision = str(step18_report.get("step18_decision", "")).strip()
    if decision != "modify_or_reject":
        raise ValueError(
            "Step 19 expected Step 18 decision to be modify_or_reject for the tested lambda=0.80 variant."
        )

    comparison = step18_report.get("comparison_ai_vs_stronger", {})
    if not isinstance(comparison, dict):
        raise ValueError("Step 18 report is missing comparison_ai_vs_stronger.")

    finalization = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "task": "step_19_finalize_ai_modified_system",
        "inputs": {
            "step16_decision_record": str(STEP16_RECORD_PATH),
            "step18_dev_report": str(STEP18_REPORT_PATH),
        },
        "ai_informed_change_outcome": "modified_then_rejected_for_final_model",
        "explanation": (
            "The AI-informed candidate lambda=0.80 weakened dev ROUGE-1 and diagnostic proxies "
            "relative to the stronger lambda=0.70 system. Final frozen config keeps lambda=0.70."
        ),
        "step16_selected_candidate": step16_record.get("selected_modification_for_next_step"),
        "step18_key_comparison": {
            "rouge1_status": comparison.get("rouge1", {}).get("status"),
            "rouge1_delta": comparison.get("rouge1", {}).get("delta_ai_minus_stronger"),
            "coverage_proxy_status": comparison.get("coverage_proxy_rouge1_recall", {}).get("status"),
            "redundancy_proxy_status": comparison.get(
                "redundancy_proxy_repeated_unigram_ratio", {}
            ).get("status"),
        },
        "frozen_config_for_step20_test": FROZEN_CONFIG,
        "frozen_output_tag_for_step20": "mmr_ai_final_lambda_0_70",
        "tuning_policy": "No further tuning on test split; final config fixed before test evaluation.",
    }

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(finalization, file, indent=2)

    print(f"Step 19 finalization written to: {OUTPUT_PATH}")
    print("Frozen config: lambda=0.70, max_summary_sentences=3")


if __name__ == "__main__":
    main()
