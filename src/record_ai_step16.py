"""Create Step 16 AI-copilot decision record for the summarization project."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

BASELINE_PATH = RESULTS_DIR / "baseline_rouge_scores.json"
MMR_PATH = RESULTS_DIR / "mmr_rouge_scores.json"
MMR_VS_BASELINE_PATH = RESULTS_DIR / "mmr_vs_baseline_comparison.json"

OUTPUT_PATH = RESULTS_DIR / "ai_step16_decision_record.json"


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def main() -> None:
    baseline_report = _load_json(BASELINE_PATH)
    mmr_report = _load_json(MMR_PATH)
    comparison_report = _load_json(MMR_VS_BASELINE_PATH)

    baseline_metrics = baseline_report.get("metrics_by_split")
    mmr_metrics = mmr_report.get("metrics_by_split")
    mmr_vs_baseline = comparison_report.get("comparison_by_split")
    if not isinstance(baseline_metrics, dict) or not isinstance(mmr_metrics, dict):
        raise ValueError("ROUGE reports are missing metrics_by_split.")
    if not isinstance(mmr_vs_baseline, dict):
        raise ValueError("Comparison report is missing comparison_by_split.")

    record = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "task": "step_16_ai_copilot_design_or_debugging",
        "context_snapshot": {
            "current_system": "MMR with TF-IDF sentence vectors",
            "constraint": "Use development split for selecting AI-informed modifications",
            "baseline_metrics_by_split": baseline_metrics,
            "stronger_metrics_by_split": mmr_metrics,
            "mmr_vs_baseline_summary": mmr_vs_baseline,
            "observed_pattern": (
                "MMR improves ROUGE-1 on dev/test while ROUGE-2 and ROUGE-L stay similar, "
                "suggesting room to tune relevance-redundancy balance."
            ),
        },
        "ai_roles_used": [
            {
                "role": "design_critic",
                "prompt_context": (
                    "Review current baseline/MMR comparison and propose one interpretable "
                    "experimental change that preserves reproducibility."
                ),
                "ai_suggestion": (
                    "Run a small dev-only hyperparameter sweep for MMR lambda to optimize the "
                    "relevance/redundancy trade-off."
                ),
            },
            {
                "role": "debugging_improvement_copilot",
                "prompt_context": (
                    "Given extractive failure modes (redundancy and missed key entities), "
                    "suggest a low-risk pipeline upgrade."
                ),
                "ai_suggestion": (
                    "Add a lightweight keyword/entity coverage boost in sentence scoring, "
                    "while keeping MMR selection unchanged."
                ),
            },
        ],
        "candidate_modifications": [
            {
                "candidate_id": "lambda_dev_tuning",
                "proposal": "Tune MMR lambda on development split only (e.g., 0.50 to 0.90 grid).",
                "source_role": "design_critic",
                "expected_effect": "Improve coverage/redundancy balance with minimal architecture change.",
                "implementation_cost": "low",
                "risk": "low",
                "decision": "selected_for_step_17",
                "decision_rationale": (
                    "Most direct, controlled experiment that isolates one factor and matches "
                    "project requirement for interpretable AI-informed modification."
                ),
            },
            {
                "candidate_id": "keyword_entity_boost",
                "proposal": (
                    "Add named-entity/keyword overlap boost to sentence relevance before MMR ranking."
                ),
                "source_role": "debugging_improvement_copilot",
                "expected_effect": "Potentially better factual coverage on entity-heavy articles.",
                "implementation_cost": "medium",
                "risk": "medium",
                "decision": "deferred",
                "decision_rationale": (
                    "Promising but adds extra heuristics/feature design; deferred until after "
                    "single-factor lambda test."
                ),
            },
        ],
        "selected_modification_for_next_step": {
            "candidate_id": "lambda_dev_tuning",
            "step_17_plan": (
                "Implement dev-only lambda sweep with fixed preprocessing, summary length, "
                "and evaluation metrics; choose best dev setting and freeze before test."
            ),
        },
        "implementation_note": "All changes to be implemented manually in project code; AI used only as copilot.",
    }

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(record, file, indent=2)

    print(f"Step 16 decision record written to: {OUTPUT_PATH}")
    print("Selected candidate for Step 17: lambda_dev_tuning")


if __name__ == "__main__":
    main()
