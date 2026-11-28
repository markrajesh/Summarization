"""Build the Step 23 AI-Copilot Decision Record artifact."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

STEP16_PATH = RESULTS_DIR / "ai_step16_decision_record.json"
STEP18_PATH = RESULTS_DIR / "ai_mod_dev_comparison.json"
STEP19_PATH = RESULTS_DIR / "ai_mod_finalization.json"
OUTPUT_PATH = RESULTS_DIR / "ai_copilot_decision_record_step23.json"


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def main() -> None:
    step16 = _load_json(STEP16_PATH)
    step18 = _load_json(STEP18_PATH)
    step19 = _load_json(STEP19_PATH)

    ai_roles = step16.get("ai_roles_used", [])
    candidates = step16.get("candidate_modifications", [])
    if not isinstance(ai_roles, list) or not isinstance(candidates, list):
        raise ValueError("Step 16 artifact is missing expected role/candidate structures.")

    lambda_candidate = next(
        (item for item in candidates if isinstance(item, dict) and item.get("candidate_id") == "lambda_dev_tuning"),
        None,
    )
    entity_candidate = next(
        (item for item in candidates if isinstance(item, dict) and item.get("candidate_id") == "keyword_entity_boost"),
        None,
    )
    if lambda_candidate is None or entity_candidate is None:
        raise ValueError("Step 16 artifact is missing expected candidate entries.")

    ai_vs_stronger = step18.get("comparison_ai_vs_stronger", {})
    if not isinstance(ai_vs_stronger, dict):
        raise ValueError("Step 18 artifact is missing comparison_ai_vs_stronger.")

    rouge1_delta = ai_vs_stronger.get("rouge1", {}).get("delta_ai_minus_stronger")
    rouge1_status = ai_vs_stronger.get("rouge1", {}).get("status")
    decision_step18 = step18.get("step18_decision")

    final_outcome = step19.get("ai_informed_change_outcome")
    frozen_config = step19.get("frozen_config_for_step20_test", {})

    record = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "task": "step_23_document_ai_copilot_decision_record",
        "source_artifacts": {
            "step16": str(STEP16_PATH),
            "step18": str(STEP18_PATH),
            "step19": str(STEP19_PATH),
        },
        "decision_entries": [
            {
                "entry_id": "accepted_01",
                "status": "accepted",
                "ai_role": "design_critic",
                "ai_proposal": (
                    "Use dev-only hyperparameter selection for MMR and freeze configuration before test."
                ),
                "your_decision": "Accepted as an experimental-control policy.",
                "how_tested": (
                    "Implemented controlled CLI/config workflow and executed dev-only evaluation before "
                    "finalizing test configuration."
                ),
                "what_happened": (
                    "Policy was successfully enforced; final test evaluation used a frozen configuration "
                    "from dev evidence only."
                ),
                "evidence": {
                    "step16_selected_candidate": lambda_candidate.get("decision"),
                    "step19_tuning_policy": step19.get("tuning_policy"),
                },
            },
            {
                "entry_id": "modified_01",
                "status": "modified",
                "ai_role": "design_critic",
                "ai_proposal": "Run a broader MMR lambda sweep (e.g., 0.50 to 0.90 grid).",
                "your_decision": (
                    "Modified to a single, interpretable probe (`lambda=0.80`) against the stronger "
                    "reference (`lambda=0.70`) to keep the change one-factor and auditable."
                ),
                "how_tested": (
                    "Generated dev predictions for the single candidate and compared metrics/proxies "
                    "against baseline and stronger systems."
                ),
                "what_happened": (
                    "The modified plan produced a clean, controlled comparison and clear accept/reject signal."
                ),
                "evidence": {
                    "dev_candidate_file": step18.get("system_files", {}).get("ai_modified_mmr_lambda_0_80"),
                    "step18_decision": decision_step18,
                },
            },
            {
                "entry_id": "rejected_01",
                "status": "rejected_or_ineffective",
                "ai_role": "debugging_improvement_copilot",
                "ai_proposal": (
                    "Increase relevance pressure (`lambda=0.80`) to improve summary focus."
                ),
                "your_decision": "Rejected for final model after dev evaluation.",
                "how_tested": (
                    "Compared AI-modified `lambda=0.80` against stronger `lambda=0.70` on dev ROUGE "
                    "and lightweight coverage/redundancy proxies."
                ),
                "what_happened": (
                    "Variant weakened ROUGE-1 and quality proxies, so the final model reverted to "
                    "`lambda=0.70`."
                ),
                "evidence": {
                    "step18_rouge1_delta_ai_minus_stronger": rouge1_delta,
                    "step18_rouge1_status": rouge1_status,
                    "step19_final_outcome": final_outcome,
                    "step19_frozen_config": frozen_config,
                },
            },
        ],
        "coverage_check": {
            "contains_accepted": True,
            "contains_modified": True,
            "contains_rejected_or_ineffective": True,
            "entries_count": 3,
        },
    }

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(record, file, indent=2, ensure_ascii=False)

    print(f"Step 23 decision record written to: {OUTPUT_PATH}")
    print("Entries: accepted=1, modified=1, rejected_or_ineffective=1")


if __name__ == "__main__":
    main()
