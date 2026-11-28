"""Perform Step 22 independent verification for the selected MMR claim."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

STEP21_INPUT_PATH = RESULTS_DIR / "step21_verification_claim.json"
OUTPUT_JSON_PATH = RESULTS_DIR / "step22_manual_verification.json"
OUTPUT_CSV_PATH = RESULTS_DIR / "step22_manual_verification_table.csv"

EPSILON = 1e-12


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def _manual_mmr(relevance: float, redundancy: float, lambda_relevance: float) -> float:
    return (lambda_relevance * relevance) - ((1.0 - lambda_relevance) * redundancy)


def main() -> None:
    step21_payload = _load_json(STEP21_INPUT_PATH)
    inputs = step21_payload.get("inputs_for_step22")
    context = step21_payload.get("example_context")

    if not isinstance(inputs, dict):
        raise ValueError("step21_verification_claim.json is missing inputs_for_step22")
    if not isinstance(context, dict):
        raise ValueError("step21_verification_claim.json is missing example_context")

    lambda_relevance = float(inputs.get("lambda_relevance"))
    candidates = inputs.get("step_candidates")
    selected_by_code = int(inputs.get("step_selected_sentence_index"))
    target_step = int(context.get("selected_step_for_manual_check"))

    if not isinstance(candidates, list) or not candidates:
        raise ValueError("Step 22 requires non-empty step_candidates list.")

    verification_rows: list[dict[str, Any]] = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValueError("Each candidate must be a JSON object.")

        sentence_index = int(candidate["sentence_index"])
        relevance = float(candidate["relevance"])
        redundancy = float(candidate["redundancy"])
        mmr_code = float(candidate["mmr_score"])

        relevance_component = lambda_relevance * relevance
        redundancy_component = (1.0 - lambda_relevance) * redundancy
        mmr_manual = _manual_mmr(relevance, redundancy, lambda_relevance)
        abs_diff = abs(mmr_manual - mmr_code)
        match = abs_diff <= EPSILON

        verification_rows.append(
            {
                "sentence_index": sentence_index,
                "relevance": relevance,
                "redundancy": redundancy,
                "lambda_times_relevance": relevance_component,
                "one_minus_lambda_times_redundancy": redundancy_component,
                "manual_mmr_score": mmr_manual,
                "code_mmr_score": mmr_code,
                "absolute_difference": abs_diff,
                "matches_within_epsilon": match,
            }
        )

    ranking = sorted(
        verification_rows,
        key=lambda row: (
            float(row["manual_mmr_score"]),
            float(row["relevance"]),
            -int(row["sentence_index"]),
        ),
        reverse=True,
    )
    selected_manual = int(ranking[0]["sentence_index"])
    all_scores_match = all(bool(row["matches_within_epsilon"]) for row in verification_rows)
    selected_index_match = selected_manual == selected_by_code

    result = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "task": "step_22_independent_verification",
        "claim_reference": step21_payload.get("selected_claim", {}),
        "inputs": {
            "source_artifact": str(STEP21_INPUT_PATH),
            "example_id": context.get("id"),
            "split": context.get("split"),
            "target_step": target_step,
            "lambda_relevance": lambda_relevance,
            "mmr_formula_used_for_manual_verification": (
                "mmr = lambda * relevance - (1 - lambda) * redundancy"
            ),
            "expected_selected_sentence_index_from_code": selected_by_code,
        },
        "manual_verification_rows": verification_rows,
        "manual_ranking_by_mmr": [
            {
                "rank": index + 1,
                "sentence_index": row["sentence_index"],
                "manual_mmr_score": row["manual_mmr_score"],
            }
            for index, row in enumerate(ranking)
        ],
        "comparison_with_code": {
            "all_candidate_scores_match_within_epsilon": all_scores_match,
            "manual_selected_sentence_index": selected_manual,
            "code_selected_sentence_index": selected_by_code,
            "selected_index_matches": selected_index_match,
            "epsilon": EPSILON,
        },
        "verification_conclusion": (
            "match"
            if all_scores_match and selected_index_match
            else "mismatch"
        ),
    }

    with OUTPUT_JSON_PATH.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)

    with OUTPUT_CSV_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "sentence_index",
                "relevance",
                "redundancy",
                "lambda_times_relevance",
                "one_minus_lambda_times_redundancy",
                "manual_mmr_score",
                "code_mmr_score",
                "absolute_difference",
                "matches_within_epsilon",
            ],
        )
        writer.writeheader()
        for row in verification_rows:
            writer.writerow(row)

    print(f"Step 22 verification written to: {OUTPUT_JSON_PATH}")
    print(f"Step 22 verification table written to: {OUTPUT_CSV_PATH}")
    print(f"All candidate scores match code: {all_scores_match}")
    print(f"Selected index manual={selected_manual}, code={selected_by_code}")


if __name__ == "__main__":
    main()
