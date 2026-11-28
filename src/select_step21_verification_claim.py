"""Select and save the Step 21 technical claim for manual verification."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

MMR_DEV_DIAGNOSTICS_PATH = RESULTS_DIR / "mmr_dev_diagnostics.jsonl"
REPRESENTATIVE_EXAMPLES_PATH = RESULTS_DIR / "mmr_representative_examples.json"
OUTPUT_PATH = RESULTS_DIR / "step21_verification_claim.json"

TARGET_EXAMPLE_ID = "35984255"
TARGET_STEP = 2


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
                raise ValueError(f"Expected JSON object in {path}")
            rows.append(payload)
    return rows


def _load_json(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, list):
        raise ValueError(f"Expected JSON array in {path}")
    return payload


def _find_row_by_id(rows: list[dict[str, Any]], row_id: str) -> dict[str, Any]:
    for row in rows:
        if str(row.get("id", "")).strip() == row_id:
            return row
    raise ValueError(f"Could not find row id={row_id} in diagnostics.")


def main() -> None:
    diagnostics_rows = _load_jsonl(MMR_DEV_DIAGNOSTICS_PATH)
    representative_rows = _load_json(REPRESENTATIVE_EXAMPLES_PATH)

    target_row = _find_row_by_id(diagnostics_rows, TARGET_EXAMPLE_ID)

    selection_steps = target_row.get("selection_steps", [])
    if not isinstance(selection_steps, list):
        raise ValueError("selection_steps must be a list.")
    if TARGET_STEP < 1 or TARGET_STEP > len(selection_steps):
        raise ValueError(
            f"TARGET_STEP must be in [1, {len(selection_steps)}], got {TARGET_STEP}."
        )

    selected_step = selection_steps[TARGET_STEP - 1]
    if not isinstance(selected_step, dict):
        raise ValueError("Step payload must be an object.")

    candidates = selected_step.get("candidates", [])
    if not isinstance(candidates, list):
        raise ValueError("Step candidates must be a list.")

    ranked_candidates = sorted(
        candidates,
        key=lambda item: (
            float(item["mmr_score"]),
            float(item["relevance"]),
            -int(item["sentence_index"]),
        ),
        reverse=True,
    )

    article_sentences = target_row.get("sentence_level_diagnostics", [])
    if not isinstance(article_sentences, list):
        raise ValueError("sentence_level_diagnostics must be a list.")

    representative_hit = next(
        (
            row
            for row in representative_rows
            if str(row.get("id", "")).strip() == TARGET_EXAMPLE_ID
        ),
        None,
    )
    if representative_hit is None:
        raise ValueError(
            f"Row id={TARGET_EXAMPLE_ID} not found in representative examples."
        )

    verification_claim = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "task": "step_21_choose_manual_verification_claim",
        "selected_claim": {
            "claim_id": "manual_mmr_selection_step",
            "why_this_claim": (
                "MMR selection is the core stronger-system decision rule and has a clear "
                "mathematical formula that can be checked independently."
            ),
            "claim_text": (
                "For dev example id=35984255 at MMR step 2 (lambda=0.70), sentence index 5 "
                "should be selected because it has the highest MMR score among remaining candidates."
            ),
            "verification_scope_for_step22": (
                "Manually compute MMR = lambda * relevance - (1-lambda) * redundancy for "
                "all step-2 candidates and compare with diagnostics/code output."
            ),
        },
        "example_context": {
            "split": "dev",
            "id": TARGET_EXAMPLE_ID,
            "num_article_sentences": target_row.get("num_article_sentences"),
            "selected_sentence_indices_final": target_row.get("selected_sentence_indices"),
            "selected_sentence_indices_by_mmr": [
                int(step["selected_sentence_index"]) for step in selection_steps
            ],
            "selected_step_for_manual_check": TARGET_STEP,
            "already_selected_before_target_step": [
                int(step["selected_sentence_index"])
                for step in selection_steps[: TARGET_STEP - 1]
            ],
            "representative_example_note": representative_hit.get("prediction_summary", ""),
        },
        "inputs_for_step22": {
            "lambda_relevance": target_row.get("config", {}).get("lambda_relevance"),
            "mmr_formula": "mmr = lambda * relevance - (1 - lambda) * redundancy",
            "step_candidates": ranked_candidates,
            "step_selected_sentence_index": int(selected_step["selected_sentence_index"]),
            "sentence_text_by_index": {
                int(item["sentence_index"]): item["sentence_text"]
                for item in article_sentences
                if isinstance(item, dict) and "sentence_index" in item and "sentence_text" in item
            },
        },
    }

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(verification_claim, file, indent=2, ensure_ascii=False)

    print(f"Step 21 verification claim written to: {OUTPUT_PATH}")
    print(
        "Selected claim: manual MMR step verification for example id=35984255 at step 2."
    )


if __name__ == "__main__":
    main()
