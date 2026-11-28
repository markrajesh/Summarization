"""Build Step 26 detailed case analyses for representative failure examples."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

STEP24_PATH = RESULTS_DIR / "step24_representative_test_examples.json"
STEP25_PATH = RESULTS_DIR / "step25_failure_categories.json"
MMR_TEST_DIAGNOSTICS_PATH = RESULTS_DIR / "mmr_test_diagnostics.jsonl"

OUTPUT_JSON_PATH = RESULTS_DIR / "step26_detailed_case_analysis.json"
OUTPUT_CSV_PATH = RESULTS_DIR / "step26_detailed_case_analysis_table.csv"

MIN_CASES_REQUIRED = 3


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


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
                raise ValueError(f"Expected JSON object rows in {path}")
            rows.append(payload)
    return rows


def _sentence_map(diagnostic_row: dict[str, Any]) -> dict[int, str]:
    diagnostics = diagnostic_row.get("sentence_level_diagnostics", [])
    if not isinstance(diagnostics, list):
        raise ValueError("sentence_level_diagnostics must be a list.")
    result: dict[int, str] = {}
    for item in diagnostics:
        if not isinstance(item, dict):
            continue
        if "sentence_index" not in item or "sentence_text" not in item:
            continue
        result[int(item["sentence_index"])] = str(item["sentence_text"]).strip()
    return result


def _selection_step_summary(diagnostic_row: dict[str, Any]) -> list[dict[str, Any]]:
    steps = diagnostic_row.get("selection_steps", [])
    if not isinstance(steps, list):
        raise ValueError("selection_steps must be a list.")

    summaries: list[dict[str, Any]] = []
    for step in steps:
        if not isinstance(step, dict):
            continue
        candidates = step.get("candidates", [])
        if not isinstance(candidates, list) or not candidates:
            continue
        ranked = sorted(
            candidates,
            key=lambda item: (
                float(item["mmr_score"]),
                float(item["relevance"]),
                -int(item["sentence_index"]),
            ),
            reverse=True,
        )
        selected_index = int(step["selected_sentence_index"])
        selected_payload = next(
            (
                item
                for item in ranked
                if int(item["sentence_index"]) == selected_index
            ),
            ranked[0],
        )
        summaries.append(
            {
                "step": int(step["step"]),
                "selected_sentence_index": selected_index,
                "selected_mmr_score": float(selected_payload["mmr_score"]),
                "selected_relevance_score": float(selected_payload["relevance"]),
                "selected_redundancy_score": float(selected_payload["redundancy"]),
                "best_alternative_sentence_index": int(ranked[1]["sentence_index"])
                if len(ranked) > 1
                else None,
                "best_alternative_mmr_score": float(ranked[1]["mmr_score"])
                if len(ranked) > 1
                else None,
                "selected_minus_best_alternative_mmr_gap": (
                    float(selected_payload["mmr_score"]) - float(ranked[1]["mmr_score"])
                    if len(ranked) > 1
                    else None
                ),
            }
        )
    return summaries


def _expected_behavior_text(num_article_sentences: int) -> str:
    if num_article_sentences >= 35:
        return (
            "Produce a short headline-style summary that prioritizes the central news claim "
            "over local details from long-form source text."
        )
    return (
        "Produce a concise summary that captures the primary event and key actors without "
        "including secondary details."
    )


def _likely_cause_from_categories(categories: list[str]) -> str:
    parts: list[str] = []
    if "compression_mismatch" in categories:
        parts.append(
            "fixed 3-sentence extractive output over-generates length relative to single-sentence reference"
        )
    if "focus_mismatch_low_overlap" in categories:
        parts.append("sentence scoring favored lexical salience not aligned to reference headline focus")
    if "long_document_salience_drift" in categories:
        parts.append(
            "for long documents, selected sentences span distant regions and capture local details"
        )
    if not parts:
        parts.append("error pattern not covered by current rule set")
    return "; ".join(parts) + "."


def _improvements_from_categories(categories: list[str]) -> list[str]:
    suggestions: list[str] = []
    if "compression_mismatch" in categories:
        suggestions.append(
            "Add dynamic summary-length control (1 sentence for short headline-like references, else 2-3)."
        )
    if "focus_mismatch_low_overlap" in categories:
        suggestions.append(
            "Add title/query-style focus term boosting so sentence relevance tracks global article thesis."
        )
    if "long_document_salience_drift" in categories:
        suggestions.append(
            "Introduce section-aware or positional regularization to reduce drift toward scattered local details."
        )
    if not suggestions:
        suggestions.append("Inspect this case manually and define a new failure subtype rule.")
    return suggestions


def _write_csv(path: Path, cases: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "case_rank",
                "id",
                "num_article_sentences",
                "categories",
                "composite_f1_mean",
                "rouge1_f1",
                "rouge2_f1",
                "rougeL_f1",
                "selected_sentence_indices",
                "likely_cause",
                "suggested_improvements",
            ]
        )
        for rank, case in enumerate(cases, start=1):
            writer.writerow(
                [
                    rank,
                    case["id"],
                    case["num_article_sentences"],
                    "|".join(case["failure_categories"]),
                    f"{float(case['rouge']['composite_f1_mean']):.6f}",
                    f"{float(case['rouge']['rouge1_f1']):.6f}",
                    f"{float(case['rouge']['rouge2_f1']):.6f}",
                    f"{float(case['rouge']['rougeL_f1']):.6f}",
                    json.dumps(case["selected_sentence_indices"]),
                    case["likely_cause"],
                    " | ".join(case["suggested_improvements"]),
                ]
            )


def main() -> None:
    step24 = _load_json(STEP24_PATH)
    step25 = _load_json(STEP25_PATH)
    diagnostics_rows = _load_jsonl(MMR_TEST_DIAGNOSTICS_PATH)

    selected_examples = step24.get("selected_examples", [])
    if not isinstance(selected_examples, list):
        raise ValueError("Step 24 selected_examples must be a list.")
    failures_from_step24 = {
        str(row.get("id", "")).strip(): row
        for row in selected_examples
        if isinstance(row, dict) and bool(row.get("is_failure")) is True
    }

    failures_from_step25 = step25.get("failures", [])
    if not isinstance(failures_from_step25, list):
        raise ValueError("Step 25 failures must be a list.")

    diagnostics_by_id = {
        str(row.get("id", "")).strip(): row for row in diagnostics_rows
    }

    detailed_cases: list[dict[str, Any]] = []
    for failure in failures_from_step25:
        if not isinstance(failure, dict):
            continue

        case_id = str(failure.get("id", "")).strip()
        if not case_id:
            continue
        if case_id not in failures_from_step24:
            raise ValueError(f"Step 25 failure id not present in Step 24 representative set: {case_id}")
        if case_id not in diagnostics_by_id:
            raise ValueError(f"Step 25 failure id not present in diagnostics: {case_id}")

        step24_case = failures_from_step24[case_id]
        diagnostic_row = diagnostics_by_id[case_id]
        sentence_text_by_index = _sentence_map(diagnostic_row)
        selected_indices = [int(idx) for idx in failure.get("selected_sentence_indices", [])]
        selected_sentences = [
            sentence_text_by_index[idx]
            for idx in selected_indices
            if idx in sentence_text_by_index
        ]

        categories = failure.get("assigned_categories", [])
        if not isinstance(categories, list):
            raise ValueError(f"Step 25 failure {case_id} has invalid assigned_categories.")
        categories = [str(category) for category in categories]

        detailed_cases.append(
            {
                "id": case_id,
                "input_article": str(step24_case.get("article", "")),
                "expected_summary_behavior": _expected_behavior_text(int(failure["num_article_sentences"])),
                "system_output_summary": str(failure["prediction_summary"]),
                "reference_summary": str(failure["reference_summary"]),
                "num_article_sentences": int(failure["num_article_sentences"]),
                "selected_sentence_indices": selected_indices,
                "selected_sentences": selected_sentences,
                "failure_categories": categories,
                "rouge": failure["rouge"],
                "diagnostic_evidence": {
                    "derived_failure_metrics": failure["derived_metrics"],
                    "selection_step_summary": _selection_step_summary(diagnostic_row),
                    "selected_sentence_text_by_index": {
                        idx: sentence_text_by_index[idx]
                        for idx in selected_indices
                        if idx in sentence_text_by_index
                    },
                },
                "likely_cause": _likely_cause_from_categories(categories),
                "suggested_improvements": _improvements_from_categories(categories),
            }
        )

    if len(detailed_cases) < MIN_CASES_REQUIRED:
        raise ValueError(
            f"Step 26 requires at least {MIN_CASES_REQUIRED} detailed cases; got {len(detailed_cases)}."
        )

    detailed_cases = sorted(
        detailed_cases,
        key=lambda row: (
            float(row["rouge"]["composite_f1_mean"]),
            str(row["id"]),
        ),
    )

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "task": "step_26_detailed_failure_case_analysis",
        "input_files": {
            "step24_representative_set": str(STEP24_PATH),
            "step25_failure_categories": str(STEP25_PATH),
            "mmr_test_diagnostics": str(MMR_TEST_DIAGNOSTICS_PATH),
        },
        "case_count": len(detailed_cases),
        "cases": detailed_cases,
    }

    with OUTPUT_JSON_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
    _write_csv(OUTPUT_CSV_PATH, detailed_cases)

    print("Step 26 detailed case analysis complete.")
    print(f"Cases analyzed: {len(detailed_cases)}")
    print(f"JSON: {OUTPUT_JSON_PATH}")
    print(f"CSV: {OUTPUT_CSV_PATH}")


if __name__ == "__main__":
    main()
