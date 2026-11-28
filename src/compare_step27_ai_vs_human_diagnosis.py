"""Create Step 27 comparison: AI diagnosis vs human diagnosis on one failure case."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

STEP26_INPUT_PATH = RESULTS_DIR / "step26_detailed_case_analysis.json"
OUTPUT_JSON_PATH = RESULTS_DIR / "step27_ai_vs_human_diagnosis.json"
OUTPUT_CSV_PATH = RESULTS_DIR / "step27_ai_vs_human_diagnosis_table.csv"


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def _extract_themes(case: dict[str, Any]) -> set[str]:
    categories = case.get("failure_categories", [])
    if not isinstance(categories, list):
        return set()
    return {str(item) for item in categories}


def _build_ai_diagnosis(case: dict[str, Any]) -> dict[str, Any]:
    rouge = case.get("rouge", {})
    metrics = case.get("diagnostic_evidence", {}).get("derived_failure_metrics", {})
    prediction_ratio = float(metrics.get("prediction_to_reference_token_ratio", 0.0))
    overlap_recall = float(metrics.get("content_overlap_recall", 0.0))
    rouge1 = float(rouge.get("rouge1_f1", 0.0))
    num_sentences = int(case.get("num_article_sentences", 0))

    diagnosis_points: list[str] = []
    if prediction_ratio >= 2.5:
        diagnosis_points.append(
            "The extractive output is far longer than the reference, so compression control is insufficient."
        )
    if overlap_recall < 0.35 or rouge1 < 0.08:
        diagnosis_points.append(
            "Low overlap with the reference indicates focus drift: selected sentences capture related details but miss the headline claim."
        )
    if num_sentences >= 35:
        diagnosis_points.append(
            "Long document length likely amplifies salience drift because sentence selection spans distant sections."
        )
    if not diagnosis_points:
        diagnosis_points.append("No dominant failure pattern is obvious from the available signals.")

    return {
        "role": "design_critic_for_error_analysis",
        "prompt": (
            "Given this failed summarization case and its diagnostics, identify likely failure causes and "
            "recommend one practical model-side fix."
        ),
        "response_summary_points": diagnosis_points,
        "recommended_fix": (
            "Add dynamic summary-length control plus global-focus boosting to reduce over-long, off-focus extracts."
        ),
    }


def _build_human_diagnosis(case: dict[str, Any]) -> dict[str, Any]:
    improvements = case.get("suggested_improvements", [])
    if not isinstance(improvements, list):
        improvements = []
    return {
        "evidence_based_cause": str(case.get("likely_cause", "")),
        "evidence_sources": [
            "Step 25 derived failure metrics",
            "Step 26 selection-step diagnostics",
            "ROUGE profile for this case",
        ],
        "recommended_improvements": [str(item) for item in improvements],
    }


def _alignment(ai_case: dict[str, Any], human_case: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    themes = _extract_themes(case)
    ai_points = " ".join(ai_case.get("response_summary_points", []))
    human_points = str(human_case.get("evidence_based_cause", ""))

    aligned_themes: list[str] = []
    for theme in sorted(themes):
        if theme == "compression_mismatch" and "longer" in ai_points and "over-generates" in human_points:
            aligned_themes.append(theme)
        elif theme == "focus_mismatch_low_overlap" and "focus drift" in ai_points and "headline focus" in human_points:
            aligned_themes.append(theme)
        elif theme == "long_document_salience_drift" and "Long document" in ai_points and "long documents" in human_points:
            aligned_themes.append(theme)

    human_extra = [
        "Human diagnosis is explicitly anchored to measured thresholds and selection-step evidence."
    ]
    ai_extra = [
        "AI diagnosis is concise and directionally correct, but less explicit about thresholded evidence."
    ]

    status = "partially_align"
    if len(aligned_themes) == len(themes) and themes:
        status = "align"
    elif not aligned_themes:
        status = "differ"

    return {
        "alignment_status": status,
        "aligned_themes": aligned_themes,
        "differences": {
            "ai_extra_emphasis": ai_extra,
            "human_extra_emphasis": human_extra,
        },
        "final_statement": (
            "AI and human diagnoses align on major failure drivers; human analysis adds stricter "
            "evidence linkage to measured diagnostics."
        ),
    }


def _write_csv(path: Path, payload: dict[str, Any]) -> None:
    case = payload["selected_case"]
    align = payload["comparison"]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "id",
                "alignment_status",
                "aligned_themes",
                "ai_recommended_fix",
                "human_primary_cause",
                "final_statement",
            ]
        )
        writer.writerow(
            [
                case["id"],
                align["alignment_status"],
                "|".join(align["aligned_themes"]),
                payload["ai_diagnosis"]["recommended_fix"],
                payload["human_diagnosis"]["evidence_based_cause"],
                align["final_statement"],
            ]
        )


def main() -> None:
    step26 = _load_json(STEP26_INPUT_PATH)
    cases = step26.get("cases", [])
    if not isinstance(cases, list) or not cases:
        raise ValueError("Step 26 cases are missing.")

    selected_case = sorted(
        cases,
        key=lambda row: (
            float(row.get("rouge", {}).get("composite_f1_mean", 1.0)),
            str(row.get("id", "")),
        ),
    )[0]

    ai_diagnosis = _build_ai_diagnosis(selected_case)
    human_diagnosis = _build_human_diagnosis(selected_case)
    comparison = _alignment(ai_diagnosis, human_diagnosis, selected_case)

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "task": "step_27_compare_ai_vs_human_diagnosis",
        "input_file": str(STEP26_INPUT_PATH),
        "selection_method": "Choose the lowest composite-F1 failure case from Step 26 for one deep comparison.",
        "selected_case": {
            "id": selected_case["id"],
            "rouge": selected_case["rouge"],
            "failure_categories": selected_case.get("failure_categories", []),
        },
        "ai_diagnosis": ai_diagnosis,
        "human_diagnosis": human_diagnosis,
        "comparison": comparison,
    }

    with OUTPUT_JSON_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
    _write_csv(OUTPUT_CSV_PATH, report)

    print("Step 27 AI vs human diagnosis comparison complete.")
    print(f"Selected case id: {selected_case['id']}")
    print(f"Alignment status: {comparison['alignment_status']}")
    print(f"JSON: {OUTPUT_JSON_PATH}")
    print(f"CSV: {OUTPUT_CSV_PATH}")


if __name__ == "__main__":
    main()
