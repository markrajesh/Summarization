"""Run Step 33 consistency checks across notebook, report, and result artifacts."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

NOTEBOOK_PATH = PROJECT_ROOT / "summarization_colab_pipeline.ipynb"
REPORT_PATH = PROJECT_ROOT / "technical_report.md"
APPENDIX_PATH = PROJECT_ROOT / "ai_copilot_decision_record_appendix.md"
STEP29_SUMMARY_PATH = RESULTS_DIR / "step29_comparison_summary.json"
BASELINE_ROUGE_PATH = RESULTS_DIR / "baseline_rouge_scores.json"
MMR_ROUGE_PATH = RESULTS_DIR / "mmr_rouge_scores.json"
AI_MOD_TEST_EVAL_PATH = RESULTS_DIR / "ai_mod_test_evaluation.json"

OUTPUT_JSON_PATH = RESULTS_DIR / "step33_final_check.json"
OUTPUT_CSV_PATH = RESULTS_DIR / "step33_final_check_table.csv"


@dataclass
class CheckResult:
    check_id: str
    status: str
    detail: str


def _read_text(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    return path.read_text(encoding="utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def _check(condition: bool, check_id: str, success: str, failure: str) -> CheckResult:
    return CheckResult(check_id=check_id, status="pass" if condition else "fail", detail=success if condition else failure)


def _collect_notebook_sources(notebook: dict[str, Any]) -> str:
    cells = notebook.get("cells", [])
    if not isinstance(cells, list):
        raise ValueError("Notebook cells must be a list.")
    chunks: list[str] = []
    for cell in cells:
        if not isinstance(cell, dict):
            continue
        source = cell.get("source", [])
        if isinstance(source, list):
            chunks.append("".join(str(line) for line in source))
        elif isinstance(source, str):
            chunks.append(source)
    return "\n".join(chunks)


def _write_csv(path: Path, rows: list[CheckResult]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["check_id", "status", "detail"])
        for row in rows:
            writer.writerow([row.check_id, row.status, row.detail])


def main() -> None:
    report_text = _read_text(REPORT_PATH)
    _ = _read_text(APPENDIX_PATH)
    with NOTEBOOK_PATH.open("r", encoding="utf-8") as file:
        notebook_payload = json.load(file)
    notebook_source = _collect_notebook_sources(notebook_payload)

    step29_summary = _read_json(STEP29_SUMMARY_PATH)
    baseline_rouge = _read_json(BASELINE_ROUGE_PATH)
    mmr_rouge = _read_json(MMR_ROUGE_PATH)
    ai_mod_test = _read_json(AI_MOD_TEST_EVAL_PATH)

    checks: list[CheckResult] = []

    required_sections = [
        "## Problem and System Overview",
        "## Methodology",
        "## Experimental Setup",
        "## Results and Comparison",
        "## AI-Copilot Audit and Technical Verification",
        "## Error / Failure Analysis",
        "## Depth Experiment, Conclusion, and Contribution",
    ]
    for section in required_sections:
        checks.append(
            _check(
                section in report_text,
                f"report_section_{section.replace('## ', '').replace(' ', '_').replace('/', '_').lower()}",
                f"Found required section: {section}",
                f"Missing required section: {section}",
            )
        )

    checks.append(
        _check(
            "ROUGE-1" in report_text and "ROUGE-2" in report_text and "ROUGE-L" in report_text,
            "report_mentions_required_metrics",
            "Report includes ROUGE-1/2/L metrics.",
            "Report is missing one or more required ROUGE metrics.",
        )
    )

    checks.append(
        _check(
            "test split" in report_text.lower() and str(step29_summary.get("split", "")).lower() == "test",
            "consistent_final_split_test",
            "Report and Step 29 summary both use test split for final comparison.",
            "Mismatch in final comparison split usage between report and Step 29 summary.",
        )
    )

    required_notebook_commands = [
        "src/prepare_dataset.py",
        "src/create_data_split.py",
        "src/preprocess_data.py",
        "src/tfidf_baseline.py",
        "src/evaluate_baseline.py",
        "src/run_mmr_system.py",
        "src/generate_mmr_diagnostics.py",
        "src/evaluate_mmr.py",
        "src/record_ai_step16.py",
        "src/evaluate_ai_modification_dev.py",
        "src/finalize_ai_modification.py",
        "src/evaluate_ai_modification_test.py",
        "src/select_step21_verification_claim.py",
        "src/verify_step22_mmr_claim.py",
        "src/build_step23_ai_decision_record.py",
        "src/select_step24_representative_examples.py",
        "src/group_step25_failure_categories.py",
        "src/analyze_step26_failure_cases.py",
        "src/compare_step27_ai_vs_human_diagnosis.py",
        "src/run_step28_depth_experiment.py",
        "src/prepare_step29_comparison_table.py",
    ]
    for command in required_notebook_commands:
        checks.append(
            _check(
                command in notebook_source,
                f"notebook_contains_{command.replace('/', '_').replace('.', '_')}",
                f"Notebook includes command: {command}",
                f"Notebook is missing command: {command}",
            )
        )

    baseline_test_count = (
        baseline_rouge.get("example_counts", {}).get("test") if isinstance(baseline_rouge.get("example_counts"), dict) else None
    )
    mmr_test_count = mmr_rouge.get("example_counts", {}).get("test") if isinstance(mmr_rouge.get("example_counts"), dict) else None
    ai_row_counts = ai_mod_test.get("row_counts", {}) if isinstance(ai_mod_test.get("row_counts"), dict) else {}
    ai_test_counts = [
        ai_row_counts.get("baseline_tfidf"),
        ai_row_counts.get("stronger_mmr_lambda_0_70"),
        ai_row_counts.get("ai_modified_final_lambda_0_70"),
    ]

    checks.append(
        _check(
            baseline_test_count == 300 and mmr_test_count == 300 and all(count == 300 for count in ai_test_counts),
            "consistent_test_row_counts",
            "All test evaluation row counts are consistent at 300 examples.",
            (
                "Test row-count mismatch detected. "
                f"baseline={baseline_test_count}, mmr={mmr_test_count}, ai_counts={ai_test_counts}"
            ),
        )
    )

    metric_rows = step29_summary.get("comparison_rows", [])
    metric_names = {
        str(row.get("metric", "")) for row in metric_rows if isinstance(row, dict)
    }
    checks.append(
        _check(
            metric_names == {"rouge1", "rouge2", "rougeL"},
            "step29_has_expected_metrics",
            "Step 29 summary contains rouge1/rouge2/rougeL rows.",
            f"Step 29 metrics mismatch: {sorted(metric_names)}",
        )
    )

    required_artifacts = [
        RESULTS_DIR / "step22_manual_verification.json",
        RESULTS_DIR / "ai_copilot_decision_record_step23.json",
        RESULTS_DIR / "step24_representative_test_examples.json",
        RESULTS_DIR / "step25_failure_categories.json",
        RESULTS_DIR / "step26_detailed_case_analysis.json",
        RESULTS_DIR / "step27_ai_vs_human_diagnosis.json",
        RESULTS_DIR / "step28_depth_experiment.json",
        RESULTS_DIR / "step29_comparison_table.csv",
    ]
    missing_artifacts = [str(path) for path in required_artifacts if not path.exists()]
    checks.append(
        _check(
            not missing_artifacts,
            "required_artifacts_present",
            "All required Step 22-29 artifacts are present.",
            f"Missing required artifacts: {missing_artifacts}",
        )
    )

    failed = [check for check in checks if check.status == "fail"]
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "task": "step_33_run_final_check",
        "overall_status": "pass" if not failed else "fail",
        "total_checks": len(checks),
        "passed_checks": len(checks) - len(failed),
        "failed_checks": len(failed),
        "checks": [
            {"check_id": check.check_id, "status": check.status, "detail": check.detail}
            for check in checks
        ],
    }

    with OUTPUT_JSON_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    _write_csv(OUTPUT_CSV_PATH, checks)

    print("Step 33 final check complete.")
    print(f"Overall status: {report['overall_status']}")
    print(f"Passed: {report['passed_checks']} / {report['total_checks']}")
    print(f"JSON: {OUTPUT_JSON_PATH}")
    print(f"CSV: {OUTPUT_CSV_PATH}")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
