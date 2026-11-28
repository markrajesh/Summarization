"""Run a concise, presentation-ready MMR summary demonstration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rouge_score import rouge_scorer

try:
    from src.mmr_config import MMRConfig
    from src.mmr_selector import select_mmr_sentences
except ModuleNotFoundError:
    from mmr_config import MMRConfig
    from mmr_selector import select_mmr_sentences


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "xsum_test_preprocessed.jsonl"
BASELINE_PATH = PROJECT_ROOT / "results" / "baseline_tfidf_test_predictions.jsonl"
MMR_PATH = PROJECT_ROOT / "results" / "mmr_ai_final_lambda_0_70_test_predictions.jsonl"
FAILURE_ANALYSIS_PATH = PROJECT_ROOT / "results" / "step26_detailed_case_analysis.json"


def _load_jsonl(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                payload = json.loads(line)
                if isinstance(payload, dict):
                    rows.append(payload)
    return rows


def _find_by_id(rows: list[dict[str, object]], example_id: str) -> dict[str, object]:
    for row in rows:
        if str(row.get("id", "")).strip() == example_id:
            return row
    raise ValueError(f"Example id={example_id!r} was not found.")


def _rouge(reference: str, prediction: str) -> dict[str, float]:
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = scorer.score(reference, prediction)
    return {
        "rouge1": scores["rouge1"].fmeasure,
        "rouge2": scores["rouge2"].fmeasure,
        "rougeL": scores["rougeL"].fmeasure,
    }


def _truncate(text: str, limit: int = 220) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "..."


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the project demo on one test example.")
    parser.add_argument(
        "--id",
        default="38954676",
        help="Representative test example ID (default: 38954676, a documented failure).",
    )
    parser.add_argument("--lambda-relevance", type=float, default=0.70)
    parser.add_argument("--max-summary-sentences", type=int, default=3)
    args = parser.parse_args()

    test_rows = _load_jsonl(DATA_PATH)
    baseline_rows = _load_jsonl(BASELINE_PATH)
    mmr_rows = _load_jsonl(MMR_PATH)

    test_row = _find_by_id(test_rows, args.id)
    baseline_row = _find_by_id(baseline_rows, args.id)
    mmr_row = _find_by_id(mmr_rows, args.id)

    with FAILURE_ANALYSIS_PATH.open("r", encoding="utf-8") as file:
        failure_payload = json.load(file)
    failure_cases = failure_payload.get("cases", []) if isinstance(failure_payload, dict) else []
    failure_case = next(
        (case for case in failure_cases if str(case.get("id", "")).strip() == args.id),
        None,
    )

    sentences = test_row["article_sentences"]
    if not isinstance(sentences, list) or not all(isinstance(sentence, str) for sentence in sentences):
        raise ValueError("Test article_sentences must be a list of strings.")

    reference = str(test_row["reference_summary"])
    baseline_summary = str(baseline_row["prediction_summary"])
    mmr_summary = str(mmr_row["prediction_summary"])

    selection = select_mmr_sentences(
        sentences,
        config=MMRConfig(
            lambda_relevance=args.lambda_relevance,
            max_summary_sentences=args.max_summary_sentences,
        ),
    )

    sentence_indices = selection["selected_indices"]
    selection_steps = selection["selection_steps"]
    if not isinstance(sentence_indices, list) or not isinstance(selection_steps, list):
        raise ValueError("Unexpected MMR selection diagnostics.")

    mmr_scores = _rouge(reference, mmr_summary)
    baseline_scores = _rouge(reference, baseline_summary)

    print("=" * 72)
    print("SUMMARIZATION DEMO — REPRESENTATIVE TEST INPUT")
    print("=" * 72)
    print(f"Example ID: {args.id}")
    print(f"Article: {len(sentences)} sentences")
    print(f"MMR settings: lambda={args.lambda_relevance:.2f}, max_sentences={args.max_summary_sentences}")

    print("\nHUMAN-REFERENCE SUMMARY:")
    print(reference)

    print("\nBASELINE (TF-IDF) SUMMARY:")
    print(baseline_summary)

    print("\nSTRONGER SYSTEM (MMR) SUMMARY:")
    print(mmr_summary)

    print("\nFIRST MMR DECISION:")
    if selection_steps:
        first_step = selection_steps[0]
        if not isinstance(first_step, dict):
            raise ValueError("Unexpected first MMR selection step.")
        chosen = int(first_step["selected_sentence_index"])
        candidates = first_step["candidates"]
        if not isinstance(candidates, list):
            raise ValueError("Unexpected MMR candidates.")

        ranked = sorted(
            candidates,
            key=lambda item: float(item["mmr_score"]),
            reverse=True,
        )[:3]
        print(f"Selected sentence {chosen}: {_truncate(sentences[chosen])}")
        print("Top three first-step candidates:")
        for rank, candidate in enumerate(ranked, start=1):
            print(
                f"  {rank}. sentence={candidate['sentence_index']} | "
                f"relevance={float(candidate['relevance']):.4f} | "
                f"redundancy={float(candidate['redundancy']):.4f} | "
                f"MMR={float(candidate['mmr_score']):.4f}"
            )

    print("\nROUGE FOR THIS EXAMPLE:")
    print(
        f"  ROUGE-1: baseline={baseline_scores['rouge1']:.4f} | "
        f"MMR={mmr_scores['rouge1']:.4f}"
    )
    print(
        f"  ROUGE-2: baseline={baseline_scores['rouge2']:.4f} | "
        f"MMR={mmr_scores['rouge2']:.4f}"
    )
    print(
        f"  ROUGE-L: baseline={baseline_scores['rougeL']:.4f} | "
        f"MMR={mmr_scores['rougeL']:.4f}"
    )

    print("\nDOCUMENTED LIMITATION:")
    failure_categories = []
    if isinstance(failure_case, dict):
        failure_categories = failure_case.get("failure_categories", [])
    if isinstance(failure_categories, list) and failure_categories:
        print("  Failure categories: " + ", ".join(str(value) for value in failure_categories))
    else:
        print("  This example can also be compared against the project's representative-failure analysis.")
    print(
        "  Why: the selected MMR summary is longer and more detailed than the compact human reference; "
        "the method follows article relevance rather than producing an abstractive headline."
    )

    print("\nSYSTEM-LEVEL TEST RESULT:")
    print("  Baseline vs MMR test ROUGE-1: 0.170928 vs 0.176844 (+0.005917)")
    print("  AI/frozen setting: lambda=0.70, maximum 3 sentences")
    print("  AI candidate lambda=0.80 was tested on dev and rejected; lambda=0.70 was retained.")
    print("=" * 72)


if __name__ == "__main__":
    main()
