# Technical Report: Extractive Summarization System

## Problem and System Overview

### Task and motivation
This project builds an end-to-end extractive summarization pipeline for news articles: given an input article, produce a shorter summary that preserves the core information. The motivation is to compare a simple baseline against a stronger relevance+redundancy-aware method and then evaluate whether an AI-suggested modification helps.

### Dataset, inputs, and outputs
- Dataset: XSum subset from Hugging Face (`EdinburghNLP/xsum`)
- Dataset URL: <https://huggingface.co/datasets/EdinburghNLP/xsum>
- Input: article text segmented into sentences
- Output: extractive summary formed by selected article sentences

Dataset preparation metadata is recorded in:
- [xsum_subset_2000_metadata.json](./data/xsum_subset_2000_metadata.json)
- [xsum_split_metadata.json](./data/xsum_split_metadata.json)
- [xsum_preprocessing_metadata.json](./data/xsum_preprocessing_metadata.json)

### Driving question
Can an MMR-based extractive summarizer produce better ROUGE performance than a TF-IDF baseline on XSum, and does an AI-informed modification improve performance further without violating dev/test protocol?

### Architecture diagram
```mermaid
flowchart LR
    A[Raw XSum subset] --> B[Preprocessing<br/>normalize + sentence tokenize]
    B --> C1[Baseline<br/>TF-IDF sentence ranking]
    B --> C2[Stronger system<br/>MMR relevance-redundancy]
    C2 --> C3[AI-informed variant<br/>lambda change tested on dev]
    C1 --> D[Predictions]
    C2 --> D
    C3 --> D
    D --> E[Evaluation<br/>ROUGE-1/2/L + comparisons]
    C2 --> F[Diagnostics<br/>relevance, redundancy, MMR steps]
    E --> G[Failure analysis + depth experiment]
    F --> G
```

## Methodology

### Baseline system
Baseline method: TF-IDF sentence ranking with centroid similarity, selecting top 3 sentences per article.
- Implementation: [tfidf_baseline.py](./src/tfidf_baseline.py)
- Rationale: simple, interpretable extractive reference point.

### Stronger system
Stronger method: Maximal Marginal Relevance (MMR) over TF-IDF sentence vectors.
- MMR scoring formula:
  \[
  \text{MMR} = \lambda \cdot \text{relevance} - (1-\lambda)\cdot \text{redundancy}
  \]
- Default configuration: `lambda=0.70`, `max_summary_sentences=3`
- Implementation:
  - [mmr_config.py](./src/mmr_config.py)
  - [mmr_selector.py](./src/mmr_selector.py)
  - [run_mmr_system.py](./src/run_mmr_system.py)

### AI-informed modification
AI suggested tuning MMR relevance weight. A controlled dev-only candidate (`lambda=0.80`) was implemented and tested.
- Decision and finalization artifacts:
  - [ai_step16_decision_record.json](./results/ai_step16_decision_record.json)
  - [ai_mod_dev_comparison.json](./results/ai_mod_dev_comparison.json)
  - [ai_mod_finalization.json](./results/ai_mod_finalization.json)

Outcome: the AI-suggested candidate weakened dev metrics, so it was rejected for the final model. Final test configuration remained `lambda=0.70`.

### Diagnostic evidence
The stronger system exposes internal decision signals:
- sentence relevance scores
- candidate redundancy scores
- per-step MMR candidate table and selected sentence indices

Diagnostics artifacts:
- [mmr_dev_diagnostics.jsonl](./results/mmr_dev_diagnostics.jsonl)
- [mmr_test_diagnostics.jsonl](./results/mmr_test_diagnostics.jsonl)

## Experimental Setup

### Data and split
- Subset size: 2000 samples
- Split: train/dev/test = 1400/300/300
- Seed: 42
- Preprocessing: text normalization + NLTK sentence tokenization

### Evaluation metrics
- ROUGE-1 F1: unigram overlap
- ROUGE-2 F1: bigram overlap
- ROUGE-L F1: longest-common-subsequence overlap
- Additional qualitative proxies in dev AI-mod evaluation:
  - coverage proxy (ROUGE-1 recall)
  - redundancy proxy (repeated unigram ratio)
  - missing-information proxy (1 - ROUGE-L recall)

### Reproducibility settings
- Baseline summary length: 3 sentences
- Stronger system: MMR with `lambda=0.70`, length 3
- AI candidate tested only on dev: `lambda=0.80`
- Final configuration frozen before final test evaluation

### External libraries and major dependencies
- `datasets` (dataset loading)
- `nltk` (sentence tokenization)
- `numpy`, `scikit-learn` (vectorization/similarity and ranking utilities)
- `rouge_score` (ROUGE evaluation)

## Results and Comparison

Primary final comparison (test split) is reported in:
- [step29_comparison_table.csv](./results/step29_comparison_table.csv)
- [step29_comparison_summary.json](./results/step29_comparison_summary.json)

| Metric | Baseline | Stronger (MMR) | AI-modified final | AI vs Baseline | AI vs Stronger |
|---|---:|---:|---:|---|---|
| ROUGE-1 | 0.1709 | 0.1768 | 0.1768 | +0.0059 (improves) | +0.0000 (stays similar) |
| ROUGE-2 | 0.0299 | 0.0310 | 0.0310 | +0.0011 (stays similar) | +0.0000 (stays similar) |
| ROUGE-L | 0.1169 | 0.1175 | 0.1175 | +0.0005 (stays similar) | +0.0000 (stays similar) |

Interpretation:
1. The stronger MMR system improved ROUGE-1 relative to baseline and was competitive on ROUGE-2/ROUGE-L.
2. The final AI-modified system is identical to stronger-system performance because the dev-tested AI variant (`lambda=0.80`) was rejected and the frozen final config reverted to `lambda=0.70`.
3. The observed effect indicates modest gains from redundancy-aware selection, with limited movement on higher-order overlap metrics.

## AI-Copilot Audit and Technical Verification

### AI-copilot decision audit
Audit artifact: [ai_copilot_decision_record_step23.json](./results/ai_copilot_decision_record_step23.json)
Full appendix (separate from main narrative): [ai_copilot_decision_record_appendix.md](./ai_copilot_decision_record_appendix.md)

Included decisions:
- accepted: dev-only tuning-and-freeze protocol
- modified: broad lambda sweep narrowed to one controlled candidate (`lambda=0.80`)
- rejected/ineffective: `lambda=0.80` final adoption rejected due to weaker dev outcomes

### Independent technical verification
Verification artifact: [step22_manual_verification.json](./results/step22_manual_verification.json)

Claim verified:
- For dev example `35984255`, MMR step 2 with `lambda=0.70`, sentence index `5` should be selected.

Result:
- manual candidate MMR values matched code outputs exactly within epsilon (`1e-12`)
- manual top candidate index = code-selected index (`5`)
- conclusion: **match**

This verification supports correctness of the core stronger-system scoring/selection logic.

## Error / Failure Analysis

### Representative test example selection (8 examples)
Selection artifact: [step24_representative_test_examples.json](./results/step24_representative_test_examples.json)

Method:
- compute per-example composite ROUGE (mean of ROUGE-1/2/L F1) on test predictions
- deterministic sampling:
  - 3 lowest failures (bottom 20%)
  - 2 middle/typical (45–55%, nearest median)
  - 3 strongest (top 20%)

### Recurring failure categories
Category artifact: [step25_failure_categories.json](./results/step25_failure_categories.json)

Recurring categories found across failure cases:
1. `compression_mismatch` (3/3)
2. `focus_mismatch_low_overlap` (3/3)
3. `long_document_salience_drift` (3/3)

### Detailed case analysis (3 failures)
Detailed analysis artifact: [step26_detailed_case_analysis.json](./results/step26_detailed_case_analysis.json)

Cases analyzed in depth:
- `38365711`
- `38954676`
- `39153041`

For each case, the report pipeline captures:
- full input article
- expected summary behavior
- system output and reference
- diagnostic evidence from MMR internals
- likely cause and concrete improvement suggestions

### AI diagnosis vs evidence-based diagnosis
Comparison artifact: [step27_ai_vs_human_diagnosis.json](./results/step27_ai_vs_human_diagnosis.json)

For case `38365711`, AI and human analysis aligned on the same root causes (compression mismatch, focus mismatch, salience drift), while the human diagnosis was more explicitly tied to measured thresholds and selection-step evidence.

## Depth Experiment, Conclusion, and Contribution

### Depth experiment
Artifact: [step28_depth_experiment.json](./results/step28_depth_experiment.json)

- Factor changed: `max_summary_sentences` in `{1,2,3,4}`
- Fixed settings: MMR method, `lambda=0.70`, dev split
- Hypothesis: shorter extracts improve focus/compression; longer extracts may hurt precision-oriented overlap

Key finding:
- best ROUGE-1 at 2 sentences (`0.1995`)
- best ROUGE-L at 1 sentence (`0.1424`)
- default 3-sentence setting had substantially larger length ratio and weaker ROUGE-1/ROUGE-L

### Conclusion
The project demonstrates a reproducible baseline-to-stronger-system improvement path and an auditable AI-copilot workflow. MMR provided measurable gain on ROUGE-1 over baseline, while failure analysis showed persistent extractive limitations on concise headline-style references, especially for long documents. The AI-guided modification process was useful for disciplined experimentation even when the tested candidate did not improve the final model.

### Limitation
The system is fully extractive and uses fixed sentence budgeting in the main configuration, which can over-generate relative to one-sentence references and miss globally central phrasing.

### Next improvement
A practical next step is dynamic length control combined with light global-focus boosting (title/query-style terms) under the same dev-only model selection policy.

### Student contribution statement (150–200 words)
I designed and implemented the full summarization pipeline, starting from dataset preparation and reproducible splitting through baseline modeling, stronger MMR-based modeling, evaluation, and analysis. I wrote the project scripts for preprocessing, TF-IDF baseline generation, MMR selection, diagnostics extraction, metric computation, and comparison reporting, then validated outputs using saved JSON/CSV artifacts. I also implemented and tested the AI-informed modification workflow: I converted AI suggestions into a controlled dev-only experiment, executed the candidate configuration, and made the final decision based on measured results instead of adopting AI advice blindly. For technical reliability, I independently verified a core MMR selection claim by manually recomputing all candidate scores and checking equality against code output. I further built the error-analysis pipeline by selecting representative cases, defining recurring failure categories with explicit rules, producing detailed case studies, and comparing AI diagnosis against evidence-based human diagnosis. AI assistance was used as a copilot for design critique and improvement ideas, while all implementation, experiment control, metric interpretation, and final acceptance/rejection decisions were completed and verified by me.

---

# Appendix: AI-Copilot Decision Record

This appendix contains the required three AI-assisted decision examples in a short, technical format. It is intentionally separated from the main report narrative.

Primary source artifact:
- [ai_copilot_decision_record_step23.json](./results/ai_copilot_decision_record_step23.json)

## A1. Accepted suggestion

- **AI role:** design critic  
- **AI proposal:** use dev-only hyperparameter selection and freeze configuration before final test.  
- **Decision:** accepted.  
- **How tested:** implemented controlled workflow and finalized config from dev evidence before test run.  
- **Outcome:** accepted policy enforced successfully; final test used frozen settings.  
- **Evidence:** [ai_mod_finalization.json](./results/ai_mod_finalization.json)

## A2. Modified suggestion

- **AI role:** design critic  
- **AI proposal:** broad lambda sweep (0.50–0.90).  
- **Decision:** modified to one-factor candidate probe (`lambda=0.80`) for interpretability.  
- **How tested:** generated dev predictions for `lambda=0.80` and compared against baseline and stronger system.  
- **Outcome:** produced a clear and auditable accept/reject decision path.  
- **Evidence:** [ai_mod_dev_comparison.json](./results/ai_mod_dev_comparison.json)

## A3. Rejected/ineffective suggestion

- **AI role:** debugging/improvement copilot  
- **AI proposal:** increase relevance pressure to `lambda=0.80` to improve focus.  
- **Decision:** rejected for final model.  
- **How tested:** dev comparison vs stronger (`lambda=0.70`) on ROUGE and quality proxies.  
- **Outcome:** weakened ROUGE-1 and related quality signals; final model reverted to `lambda=0.70`.  
- **Evidence:** [ai_mod_dev_comparison.json](./results/ai_mod_dev_comparison.json), [ai_mod_finalization.json](./results/ai_mod_finalization.json)

## Compact summary table

| Case | AI role | Decision | Testing method | Result |
|---|---|---|---|---|
| Accepted | design critic | Accept dev-only tuning/freeze protocol | Process enforcement + finalization check | Protocol adopted and followed |
| Modified | design critic | Narrow broad sweep to single candidate | Controlled dev comparison | Clear one-factor evidence produced |
| Rejected | debugging/improvement copilot | Reject `lambda=0.80` final adoption | Dev ROUGE + proxy comparison | Candidate underperformed and was dropped |
