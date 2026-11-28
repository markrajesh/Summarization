# Implementation Plan for the Summarization Project

This document breaks the project into a clear task-by-task checklist so you can implement the work step by step.

## Phase 1: Project Setup and Dataset Preparation

### Task 1: Confirm the project direction
- [x] Confirm that the project will be an extractive summarization system
- [x] Confirm the chosen dataset: XSum subset or a small CNN/DailyMail subset
- [x] Confirm that the project will include:
  - baseline system
  - stronger NLP system
  - AI-informed modification
  - evaluation and analysis

#### Step 1 decisions (confirmed)
- Summarization setup: **generic extractive summarization**
- Dataset: **XSum**
- Subset size target: **2000** document-summary pairs
- Baseline: **TF-IDF sentence ranking**
- Stronger system: **MMR with TF-IDF sentence vectors**

### Task 2: Create the project structure
- [x] Create a project folder with subfolders such as:
  - `data/`
  - `notebooks/` or `src/`
  - `results/`
  - `reports/`
- [x] Create a notebook or Python script entry point for the implementation
- [x] Set up a clean working directory and keep outputs organized

### Task 3: Install and verify required libraries
- [x] Install Python packages needed for the project:
  - `pandas`
  - `numpy`
  - `scikit-learn`
  - `nltk`
  - `rouge-score` or `evaluate`
  - optional: `sentence-transformers`
- [x] Confirm the environment runs without errors
- [x] Test import of each package

### Task 4: Download or prepare the dataset
- [x] Download a small subset of XSum or CNN/DailyMail
- [x] Save the dataset in a local folder
- [x] Confirm the dataset contains:
  - article text
  - human-written reference summary
- [x] Record dataset source and dataset URL for the report
- Completed with:
  - Dataset source: Hugging Face `EdinburghNLP/xsum`
  - Dataset URL: `https://huggingface.co/datasets/EdinburghNLP/xsum`
  - Local subset file: `data/xsum_subset_2000.jsonl`
  - Metadata file: `data/xsum_subset_2000_metadata.json`
  - Sampling method: shuffled with seed `42`, first `2000` valid rows

### Task 5: Create a reproducible data split
- [x] Decide on the train/dev/test ratio
- [x] Create a split such as 70/15/15
- [x] Save the split indices or dataset subsets clearly
- [x] Ensure the same split is reused for all models and experiments
- Completed with:
  - Ratio: `70/15/15` (train/dev/test)
  - Seed: `42`
  - Split files:
    - `data/xsum_train.jsonl` (1400)
    - `data/xsum_dev.jsonl` (300)
    - `data/xsum_test.jsonl` (300)
  - Reproducibility artifacts:
    - `data/xsum_split_indices.json`
    - `data/xsum_split_metadata.json`

### Task 6: Preprocess the dataset
- [x] Load article + summary pairs
- [x] Remove empty or malformed examples
- [x] Tokenize text into sentences
- [x] Clean punctuation and whitespace where needed
- [x] Keep a consistent preprocessing pipeline for all experiments
- Completed with:
  - Script: `src/preprocess_data.py`
  - Preprocessed files:
    - `data/xsum_train_preprocessed.jsonl`
    - `data/xsum_dev_preprocessed.jsonl`
    - `data/xsum_test_preprocessed.jsonl`
  - Metadata: `data/xsum_preprocessing_metadata.json`
  - Row outcomes: `2000` input, `2000` output, `0` dropped

## Phase 2: Baseline System

### Task 7: Implement the baseline system
Choose one of the following:
- [ ] Lead baseline (first 2–3 sentences)
- [x] TF-IDF sentence selection baseline
- Completed with:
  - Script: `src/tfidf_baseline.py`
  - Method: TF-IDF sentence ranking against article centroid
  - Summary length: top `3` ranked sentences in original document order
  - Outputs:
    - `results/baseline_tfidf_dev_predictions.jsonl`
    - `results/baseline_tfidf_test_predictions.jsonl`
    - `results/baseline_tfidf_metadata.json`

### Task 8: Build the lead baseline
- [ ] Write a function that extracts the first N sentences from each article
- [ ] Choose a summary length target
- [ ] Generate baseline summaries for the train/dev/test data
- [ ] Check output quality and structure

### Task 9: Build the TF-IDF baseline (recommended)
- [x] Build a sentence tokenizer for article text
- [x] Compute TF-IDF vectors for sentences
- [x] Score each sentence by relevance to the article or topic words
- [x] Select the top-ranked sentences for the summary
- [x] Generate baseline summaries for dev and test sets
- Completed with:
  - Script: `src/tfidf_baseline.py`
  - Input files:
    - `data/xsum_dev_preprocessed.jsonl`
    - `data/xsum_test_preprocessed.jsonl`
  - Output files:
    - `results/baseline_tfidf_dev_predictions.jsonl` (300 rows)
    - `results/baseline_tfidf_test_predictions.jsonl` (300 rows)
  - Metadata:
    - `results/baseline_tfidf_metadata.json`

### Task 10: Evaluate the baseline
- [x] Compute ROUGE-1, ROUGE-2, and ROUGE-L for the baseline
- [x] Save the results in a table
- [x] Record baseline performance clearly for the report
- Completed with:
  - Script: `src/evaluate_baseline.py`
  - Output files:
    - `results/baseline_rouge_scores.json`
    - `results/baseline_rouge_scores_table.csv`
  - ROUGE (average F1):
    - Dev: R-1 `0.1758`, R-2 `0.0298`, R-L `0.1165`
    - Test: R-1 `0.1709`, R-2 `0.0299`, R-L `0.1169`

## Phase 3: Stronger NLP System

### Task 11: Implement the stronger system concept
- [x] Choose a stronger method such as MMR or query-focused selection
- [x] Confirm the method is more advanced than the baseline but still feasible to implement
- Completed with:
  - Chosen stronger method: **MMR (Maximal Marginal Relevance)** with TF-IDF sentence vectors
  - Rationale:
    - More advanced than baseline by optimizing a **trade-off** between relevance and redundancy
    - Feasible with current stack (`scikit-learn`, `numpy`) and current preprocessed sentence inputs
  - Locked design for Step 12:
    - Relevance: cosine similarity between each sentence vector and document centroid
    - Redundancy: max cosine similarity to already selected sentence vectors
    - Selection rule: greedy MMR until summary length target is reached
    - Initial hyperparameters: `lambda=0.70`, `max_summary_sentences=3`
  - Config module added:
    - `src/mmr_config.py` (MMR config + MMR scoring formula)

### Task 12: Build MMR sentence selection
- [x] Define sentence relevance score
- [x] Define redundancy penalty against already selected sentences
- [x] Implement the MMR formula
- [x] Choose a lambda value for balancing relevance vs redundancy
- [x] Select sentences greedily until the summary length target is reached
- Completed with:
  - Core selector module: `src/mmr_selector.py`
  - Formula module: `src/mmr_config.py`
  - Relevance score:
    - cosine similarity between sentence TF-IDF vector and document centroid
  - Redundancy penalty:
    - maximum cosine similarity between candidate sentence and already selected sentences
  - MMR formula:
    - `MMR = lambda * relevance - (1 - lambda) * redundancy`
  - Hyperparameters locked:
    - `lambda_relevance = 0.70`
    - `max_summary_sentences = 3`
  - Selection strategy:
    - greedy, step-by-step candidate scoring until sentence budget is reached

### Task 13: Run the stronger system on the dataset
- [x] Generate summaries for train/dev/test examples
- [x] Check a few sample outputs manually
- [x] Ensure the selected sentences are coherent and not repetitive
- Completed with:
  - Script: `src/run_mmr_system.py`
  - Inputs:
    - `data/xsum_train_preprocessed.jsonl`
    - `data/xsum_dev_preprocessed.jsonl`
    - `data/xsum_test_preprocessed.jsonl`
  - Outputs:
    - `results/mmr_train_predictions.jsonl` (1400 rows)
    - `results/mmr_dev_predictions.jsonl` (300 rows)
    - `results/mmr_test_predictions.jsonl` (300 rows)
    - `results/mmr_predictions_metadata.json`
  - Manual spot checks:
    - Reviewed sample predictions from train/dev/test for content relevance and readability
    - Checked selection order vs final ordered summary sentence indices
  - Repetition/structure sanity checks:
    - duplicate selected index rows: `0` across all splits
    - selected-count mismatch rows: `0` across all splits
    - empty prediction rows: `0` across all splits

### Task 14: Add diagnostic evidence
- [x] Save sentence-level relevance scores
- [x] Save redundancy scores
- [x] Save MMR scores
- [x] Store selected vs rejected sentences for explanation
- [x] Pick 2–3 representative examples to inspect manually
- Completed with:
  - Script: `src/generate_mmr_diagnostics.py`
  - Diagnostic output files:
    - `results/mmr_train_diagnostics.jsonl` (1400 rows)
    - `results/mmr_dev_diagnostics.jsonl` (300 rows)
    - `results/mmr_test_diagnostics.jsonl` (300 rows)
  - Additional artifacts:
    - `results/mmr_representative_examples.json` (3 manually inspected dev examples)
    - `results/mmr_diagnostics_metadata.json`
  - Stored diagnostics include:
    - sentence-level relevance (`relevance_score`)
    - sentence-level redundancy (`max_redundancy_score`)
    - sentence-level MMR (`max_mmr_score`)
    - selected vs rejected sentence indices
    - per-step candidate scoring and selected sentence at each MMR step
  - Representative examples selected for inspection (dev IDs):
    - `35984255` (9 sentences)
    - `38517358` (15 sentences)
    - `36230397` (24 sentences)

### Task 15: Evaluate the stronger system
- [x] Compute ROUGE scores for the stronger system
- [x] Compare with the baseline
- [x] Record where it improves, stays similar, or weakens
- Completed with:
  - Script: `src/evaluate_mmr.py`
  - Stronger-system ROUGE outputs:
    - `results/mmr_rouge_scores.json`
    - `results/mmr_rouge_scores_table.csv`
  - Baseline comparison outputs:
    - `results/mmr_vs_baseline_comparison.json`
    - `results/mmr_vs_baseline_comparison_table.csv`
  - MMR ROUGE (average F1):
    - Dev: R-1 `0.1825`, R-2 `0.0317`, R-L `0.1184`
    - Test: R-1 `0.1768`, R-2 `0.0310`, R-L `0.1175`
  - Comparison summary (MMR - baseline, threshold `±0.002` for "stays similar"):
    - Improves:
      - Dev R-1 `+0.0067`
      - Test R-1 `+0.0059`
    - Stays similar:
      - Dev R-2 `+0.0019`, Dev R-L `+0.0019`
      - Test R-2 `+0.0011`, Test R-L `+0.0005`
    - Weakens:
      - None at current threshold

## Phase 4: AI-Informed Modification

### Task 16: Use AI as a design or debugging copilot
- [x] Use AI in at least two explicit copilot roles for this phase:
  - design critic (critique pipeline/evaluation design)
  - debugging/improvement copilot (suggest a concrete upgrade)
- [x] Collect at least 2 candidate modification ideas from AI, then choose 1 to test
- [x] Record the prompt context, AI suggestion, your decision, and rationale in your decision notes
- [x] Ensure the planned modification is implemented by you in code (AI is advisory only)
- Completed with:
  - Script: `src/record_ai_step16.py`
  - Decision record artifact: `results/ai_step16_decision_record.json`
  - AI roles used:
    - design critic: suggested dev-only MMR lambda sweep
    - debugging/improvement copilot: suggested keyword/entity coverage boost
  - Candidate decisions:
    - Selected for Step 17: `lambda_dev_tuning`
    - Deferred: `keyword_entity_boost`
  - Rationale for selected change:
    - low implementation risk
    - interpretable single-factor experiment
    - compliant with dev-only selection before final test evaluation

### Task 17: Implement one AI-informed modification
Recommended options:
- [x] Tune MMR lambda
- [ ] Change sentence count or summary length target
- [ ] Add a named-entity or keyword boost
- [ ] Try a query-focused variant
- [x] Keep all other settings fixed so the effect of this one change is interpretable
- [x] Keep the same preprocessing and split protocol as baseline/stronger system
- Completed with:
  - Script update: `src/run_mmr_system.py`
  - Implementation details:
    - Added configurable `--lambda-relevance` while preserving default behavior (`0.70`)
    - Added `--max-summary-sentences`, `--splits`, and `--output-tag` for controlled variant runs
    - Kept core MMR logic, preprocessing pipeline, and summary assembly unchanged
  - AI-modified variant run (dev-only candidate for Step 18 evaluation):
    - Command: `python src/run_mmr_system.py --splits dev --lambda-relevance 0.80 --output-tag mmr_ai_lambda_0_80`
    - Outputs:
      - `results/mmr_ai_lambda_0_80_dev_predictions.jsonl`
      - `results/mmr_ai_lambda_0_80_predictions_metadata.json`

### Task 18: Test the AI-informed modification on development data
- [x] Evaluate the modified system on the dev split
- [x] Compare with both baseline and stronger system (same metrics/table format)
- [x] Include brief qualitative checks (coverage, redundancy, missing key information)
- [x] Decide whether to keep, reject, or modify the suggested change
- [x] Do not tune against the test split
- Completed with:
  - Script: `src/evaluate_ai_modification_dev.py`
  - Inputs:
    - `results/baseline_tfidf_dev_predictions.jsonl`
    - `results/mmr_dev_predictions.jsonl`
    - `results/mmr_ai_lambda_0_80_dev_predictions.jsonl`
  - Outputs:
    - `results/ai_mod_dev_comparison.json`
    - `results/ai_mod_dev_metrics_table.csv`
    - `results/ai_mod_dev_vs_stronger_table.csv`
  - Dev comparison summary (AI-modified `lambda=0.80` vs stronger `lambda=0.70`):
    - ROUGE-1: `-0.0033` (weakens)
    - ROUGE-2: `-0.0010` (stays similar)
    - ROUGE-L: `-0.0009` (stays similar)
  - Brief qualitative proxy checks:
    - Coverage proxy (ROUGE-1 recall): `-0.0051` (weakens)
    - Redundancy proxy (repeated unigram ratio, lower is better): `+0.0119` (weakens)
    - Missing-info proxy (1 - ROUGE-L recall, lower is better): `+0.0002` (stays similar)
  - Step 18 decision:
    - `modify_or_reject` (do not keep `lambda=0.80` as final candidate)

### Task 19: Finalize the AI-modified system
- [x] Keep the approach that performs best on development data
- [x] Report the chosen hyperparameters clearly
- [x] Freeze the final design/config before touching the final test set
- [x] Mark whether the AI-informed idea was accepted, modified, or rejected (for audit traceability)
- Completed with:
  - Script: `src/finalize_ai_modification.py`
  - Finalization artifact: `results/ai_mod_finalization.json`
  - Frozen config chosen from dev evidence:
    - Method: `mmr_tfidf_sentence_selection`
    - `lambda_relevance=0.70`
    - `max_summary_sentences=3`
  - Frozen dev run artifact for reproducibility:
    - `results/mmr_ai_final_lambda_0_70_dev_predictions.jsonl`
    - `results/mmr_ai_final_lambda_0_70_predictions_metadata.json`
  - AI-informed status for audit:
    - `modified_then_rejected_for_final_model` (tested `lambda=0.80` weakened dev results; final model keeps `0.70`)

### Task 20: Evaluate the AI-modified system on the test set
- [x] Run one final test evaluation with the frozen AI-modified system
- [x] Save one compact 3-way comparison table: baseline vs stronger vs AI-modified
- [x] Record gains/losses/similarities honestly and explain likely causes
- [x] If any stochastic component is introduced, report simple uncertainty handling (e.g., repeated runs or CI note)
- Completed with:
  - Scripts:
    - `src/run_mmr_system.py` (frozen config test run)
    - `src/evaluate_ai_modification_test.py` (Step 20 evaluator)
  - Frozen AI-modified test outputs:
    - `results/mmr_ai_final_lambda_0_70_test_predictions.jsonl`
    - `results/mmr_ai_final_lambda_0_70_predictions_metadata.json`
  - Step 20 evaluation outputs:
    - `results/ai_mod_test_evaluation.json`
    - `results/ai_mod_test_3way_comparison_table.csv`
  - Test 3-way ROUGE comparison (AI-modified final):
    - vs Baseline:
      - R-1 `+0.0059` (improves)
      - R-2 `+0.0011` (stays similar)
      - R-L `+0.0005` (stays similar)
    - vs Stronger system:
      - R-1 `+0.0000` (stays similar)
      - R-2 `+0.0000` (stays similar)
      - R-L `+0.0000` (stays similar)
  - Interpretation:
    - AI-informed candidate `lambda=0.80` was rejected at dev stage; final frozen AI-modified config matches stronger system (`lambda=0.70`), so test metrics are identical to stronger system.
  - Uncertainty handling note:
    - Pipeline is deterministic for fixed data/config; repeated runs are not required.

## Phase 5: Technical Verification and AI Audit

### Task 21: Choose one important technical claim to verify manually
Examples:
- [ ] manual TF-IDF score calculation
- [ ] manual MMR selection step
- [ ] manual ROUGE score computation

### Task 22: Perform independent verification
- [ ] Write down exact inputs
- [ ] Show intermediate values
- [ ] Show the final computed value
- [ ] Compare with the code output
- [ ] Record whether the code matched the manual result

### Task 23: Document the AI-Copilot Decision Record
- [ ] Add one accepted AI suggestion
- [ ] Add one modified AI suggestion
- [ ] Add one rejected or ineffective AI suggestion
- [ ] For each, record:
  - what AI proposed
  - your decision
  - how you tested it
  - what happened

## Phase 6: Error Analysis and Depth Experiment

### Task 24: Select 8 representative test examples
- [ ] Choose 8 examples using a stated selection method
- [ ] Include a mix of strong and weak outputs
- [ ] Ensure at least 3 examples are failures

### Task 25: Group failures into recurring categories
- [ ] Identify at least 2 recurring failure types
- [ ] Examples:
  - missing evidence
  - redundancy
  - ambiguity
  - entity mismatch
  - retrieval failure
- [ ] Explain each failure type clearly

### Task 26: Analyze at least 3 cases in detail
For each chosen case:
- [ ] Show input article
- [ ] Describe expected summary behavior
- [ ] Show system output
- [ ] Show diagnostic evidence
- [ ] Explain likely cause
- [ ] Suggest possible improvement

### Task 27: Compare the AI diagnosis with your own diagnosis for at least one failure
- [ ] Summarize the AI explanation
- [ ] Summarize your evidence-based explanation
- [ ] State whether they align or differ

### Task 28: Run a depth experiment
- [ ] Choose one meaningful factor to vary
- [ ] Examples:
  - MMR lambda
  - summary length
  - top-k sentence count
  - sentence representation choice
- [ ] Test a small hypothesis
- [ ] Keep the experiment simple and interpretable
- [ ] Record the result clearly

## Phase 7: Results, Reporting, and Finalization

### Task 29: Prepare a comparison table
- [ ] Create a table with baseline, stronger system, and AI-modified system
- [ ] Include ROUGE scores and a short interpretation
- [ ] Note whether performance improved, stayed similar, or degraded

### Task 30: Write the technical report
Complete the required sections:
- [ ] Problem and System Overview
- [ ] Methodology
- [ ] Experimental Setup
- [ ] Results and Comparison
- [ ] AI-Copilot Audit and Technical Verification
- [ ] Error / Failure Analysis
- [ ] Depth Experiment, Conclusion, and Contribution

### Task 31: Write the AI-Copilot Decision Record appendix
- [ ] Put the three AI decision examples in an appendix
- [ ] Keep it short and technical
- [ ] Ensure it is separate from the main report narrative

### Task 32: Finalize the notebook
- [ ] Ensure the notebook runs without errors
- [ ] Include all code for:
  - data prep
  - baseline
  - stronger system
  - AI modification
  - evaluation
  - diagnostics
  - failure analysis
- [ ] Add comments only where needed for clarity

### Task 33: Run a final check
- [ ] Ensure the notebook produces the reported outputs consistently
- [ ] Re-read the notebook and report for logic consistency
- [ ] Check that the same split and metrics are used everywhere
- [ ] Verify all required sections are included

### Task 34: Prepare for the 3–5 minute defense
- [ ] Prepare one representative example to demonstrate
- [ ] Prepare one metric explanation
- [ ] Prepare one failure example
- [ ] Prepare one design choice or parameter explanation
- [ ] Practice the short explanation clearly

## Recommended Execution Order

Follow this order strictly:
1. Setup + dataset + split
2. Baseline implementation
3. Stronger system implementation
4. Diagnostics
5. AI modification
6. Evaluation comparison
7. Technical verification
8. Failure analysis
9. Depth experiment
10. Report and notebook finalization

## Suggested Completion Milestone

By the end of the project, you should have:
- [ ] a working summarization notebook or source package
- [ ] a reproducible baseline
- [ ] a stronger NLP method
- [ ] a documented AI-assisted decision process
- [ ] an evaluation table and failure analysis
- [ ] a final report with all required sections

## Notes
- Keep the system simple and interpretable.
- Do not use an LLM as the final system being evaluated.
- Use AI as a collaborator, not as the actual summarization model.
- Keep the experimental design honest and well-documented.
- If an AI suggestion fails, note that clearly and explain why.
