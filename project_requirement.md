# Project Requirement: Summarization System

## 1. Project Overview

This project requires you to build and evaluate an NLP system for text summarization. You will choose one summarization problem, construct a simple baseline, then implement a stronger NLP approach, integrate AI as a development copilot, and critically analyze where the system succeeds and fails.

The central goal is to demonstrate that you can design, implement, evaluate, and explain an NLP pipeline rather than simply generating text or code with an LLM. AI assistance is allowed and encouraged, but the system being evaluated must not be an LLM acting as the final model.

## 2. Core Task

You will create a summarization system that produces a shorter version of a document while preserving the most important information.

The project may use either:
- A generic summarization setup
- A query-focused summarization setup

The task must involve a clear baseline and an improved method.

## 3. Required System Components

### Baseline system
Build a simple, understandable, and reproducible baseline. Acceptable examples include:
- lead-sentence baseline
- TF-IDF sentence ranking
- other straightforward relevance-based extractive methods

The baseline should be easy to explain and should serve as a reference point for comparison.

### Stronger NLP system
Implement a more capable summarization method for the same task. Examples include:
- Maximal Marginal Relevance (MMR)
- query-focused sentence selection
- another relevance-and-redundancy-aware scoring approach

This stronger system should explain:
- the input representation
- the processing steps
- the output
- why it is expected to outperform the baseline

### Diagnostic evidence
Do not return only a final summary. The system must expose at least one meaningful intermediate signal that supports interpretation, such as:
- sentence relevance scores
- redundancy scores
- MMR scores
- sentence selection/rejection decisions

These diagnostics should help explain why the system chose or rejected a sentence.

### AI-informed modification
Use generative AI to suggest or critique one possible system change. Implement the change yourself and evaluate it.

This modification can:
- improve performance
- have no measurable effect
- hurt performance

All outcomes are acceptable if the experiment and interpretation are sound.

## 4. AI Copilot Requirement

AI may be used as a collaborator in the development process, but not as a replacement for the actual NLP system.

You must use AI in at least three distinct roles:
1. Design critic
   - Ask AI to critique the pipeline, baseline, evaluation, or experimental design.
2. Debugging/improvement copilot
   - Ask AI to diagnose an error or suggest a component upgrade.
3. Test designer
   - Ask AI to generate difficult, ambiguous, or edge-case inputs.

### AI-Copilot Decision Record
Document at least three meaningful AI suggestions, including:
- one suggestion you accepted
- one suggestion you modified
- one suggestion you rejected or found ineffective

For each suggestion, record:
- what the AI proposed
- your decision
- how you tested it
- what happened

Do not submit a long list of prompts; focus on technical judgment and validation.

## 5. Independent Technical Verification

Choose one important calculation, score, or technical claim from the summarization system and verify it independently.

Examples include:
- a sentence score
- an MMR selection step
- a ROUGE score computation

You must show the actual inputs, intermediate values, and final result, then compare the manual result with the code and AI output.

## 6. Required Evaluation and Experiments

### Evaluation
Use evaluation measures appropriate for summarization, including at least:
- ROUGE-N
- ROUGE-L
- discussion of coverage, redundancy, and missing information

### Required setup
Use the same train/development/test split for:
- baseline
- stronger system
- AI-informed modification

Do not repeatedly tune on the final test set. Hyperparameters or AI suggestions must be selected using development data only.

### Required result reporting
Report one compact comparison of the three conditions using suitable metrics.

Analyze at least 8 representative test examples. This selection should be stated explicitly.

At least 3 of these examples must be failures from at least 2 recurring failure categories, such as:
- ambiguity
- unknown entities or words
- missing evidence
- redundancy
- retrieval failure
- word-order issues

Discuss at least 3 cases in detail.

### Depth experiment
Perform one deeper experiment by changing one meaningful factor and testing a small hypothesis.

Examples include:
- top-k value
- beam width
- MMR lambda
- window size
- representation choice
- decoding strategy

This experiment should provide additional insight beyond the main comparison.

### Uncertainty and stochasticity
For stochastic models, use 3 runs when computationally feasible. If repeated training is expensive, use a reasonable confidence interval or other uncertainty estimate and explain the approach.

## 7. Recommended Datasets

Use a document dataset paired with human-written summaries.

Recommended options:
- XSum
  - BBC news articles paired with one-sentence summaries
  - Convenient for a compact project
- CNN/DailyMail
  - News articles paired with highlights/reference summaries

Suggested scope:
- Use a few hundred to a few thousand documents for TF-IDF/MMR extractive experiments.
- Avoid downloading the full corpus unless the method genuinely requires it.

## 8. Deliverables

The project will be graded based on the following deliverables:

1. Code / notebook
   - One organized notebook or source package
   - Must run without errors
   - Must include baseline, stronger system, AI-informed modification, evaluation, and diagnostics
   - A Jupyter notebook is recommended so outputs remain visible

2. Technical report
   - Must explain what was built and what was learned
   - Should not simply describe source code line by line

3. AI-Copilot Decision Record
   - Include the three AI decisions described above
   - Place it in an appendix and do not let it consume the main report space

4. Demonstration / technical defense
   - 3–5 minute demonstration
   - Run one new or representative input
   - Explain one system decision, one metric/score, one failure/limitation, and one design or parameter choice

## 9. Technical Report Structure

The final report should include the following sections:

### Problem and System Overview
- State the task and why it is useful or interesting
- Identify the dataset and what the inputs and outputs look like
- Include the dataset URL
- State one driving question or hypothesis
- Include a simple architecture diagram showing:
  - input
  - baseline / stronger method
  - prediction / output
  - evaluation / analysis

### Methodology
- Explain the baseline and its information source
- Explain how the baseline makes predictions
- Describe the stronger method step by step
- Include equations, algorithms, or scoring functions when relevant
- Explain the AI-informed modification and rationale
- Describe the diagnostic evidence produced by the system

### Experimental Setup
- Describe dataset size and preprocessing
- State train/development/test split
- State evaluation metrics and what each metric measures
- Report important settings and hyperparameters needed to reproduce the experiment
- Identify external libraries, pretrained models, or substantial external code used

### Results and Comparison
- Present one clear table or figure comparing baseline, stronger system, and AI-informed modification
- Quantify improvements, regressions, or similarities
- Explain what may have caused the observed effect

### AI-Copilot Audit and Technical Verification
- Summarize accepted, modified, and rejected/ineffective AI suggestions
- Show independent technical verification and compare with AI/code results
- Explain what this verification taught you about the algorithm

### Error / Failure Analysis
- State how the 8 representative examples were selected
- Group failures into at least 2 recurring categories
- Discuss at least 3 cases in detail: input, expected output, system output, diagnostic evidence, likely cause, and possible improvement
- For at least one case, compare AI diagnosis with your own evidence-based diagnosis

### Depth Experiment, Conclusion, and Contribution
- State the depth-experiment hypothesis and changed factor
- Summarize the most important finding, one limitation, and one next improvement
- Include a 150–200 word student contribution statement describing what you personally designed, implemented, modified, tested, and analyzed, plus any work substantially generated by AI and how you verified or revised it

## 10. Success Criteria

A strong submission should show:
- a clear understanding of the summarization task
- a reproducible baseline and a stronger method
- appropriate evaluation and analysis
- technical evidence beyond final output alone
- meaningful AI-assisted development with critical judgment
- independent verification of key calculations or claims
- honest failure analysis and a thoughtful conclusion

## 11. Summary

This project is not simply about generating summaries. It is an end-to-end NLP engineering task requiring baseline construction, stronger-model development, evaluation, AI-assisted iteration, diagnostic reasoning, and careful failure analysis. Success depends on both technical execution and the ability to explain and defend the system under realistic conditions.
