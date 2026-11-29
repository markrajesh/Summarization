# 3–5 Minute Demo Talking Points

## 1. Opening — 30 seconds
“This project compares a TF-IDF baseline with an MMR extractive summarizer on XSum. I am demonstrating one test example, including one MMR decision, ROUGE, and a documented limitation.”

## 2. Project overview — 30 seconds
- Baseline: TF-IDF sentences ranked against the article centroid; fixed at 3 sentences.
- Stronger method: MMR balances relevance and redundancy; λ = 0.70.
- Evaluation: ROUGE-1/2/L plus diagnostics and representative failures.

## 3. Live run — 45 seconds
Run:
```bash
python src/demo_representative_input.py --id 38954676
```
Point out: reference = “You're tired and stiff after a long flight and you can't wait to land.”

## 4. First MMR decision — 45 seconds
- MMR = 0.70 × relevance − 0.30 × redundancy.
- Sentence 34 is selected with MMR 0.2899.
- Relevance 0.4141; redundancy 0.0000 in the first step.
- Sentence 19 is the next-best alternative at 0.2666.

## 5. Metric — 45 seconds
- ROUGE-1 measures overlap of single words.
- Example: baseline 0.0345; MMR 0.0354.
- Test set: baseline 0.170928; MMR 0.176844; improvement 0.005917.
- Be precise: ROUGE is useful for comparison but not complete evidence of semantic quality.

## 6. Failure — 45 seconds
- Generated summary: 96 words; reference: 14 words.
- Prediction shares no unique content overlap with the reference in the recorded analysis.
- Categories: compression mismatch, focus mismatch/low overlap, and long-document salience drift.
- Limitation: extractive MMR follows local article relevance and cannot generate an abstract headline.

## 7. Parameter choice — 30 seconds
- AI suggested λ = 0.80.
- One-factor development experiment showed it did not improve enough versus λ = 0.70.
- λ = 0.70 was frozen before test evaluation.
- Optional depth finding: dev best ROUGE-1 at 2 sentences and best ROUGE-L at 1 sentence.

## 8. Closing — 20 seconds
“The project demonstrates a modest, reproducible MMR improvement and a clear limitation. The live failure shows why ROUGE and sentence relevance alone do not guarantee a concise, abstract summary.”
