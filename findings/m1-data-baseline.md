# M1: Data and baseline findings

## What we did

- Used the RAGTruth dataset and kept good-quality QA and Summary responses.
- Split each response into sentences and kept character offsets so annotation
  spans could be matched to the right sentence.
- Marked a sentence unsupported if it overlaps any RAGTruth hallucination span.
- Set aside 20% of training sources for development, using seed 42. The same
  source never appears in more than one split.
- Prepared the official test split, but did not use it to tune or score this
  baseline.

Prepared data is in `data/processed/`. Sentence rows refer to their source text
in the separate `evidence.jsonl` file.

## How the baseline was measured

The first baseline uses the local `BAAI/bge-small-en-v1.5` embedding model. It
compares each answer sentence with the source document's evidence chunks and
uses the best cosine-similarity score. A lower score means the sentence is less
similar to the source.

We tried thresholds from 0.05 to 0.95 in steps of 0.01. A sentence below the
threshold is predicted unsupported. The threshold with the best F1 on the dev
set was **0.71**.

## Dev results

- Sentences: **12,710** across **327** source documents
- Unsupported according to annotations: **1,076**
- Predicted unsupported by the baseline: **5,174**
- Precision: **10.38%** — of the sentences flagged, how many were truly unsupported
- Recall: **49.91%** — of the unsupported sentences, how many were flagged
- F1: **0.1718**

F1 combines precision and recall into one score. This is a simple similarity
baseline, so the low score is a starting point for comparison, not the result
expected from the completed validator.

The full metrics are saved in `results/v1_similarity_dev.json`.

The **0.71** threshold applies only to this standalone BGE-only baseline. In the
combined hybrid retrieval + MiniCheck pipeline, the BGE cutoff is disabled
(`retrieval.similarity_threshold: null`) because the dev sweep showed it dropped
mostly gold-supported sentences. See [the M3 findings](m3-minicheck-retrieval.md);
this baseline is retained for comparison.

## Reproduce

Run these commands from the project directory:

```powershell
.\.venv\Scripts\python.exe data\prepare.py --seed 42 --dev-fraction 0.2
.\.venv\Scripts\python.exe eval\run_baseline.py
```
