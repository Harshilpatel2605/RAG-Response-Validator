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

The BGE threshold is configured as `retrieval.similarity_threshold` in
`configs/default.yaml`. In semantic and hybrid retrieval, it now acts as a
no-evidence threshold: if no chunk reaches 0.71, the sentence gets no evidence and a
zero MiniCheck support score. It is separate from the hybrid RRF ranking score
and from MiniCheck's support threshold. Since 0.71 was tuned for BGE alone, the
combined pipeline's dev results should be reviewed before treating it as final.
The completed hybrid retrieval + MiniCheck dev results are documented in
[the M3 findings](m3-minicheck-retrieval.md); this baseline is retained for
comparison.

## Reproduce

Run these commands from the project directory:

```powershell
.\.venv\Scripts\python.exe data\prepare.py --seed 42 --dev-fraction 0.2
.\.venv\Scripts\python.exe eval\run_baseline.py
```
