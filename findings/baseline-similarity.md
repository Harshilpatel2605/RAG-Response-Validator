# Baseline similarity results

Standalone embedding-similarity baseline used as the starting point for comparison.

## Data setup

- Dataset: RAGTruth (good-quality QA and Summary responses)
- Sentence splitting preserves exact character offsets; any sentence overlapping a RAGTruth hallucination span is labeled unsupported (`1`).
- Split: 20% of training sources held out for `dev` (`seed 42`); no `source_id` appears in more than one split.
- Official `test` split was kept separate and never used to tune thresholds.

## Method

- Embedding model: `BAAI/bge-small-en-v1.5`
- Score: highest cosine similarity between the answer sentence and any chunk of the source document.
- Swept thresholds from `0.05` to `0.95` (step `0.01`) on `dev`; best F1 was at **`0.71`**.

## Dev results

Source: `results/v1_similarity_dev.json`

| Metric | Value |
|---|---:|
| Sentences (`dev`) | 12,710 across 327 documents (886 chunks) |
| Gold unsupported sentences | 1,076 (8.5%) |
| Predicted unsupported | 5,174 |
| Threshold | 0.71 |
| Precision | 0.1038 |
| Recall | 0.4991 |
| F1 | 0.1718 |

The **`0.71`** threshold applies only to this standalone baseline. In the combined hybrid retrieval + reranker + MiniCheck pipeline, the BGE similarity cutoff is disabled (`null`); see [bge-threshold-analysis.md](bge-threshold-analysis.md) and [evaluation-results.md](evaluation-results.md).

## Reproduce

```powershell
.\.venv\Scripts\python.exe data\prepare.py --seed 42 --dev-fraction 0.2
.\.venv\Scripts\python.exe eval\run_baseline.py
```
