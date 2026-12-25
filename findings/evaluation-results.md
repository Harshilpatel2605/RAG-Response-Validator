# Evaluation results

Final evaluation of the RAG Response Validator on the RAGTruth **dev** and held-out **test** splits.

## Final configuration (`configs/default.yaml`)

- **Chunking:** 150 words, 40-word overlap, breaking at blank lines (`dev`: 1,363 chunks; `test`: 1,231 chunks)
- **Stage 1 retrieval:** hybrid BM25 + `BAAI/bge-small-en-v1.5`, `rrf_k = 60`, `candidate_k = 12`, BGE similarity cutoff **disabled (`null`)**
- **Stage 2 reranking:** `cross-encoder/ms-marco-MiniLM-L-6-v2`, keeping `top_k = 3`
- **Support scoring:** `lytang/MiniCheck-Flan-T5-Large`, support threshold **`0.06`**

## Summary table

| Run | Split | Sentences | Gold unsupported | Config threshold | Precision | Recall | F1 | Predicted | Dev-tuned t / F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| BGE similarity baseline | `dev` | 12,710 | 1,076 (8.5%) | 0.71 | 0.1038 | 0.4991 | 0.1718 | 5,174 | — |
| Hybrid + MiniCheck (no reranker) | `dev` | 12,710 | 1,076 (8.5%) | 0.06 | 0.4792 | 0.4823 | 0.4808 | 1,083 | 0.08 / 0.4810 |
| **Hybrid + reranker + MiniCheck** | **`dev`** | **12,710** | **1,076 (8.5%)** | **0.06** | **0.4829** | **0.4870** | **0.4850** | **1,085** | **0.06 / 0.4850** |
| **Hybrid + reranker + MiniCheck** | **`test`** | **10,678** | **623 (5.8%)** | **0.06** | **0.4147** | **0.4719** | **0.4414** | **709** | — *(not tuned on test)* |

Source files:
- `results/v1_similarity_dev.json`
- `results/minicheck_no_rerank_dev.json`
- `results/minicheck_rerank_dev.json`
- `results/minicheck_retrieval_test_full.json`
- `results/bge_similarity_threshold_comparison_dev.json`

## Takeaways

1. **Full pipeline improved `dev` F1 from `0.1718` to `0.4850`** compared to the standalone BGE baseline (see [baseline-similarity.md](baseline-similarity.md)).
2. **Disabling the BGE similarity cutoff gave the biggest improvement.** See [bge-threshold-analysis.md](bge-threshold-analysis.md) for the full sweep (`0.2379` at `0.71` vs. `0.4850` with `null`).
3. **Stage-2 cross-encoder reranking improved `dev` F1 from `0.4808` to `0.4850`** at the configured threshold (`0.06`), lifting both precision (`0.4792 → 0.4829`) and recall (`0.4823 → 0.4870`), with zero retrieval misses. It also fixed exact-name lookup failures on longer PDFs where RRF `k = 60` flattened large BM25 scores.
4. **`0.06` matches the optimal `dev` threshold** (`tuned_minicheck_threshold = 0.06`, `F1 = 0.4850`), so no change to `configs/default.yaml` is needed.
5. **Held-out `test` generalizes solidly at `F1 = 0.4414`** (`P = 0.4147`, `R = 0.4719`, `709` predicted vs. `623` gold). The lower test precision and F1 reflect the lower unsupported base rate in `test` (**5.8%** vs. **8.5%** in `dev`) and zero tuning on `test`.

## Reproducing

Run [notebooks/colab_eval.ipynb](../notebooks/colab_eval.ipynb) on a Google Colab **T4 GPU** runtime.
