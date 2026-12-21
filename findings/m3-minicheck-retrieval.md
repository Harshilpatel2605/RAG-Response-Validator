# M3: MiniCheck with hybrid top-3 retrieval

## Evaluation setup

- Split: full RAGTruth dev split (seed 42)
- Sentences: **12,710** across **327** evidence documents
- Gold unsupported sentences: **1,076**
- Chunking: **150** words, **40** overlap (**1,221** evidence chunks)
- Retrieval: hybrid BM25 + BGE (`BAAI/bge-small-en-v1.5`), top-k **3**, RRF k **60**
- BGE similarity threshold: **disabled (`null`)**
- MiniCheck model: `lytang/MiniCheck-Flan-T5-Large`

Result files:
- `results/minicheck_retrieval_dev_no_threshold.json` (full dev run without BGE cutoff)
- `results/bge_similarity_threshold_comparison_dev.json` (offline BGE threshold sweep)
- `results/minicheck_no_threshold_smoke.json` (32-sentence smoke check)

## Key decision

The BGE similarity cutoff (`retrieval.similarity_threshold`) is now **disabled (`null`)**,
and the MiniCheck support threshold (`models.minicheck.support_threshold`) is set to
**0.06**, tuned on dev.

## Results

### Overall progression on full dev (12,710 sentences)

| Configuration | Precision (unsupported) | Recall (unsupported) | F1 (unsupported) | Predicted unsupported |
|---|---:|---:|---:|---:|
| M1 BGE similarity baseline (`0.71`) | 0.1038 | 0.4991 | 0.1718 | 5,174 |
| Earlier hybrid + MiniCheck (`bge=0.71`, `mc=0.20`, 886 chunks) | 0.1426 | 0.8197 | 0.2430 | 6,184 |
| Hybrid + MiniCheck, no BGE cutoff (`bge=null`, `mc=0.20`, 1,221 chunks) | 0.3104 | 0.6673 | 0.4237 | 2,313 |
| **Hybrid + MiniCheck, tuned (`bge=null`, `mc=0.06`, 1,221 chunks)** | **0.4595** | **0.4898** | **0.4741** | **1,147** |

Disabling the BGE cutoff and tuning MiniCheck on the full dev run nearly doubled F1
compared to the earlier `0.71` + `0.20` run (**0.2430 → 0.4741**) and raised precision
from **0.1426** to **0.4595**, bringing predicted unsupported sentences (**1,147**) close
to the gold count (**1,076**).

### Offline BGE threshold sweep (`minicheck_threshold = 0.20`, 1,221 chunks)

| BGE threshold | Total misses | Supported misses | Unsupported misses | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| `null` (disabled) | 0 | 0 | 0 | 0.3104 | 0.6673 | **0.4237** |
| 0.30 | 1 | 1 | 0 | 0.3104 | 0.6673 | 0.4237 |
| 0.40 | 46 | 46 | 0 | 0.3090 | 0.6673 | 0.4224 |
| 0.50 | 305 | 289 | 16 | 0.2974 | 0.6701 | 0.4120 |
| 0.60 | 1,309 | 1,194 | 115 | 0.2399 | 0.6868 | 0.3555 |
| 0.71 | 4,757 | 4,249 | 508 | 0.1491 | 0.8048 | 0.2515 |
| 0.80 | 9,195 | 8,311 | 884 | 0.1045 | 0.9331 | 0.1880 |
| 0.90 | 12,387 | 11,324 | 1,063 | 0.0861 | 0.9935 | 0.1584 |
| 0.95 | 12,696 | 11,621 | 1,075 | 0.0847 | 0.9991 | 0.1561 |

Even on the exact same `1,221` chunks with MiniCheck held at `0.20`, the `0.71` cutoff
dropped **4,757** sentences (**4,249** gold-supported vs. **508** gold-unsupported) and
cut F1 by **0.1722** absolute (**0.4237 → 0.2515**).

### Joint threshold and blend check (offline on no-threshold dev scores)

| Method | Precision | Recall | F1 | Predicted | Threshold(s) |
|---|---:|---:|---:|---:|---|
| BGE similarity only | 0.1011 | 0.6524 | 0.1750 | 6,947 | `bge_t = 0.755` |
| MiniCheck only (`bge=null`) | 0.4595 | 0.4898 | **0.4741** | 1,147 | `mc_t = 0.06` |
| Joint 2D OR grid search | 0.4595 | 0.4898 | **0.4741** | 1,147 | `bge_t = None`, `mc_t = 0.06` |
| 5-fold GroupKFold logistic blend | 0.4446 | 0.5186 | 0.4788 | 1,255 | `prob_t = 0.815` |

- Any BGE cutoff from `0.00` to `0.25` matches `null` (`0` misses). Starting at `0.30`,
  the cutoff only drops supported sentences before catching unsupported ones.
- A smooth 2-feature logistic blend on `(support_score, max_semantic_similarity)`
  grouped by `source_id` gained only **+0.0047** F1 over MiniCheck alone (**0.4788** vs
  **0.4741**). Disabling the BGE cutoff and keeping a single MiniCheck threshold of
  `0.06` is simpler and nearly matches the blend.

## Note on chunk count

The earlier `results/minicheck_retrieval_dev_full.json` run (`0.71` / `0.20`) was produced
with **886** chunks (200-word chunking). The no-threshold run and offline BGE sweep used
**1,221** chunks (150-word chunking). The offline sweep table above compares all BGE
thresholds on the exact same `1,221`-chunk run.

## Next step

Thresholds are now frozen in `configs/default.yaml`:
- `retrieval.similarity_threshold: null`
- `models.minicheck.support_threshold: 0.06`

Run the held-out test split **once** without retuning on test:

```bash
python eval/run_minicheck.py --split test --output results/minicheck_retrieval_test_full.json --scores-output data/processed/minicheck_retrieval_test_full_scores.jsonl
```
