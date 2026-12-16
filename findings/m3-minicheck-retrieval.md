# M3: MiniCheck with hybrid top-3 retrieval

## Evaluation setup

- Split: full RAGTruth dev split (seed 42)
- Sentences: **12,710** across **327** evidence documents
- Retrieval: hybrid BM25 + BGE, top-k **3**, RRF k **60**
- BGE model: `BAAI/bge-small-en-v1.5`
- BGE similarity threshold: **0.71**
- MiniCheck model: `lytang/MiniCheck-Flan-T5-Large`
- Gold unsupported sentences: **1,076**
- Evidence chunks across the documents: **886**

The summary is saved as `results/minicheck_retrieval_dev_full.json`; the raw
per-sentence scores are in
`data/processed/minicheck_retrieval_dev_full_scores.jsonl`.

## Results

| MiniCheck threshold | Precision (unsupported) | Recall (unsupported) | F1 (unsupported) | Predicted unsupported |
|---:|---:|---:|---:|---:|
| 0.50 (configured during this run) | 0.1397 | 0.8532 | 0.2401 | 6,571 |
| 0.20 (dev-tuned) | 0.1426 | 0.8197 | 0.2430 | 6,184 |

Tuning the MiniCheck threshold from 0.50 to 0.20 improved F1 by only **0.0029**
absolute. Precision remains low while recall is high. The hybrid MiniCheck
result is above the M1 BGE-only baseline F1 of **0.1718**, but this dev result
is not ready to freeze for final evaluation.

## Retrieval misses

Retrieval returned no chunks for **5,174 / 12,710** sentences (**40.7%**).
Among these misses, **4,637** were gold-supported and **537** were
gold-unsupported. Since no-evidence sentences receive a support score of zero,
the current decision rule marks the 4,637 supported misses as unsupported at
both evaluated MiniCheck thresholds.

This indicates the BGE similarity threshold is a more significant issue than
the small MiniCheck-threshold difference. The 0.71 threshold was tuned for the earlier
similarity baseline and should not be treated as final for hybrid retrieval.

## Recommended next steps

1. Run MiniCheck once on dev with `--disable-similarity-threshold`, then use
   `eval/compare_similarity_thresholds.py` to compare BGE thresholds offline.
   Hold hybrid retrieval, top-k 3, RRF k 60, and MiniCheck threshold fixed;
   compare no-evidence rate and unsupported precision, recall, and F1. The
   comparison counts
   gold-supported and gold-unsupported retrieval misses separately.
2. Select the BGE similarity threshold and MiniCheck threshold using dev only,
   then freeze them in config. The app and evaluators currently retain the
   baseline BGE similarity threshold of
   0.71 until this output is reviewed.
3. M4's number check is implemented and measured; see
   [the M4 findings](m4-number-check.md). Keep strict mode disabled by default.
4. Run `eval/run_minicheck.py --split test` and
   `eval/evaluate_number_check.py --split test` once after thresholds are
   frozen. The test runner reports configured-threshold metrics and does not
   tune on test.

The config now uses MiniCheck threshold **0.20**, tuned on dev. The BGE
similarity threshold remains **0.71** pending the dev comparison.
