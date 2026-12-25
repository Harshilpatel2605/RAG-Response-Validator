# RAG Response Validator

Checks every sentence in a RAG response against an uploaded PDF or UTF-8 `.txt`
document. Each sentence is marked **Supported** or **Needs review** with a
MiniCheck score (`0–1`) and the matching source passages highlighted side by
side.

The validator searches the full document again for each answer sentence, so it
checks answers independently of the model that generated them.

---

## 1. Setup

### 1.1 Python
- Python **3.10+** (tested on **3.12**).

### 1.2 Install dependencies
Run from the repository root:

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install PyTorch
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 3. Install dependencies
pip install -r requirements.txt
```

### 1.3 Pre-download models
Pre-download the local models for offline use:

| Model | Hugging Face repo | Purpose |
|---|---|---|
| **MiniCheck-Flan-T5-Large** | `lytang/MiniCheck-Flan-T5-Large` | Sentence support scoring (`./ckpts`) |
| **BAAI/bge-small-en-v1.5** | `BAAI/bge-small-en-v1.5` | Semantic retrieval embeddings |
| **ms-marco-MiniLM-L-6-v2** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Stage-2 cross-encoder reranking |

```powershell
.\.venv\Scripts\python.exe -c "from minicheck.minicheck import MiniCheck; MiniCheck(model_name='flan-t5-large', cache_dir='./ckpts')"

.\.venv\Scripts\python.exe -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"
```

### 1.4 Download the evaluation dataset (RAGTruth)
Used only for evaluation and threshold tuning, not by the running app:

```bash
git clone https://github.com/ParticleMedia/RAGTruth.git data/raw/RAGTruth
```

Prepare the sentence-level splits and run the BGE similarity baseline:

```powershell
.\.venv\Scripts\python.exe data\prepare.py --seed 42 --dev-fraction 0.2
.\.venv\Scripts\python.exe eval\run_baseline.py
```

Outputs are written to `data/processed/` and `results/v1_similarity_dev.json`.

### 1.5 Run evaluation on Google Colab (T4 GPU)
Open [notebooks/colab_eval.ipynb](notebooks/colab_eval.ipynb) in Google Colab
and select a **T4 GPU** runtime (`Runtime → Change runtime type → T4 GPU`).

The notebook:
- Clones the repository and the RAGTruth dataset.
- Installs dependencies and verifies CUDA PyTorch is active on the T4 GPU.
- Prepares the `train`, `dev`, `test`, and `evidence` splits under `data/processed/`.
- Downloads all 3 local models (`MiniCheck-Flan-T5-Large`, `BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2`).
- Runs full `dev` evaluation with and without the Stage-2 reranker.
- Runs the held-out `test` split once using the frozen values in `configs/default.yaml`.
- Prints a summary table and downloads the output files.

For the BGE similarity cutoff check (no GPU needed), run
[notebooks/bge_threshold_analysis.ipynb](notebooks/bge_threshold_analysis.ipynb)
after generating `data/processed/minicheck_rerank_dev_scores.jsonl`.

Results are written to:
- **Summary metrics:** `results/minicheck_rerank_dev.json`, `results/minicheck_no_rerank_dev.json`, `results/bge_similarity_threshold_comparison_dev.json`, and `results/minicheck_retrieval_test_full.json`.
- **Per-sentence scores:** `data/processed/minicheck_rerank_dev_scores.jsonl`, `data/processed/minicheck_no_rerank_dev_scores.jsonl`, and `data/processed/minicheck_retrieval_test_full_scores.jsonl`.

Evaluation findings:
- [findings/evaluation-results.md](findings/evaluation-results.md) — final results (`dev` F1: `0.1718` baseline → `0.4850`; held-out `test` F1: `0.4414`).
- [findings/bge-threshold-analysis.md](findings/bge-threshold-analysis.md) — BGE similarity cutoff analysis.
- [findings/baseline-similarity.md](findings/baseline-similarity.md) — standalone BGE baseline setup and score.

### 1.6 Set the Gemini API key
Needed only for **Ask a question** mode. Create a key in
[Google AI Studio](https://aistudio.google.com/apikey) and add it to `.env` in
the project root:

```text
GEMINI_API_KEY=your_api_key
```

### 1.7 Run the local app
Activate `.venv` and start the server from the repository root:

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn src.api:app --reload
```

- Open <http://127.0.0.1:8000>.
- Upload a text-based PDF or UTF-8 `.txt` file (scanned/image-only PDFs are not supported).
- Text extraction shows immediately while the in-memory index builds in the background.
- Choose **Ask a question** to retrieve passages, draft an answer with Gemini, and validate each sentence.
- Choose **Validate an answer** to check an existing answer locally without calling Gemini.
- Hover a sentence in the answer to highlight its matching passage; click a sentence to pin it and step through the 3 retrieved chunks.
- Up to 10 document indexes stay in server memory for 30 minutes; nothing is saved to disk or a database.
- Local models (`BGE`, `ms-marco-MiniLM-L-6-v2`, `MiniCheck`) load sequentially on startup; without `GEMINI_API_KEY`, **Validate an answer** still works.
- Console logs print `[rrv]` stage timings and counts only (no document text, prompts, or keys).

---

## 2. How it works

1. **Chunk** the document into ~150-word chunks (40-word overlap), breaking cleanly at blank lines and keeping exact source character offsets.
2. **Split** the answer into sentences.
3. **Retrieve** the top 12 candidates per query with hybrid BM25 + BGE search (RRF `k = 60`, BGE similarity cutoff disabled).
4. **Rerank** those 12 candidates locally with `cross-encoder/ms-marco-MiniLM-L-6-v2` and keep the top 3 passages.
5. **Score** each sentence against its top 3 passages using `MiniCheck-Flan-T5-Large` (`0–1` score).
6. **Classify** sentences scoring `>= 0.06` as **Supported** and sentences below `0.06` (or with no retrieved passage) as **Needs review**.

All defaults live in [configs/default.yaml](configs/default.yaml).
