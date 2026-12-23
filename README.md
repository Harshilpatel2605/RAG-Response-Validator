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

### 1.5 Run evaluation on Google Colab (GPU)
Select a GPU runtime and run these cells in order.

**Cell 1 — clone the repository and dataset:**

```python
!git clone -b main https://github.com/Harshilpatel2605/RAG-Response-Validator.git /content/RAG-Response-Validator
%cd /content/RAG-Response-Validator
!mkdir -p data/raw
!git clone https://github.com/ParticleMedia/RAGTruth.git data/raw/RAGTruth
```

If already cloned, run `!git pull` inside `/content/RAG-Response-Validator`.

**Cell 2 — install dependencies and check GPU:**

```python
%cd /content/RAG-Response-Validator
!pip install -r requirements.txt
import torch
assert torch.cuda.is_available(), "Select a GPU runtime."
print(torch.cuda.get_device_name(0))
```

**Cell 3 — prepare splits and download models:**

```python
%cd /content/RAG-Response-Validator
!python data/prepare.py --raw-dir data/raw/RAGTruth/dataset --output-dir data/processed --seed 42 --dev-fraction 0.2
from huggingface_hub import snapshot_download
snapshot_download(repo_id="lytang/MiniCheck-Flan-T5-Large", cache_dir="./ckpts")
snapshot_download(repo_id="BAAI/bge-small-en-v1.5")
snapshot_download(repo_id="cross-encoder/ms-marco-MiniLM-L-6-v2")
```

**Cell 4 — evaluate on dev (with and without reranker):**

```python
%cd /content/RAG-Response-Validator
!python eval/run_minicheck.py --output results/minicheck_rerank_dev.json --scores-output data/processed/minicheck_rerank_dev_scores.jsonl
!python eval/run_minicheck.py --disable-reranker --output results/minicheck_no_rerank_dev.json --scores-output data/processed/minicheck_no_rerank_dev_scores.jsonl
```

**Cell 5 — evaluate once on the held-out test split (after freezing `configs/default.yaml`):**

```python
%cd /content/RAG-Response-Validator
!python eval/run_minicheck.py --split test --output results/minicheck_retrieval_test_full.json --scores-output data/processed/minicheck_retrieval_test_full_scores.jsonl
```

Current dev findings are in [findings/m3-minicheck-retrieval.md](findings/m3-minicheck-retrieval.md).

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
