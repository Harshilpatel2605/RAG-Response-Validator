# RAG Response Validator (Version 1)

A **sentence-level support checker** for retrieval-augmented generation (RAG).
Given a source document, a question and an answer, it splits the answer into
sentences, retrieves the evidence passage for each sentence, and marks every
sentence **supported** (green) or **unsupported** (red), highlighting the exact
backing passage.

The validator is deliberately independent of any generator: it re-searches the
whole uploaded document for each sentence, so it does not share the answer
model's blind spots.

> Data preparation, the sentence splitter, the embedding-similarity baseline, and
> the first document-upload flow are in place. The full answer-validation
> pipeline is being added milestone by milestone.

---

## 1. Prerequisites (do these first)

### 1.1 Python
- Python **3.10+** (this project is set up with **3.12**).
- A virtual environment (`.venv/`) is created for you during setup.

### 1.2 Install dependencies
From the repository root:

```bash
# 1. Create + activate the venv (already created during setup)
#    Windows PowerShell:
.venv\Scripts\Activate.ps1
#    macOS/Linux:
# source .venv/bin/activate

# 2. Install PyTorch (CPU build for local dev; GPU build for full eval)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 3. Install the rest
pip install -r requirements.txt
```

### 1.3 Download the models
All models load from the Hugging Face Hub on first use and are cached locally.
You can pre-download them now so later runs are offline and fast.

| Model | HF repo | Used for | Licence |
|-------|---------|----------|---------|
| **MiniCheck-Flan-T5-Large** | `lytang/MiniCheck-Flan-T5-Large` | Support/entailment signal (primary) | Apache-2.0 (code), weights on HF |
| **BAAI/bge-small-en-v1.5** | `BAAI/bge-small-en-v1.5` | Dense embeddings for retrieval | MIT |

Weights are cached to `./ckpts` (MiniCheck) and the HF cache (embeddings).

**Pre-download now (recommended):**

```bash
# MiniCheck weights -> ./ckpts
.venv\Scripts\python.exe -c "from minicheck.minicheck import MiniCheck; MiniCheck(model_name='flan-t5-large', cache_dir='./ckpts')"

# Embedding model -> HF cache
.venv\Scripts\python.exe -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"
```

### 1.4 Download the dataset (RAGTruth)
Used only for evaluation and threshold tuning, never in the running app.

```bash
# Windows (Git Bash) or macOS/Linux:
bash data/download_ragtruth.sh
# or directly:
git clone https://github.com/ParticleMedia/RAGTruth.git data/raw/RAGTruth
```

Prepare sentence-level evaluation data and run the V1 embedding-similarity
baseline on the development split:

```powershell
.\.venv\Scripts\python.exe data\prepare.py --seed 42 --dev-fraction 0.2
.\.venv\Scripts\python.exe eval\run_baseline.py
```

The preparation step keeps good-quality QA and Summary responses, converts
annotated character spans into sentence labels, and creates a dev split by
`source_id` from the official training data. The official test split is kept
separate. It writes `train.jsonl`, `dev.jsonl`, `test.jsonl`, and a deduplicated
`evidence.jsonl` under `data/processed/`. The baseline sweeps cosine-similarity
thresholds on dev only and writes its F1, precision, recall, and chosen threshold
to `results/v1_similarity_dev.json`.

### 1.5 Run MiniCheck with hybrid retrieval
The evaluation logic stays in the Python scripts; Colab only runs them. First,
commit and push the updated evaluator to the `dev` branch from your local
repository. Colab cannot see local, unpushed changes.

In Colab, select a GPU runtime, then run these cells in order.

**Cell 1 — clone the updated project and RAGTruth:**

```python
!git clone -b dev https://github.com/Harshilpatel2605/RAG-Response-Validator.git /content/RAG-Response-Validator
%cd /content/RAG-Response-Validator
!mkdir -p data/raw
!git clone https://github.com/ParticleMedia/RAGTruth.git data/raw/RAGTruth
```

If the project is already cloned in the current Colab runtime, skip the first
clone command and run `!git pull origin dev` from `/content/RAG-Response-Validator`.

**Cell 2 — install dependencies and confirm the GPU:**

```python
!pip install -r requirements.txt
import torch
assert torch.cuda.is_available(), "Select a GPU runtime before continuing."
print(torch.cuda.get_device_name(0))
```

**Cell 3 — prepare the evaluation split and download both model checkpoints:**

```python
!python data/prepare.py --seed 42 --dev-fraction 0.2
from huggingface_hub import snapshot_download
snapshot_download(repo_id="lytang/MiniCheck-Flan-T5-Large", cache_dir="./ckpts")
snapshot_download(repo_id="BAAI/bge-small-en-v1.5")
```

**Cell 4 — run a small smoke test, then the complete dev evaluation:**

```python
!python eval/run_minicheck.py --retrieval-mode hybrid --top-k 3 --max-examples 32
!python eval/run_minicheck.py --retrieval-mode hybrid --top-k 3
```

The evaluator uses the configured hybrid BM25+BGE retrieval, applies the BGE
similarity gate, and scores the retrieved top-3 chunks with MiniCheck. It reports
metrics at the temporary MiniCheck threshold (`0.5`) and tunes a separate
MiniCheck threshold on the full dev split. The full run writes a summary JSON
and per-sentence score JSONL. Download both before the Colab runtime ends:

```python
from google.colab import files
files.download("results/minicheck_retrieval_dev_full.json")
files.download("data/processed/minicheck_retrieval_dev_full_scores.jsonl")
```

### 1.6 Configure the Gemini API key (question mode)
Create a free-tier Gemini API key in
[Google AI Studio](https://aistudio.google.com/apikey), then put it in `.env`:

```bash
copy .env.example .env      # then edit GEMINI_API_KEY in .env
```

Question mode sends the question and retrieved document excerpts to Gemini to
draft an answer. The sentence-level validation uses the local BGE and MiniCheck
models. Keep the key in the server-side `.env` file and never put it in frontend
code. **`.env` is git-ignored.**

### 1.7 Run the local validator
Start the local FastAPI app from the repository root:

```powershell
.venv\Scripts\python.exe -m uvicorn rrv.api:app --app-dir src --reload
```

Open <http://127.0.0.1:8000> and upload a text-based PDF or UTF-8 `.txt` file.
The source document stays in the left panel. On the right, choose **Ask a
question** to retrieve relevant passages, generate a Gemini answer, and check
its sentences, or choose **Check an answer** to validate text you provide.
Scanned/image-only PDFs are not supported because OCR has not been added.

The upload endpoint extracts text and returns it with the filename and basic
counts. `/api/ask` retrieves evidence for the question, calls Gemini with those
excerpts, and validates the generated answer. `/api/validate` checks an answer
you provide. Both return sentence verdicts, MiniCheck scores, and evidence. The
local BGE and MiniCheck models are loaded on first use and reused. The current
MiniCheck threshold is temporary (`0.5`). Neither the uploaded file nor
extracted text is saved to disk or a database; the browser holds it in page
memory until refreshed.

---

## 2. Repository structure

```
rag-response-validator/
  README.md
  requirements.txt          # pinned versions
  .env.example              # GEMINI_API_KEY
  .gitignore                # .env, data/raw, ckpts, cache
  configs/default.yaml      # chunk size, top_k, thresholds, model names
  data/
    download_ragtruth.sh    # git clone of RAGTruth into data/raw
    prepare.py              # filter, split, convert labels -> data/processed/*.jsonl
  src/rrv/
    chunk.py  split.py  retrieve.py  validate.py  generate.py  schemas.py
    signals/  similarity.py  minicheck_signal.py  numbers.py
    api.py
  eval/
    run_eval.py  sweep_threshold.py  metrics.py  make_ablation.py
  ui/index.html
  notebooks/colab_eval.ipynb
  tests/
  results/                  # committed: final json + ablation.md
```

---

## 3. How it works (version 1)

Question mode first retrieves passages relevant to the question, drafts an
answer with Gemini using only those passages, then applies the following checks.
The manual-check mode starts directly with the supplied answer.

Per answer sentence:
1. **Chunk** the document (~200 words, ~40 overlap, sentence-aligned).
2. **Split** the answer into sentences (handles numbered/bulleted lists).
3. **Retrieve** evidence: hybrid search (dense `bge-small` + BM25, fused by RRF), top-k chunks.
4. **Score** support with MiniCheck (probability of "supported").
5. **Number check**: any number in the sentence missing from the evidence forces unsupported.
6. **Decide**: `unsupported = support_score < threshold` (threshold tuned on dev).

The retrieval implementation is in `src/rrv/retrieve.py`. It supports no
retrieval, BM25, dense BGE similarity, and hybrid BM25+dense ranking. Hybrid mode
uses reciprocal-rank fusion. In dense and hybrid modes, the configured BGE
similarity threshold is a separate gate: if no chunk reaches it, no evidence is
returned. MiniCheck uses its own support threshold. The dev evaluator now uses
this retrieval flow and tunes MiniCheck's threshold against the resulting
scores. The UI uses the same retrieval implementation for question answering
and sentence-level validation.

Evaluation is on **RAGTruth** (QA + summarization, good-quality responses),
positive class = *unsupported*, headline metric = **F1**.

---

## 4. Milestones

| # | Milestone | Done when |
|---|-----------|-----------|
| M0 | Setup | Repo created, env installs, tests run, RAGTruth cloned |
| M1 | Data + baseline | Implemented: prepared splits, sentence-offset tests, and dev-only V1 similarity F1 |
| M2 | MiniCheck | V2 runs on dev sample then full dev |
| M3 | Retrieval | Hybrid retrieval, V3/V5–V7, threshold sweep |
| M4 | Number check | V4 runs, false alarms measured |
| M5 | Final eval | Thresholds frozen, all variants on test, ablation.md |
| M6 | App | API + Gemini question answering + sentence validation UI (implemented; real-model/API smoke test pending) |
| M7 | Packaging | README, tests green, secrets check |

---

## 5. Notes / open items
- Gemini model is configured in `configs/default.yaml`; API key comes from `.env`.
- Licences of RAGTruth (MIT) and each model rechecked before publishing.
- Full evaluation runs on a GPU (Colab connected from VS Code); local dev on CPU with small samples.
