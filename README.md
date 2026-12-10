# RAG Response Validator (Version 1)

A **sentence-level support checker** for retrieval-augmented generation (RAG).
Given a source document, a question and an answer, it splits the answer into
sentences, retrieves the evidence passage for each sentence, and marks every
sentence **supported** (green) or **unsupported** (red), highlighting the exact
backing passage.

The validator is deliberately independent of any generator: it re-searches the
whole uploaded document for each sentence, so it does not share the answer
model's blind spots.

> This repository is currently at the **setup / prerequisites** stage. The core
> logic (`src/rrv/*`, `eval/*`, `ui/*`) is implemented in later milestones.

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

Then process it (implemented in milestone M1):

```bash
.venv\Scripts\python.exe data/prepare.py
```

### 1.5 Configure the Qwen API key (app only)
The answer generator calls a Qwen model through an OpenAI-compatible endpoint.
The validator itself never needs this.

```bash
copy .env.example .env      # then edit .env with your real key
```

Set `QWEN_API_KEY`, `QWEN_BASE_URL`, `QWEN_MODEL`. **`.env` is git-ignored.**

---

## 2. Repository structure

```
rag-response-validator/
  README.md
  requirements.txt          # pinned versions
  .env.example              # QWEN_API_KEY, QWEN_BASE_URL, QWEN_MODEL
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

Per answer sentence:
1. **Chunk** the document (~200 words, ~40 overlap, sentence-aligned).
2. **Split** the answer into sentences (handles numbered/bulleted lists).
3. **Retrieve** evidence: hybrid search (dense `bge-small` + BM25, fused by RRF), top-k chunks.
4. **Score** support with MiniCheck (probability of "supported").
5. **Number check**: any number in the sentence missing from the evidence forces unsupported.
6. **Decide**: `unsupported = support_score < threshold` (threshold tuned on dev).

Evaluation is on **RAGTruth** (QA + summarization, good-quality responses),
positive class = *unsupported*, headline metric = **F1**.

---

## 4. Milestones

| # | Milestone | Done when |
|---|-----------|-----------|
| M0 | Setup | Repo created, env installs, tests run, RAGTruth cloned |
| M1 | Data + baseline | `prepare.py` writes splits, splitter tests pass, V1 F1 on dev |
| M2 | MiniCheck | V2 runs on dev sample then full dev |
| M3 | Retrieval | Hybrid retrieval, V3/V5–V7, threshold sweep |
| M4 | Number check | V4 runs, false alarms measured |
| M5 | Final eval | Thresholds frozen, all variants on test, ablation.md |
| M6 | App | API + Qwen generation + single-page UI |
| M7 | Packaging | README, tests green, secrets check |

---

## 5. Notes / open items
- Exact Qwen model ID + base URL: confirm in your provider dashboard.
- Licences of RAGTruth (MIT) and each model rechecked before publishing.
- Full evaluation runs on a GPU (Colab connected from VS Code); local dev on CPU with small samples.
