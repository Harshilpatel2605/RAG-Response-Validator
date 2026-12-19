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
| **BAAI/bge-small-en-v1.5** | `BAAI/bge-small-en-v1.5` | Semantic retrieval embeddings | MIT |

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
`evidence.jsonl` under `data/processed/`. The baseline compares cosine-similarity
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
%cd /content/RAG-Response-Validator
!pip install -r requirements.txt
import torch
assert torch.cuda.is_available(), "Select a GPU runtime before continuing."
print(torch.cuda.get_device_name(0))
```

**Cell 3 — prepare the evaluation split and download both model checkpoints:**

```python
%cd /content/RAG-Response-Validator
!python data/prepare.py --raw-dir data/raw/RAGTruth/dataset --output-dir data/processed --seed 42 --dev-fraction 0.2
from pathlib import Path
required_files = [
    Path("data/processed/dev.jsonl"),
    Path("data/processed/evidence.jsonl"),
]
missing_files = [str(path) for path in required_files if not path.is_file()]
if missing_files:
    raise FileNotFoundError(f"Data preparation did not create: {missing_files}")
print("Prepared dev and evidence files are ready.")

from huggingface_hub import snapshot_download
snapshot_download(repo_id="lytang/MiniCheck-Flan-T5-Large", cache_dir="./ckpts")
snapshot_download(repo_id="BAAI/bge-small-en-v1.5")
```

**Cell 4 — run MiniCheck without a BGE similarity threshold, then compare thresholds offline:**

Run this only after Cell 3 reports that the prepared files are ready.

```python
%cd /content/RAG-Response-Validator
!python eval/run_minicheck.py --retrieval-mode hybrid --top-k 3 --disable-similarity-threshold --max-examples 32 --output results/minicheck_no_threshold_smoke.json --scores-output data/processed/minicheck_no_threshold_smoke_scores.jsonl
!python eval/run_minicheck.py --retrieval-mode hybrid --top-k 3 --disable-similarity-threshold --output results/minicheck_retrieval_dev_no_threshold.json --scores-output data/processed/minicheck_retrieval_dev_no_threshold_scores.jsonl
!python eval/compare_similarity_thresholds.py
```

The run without a threshold scores the same hybrid top-3 evidence for every dev
sentence once and records each sentence's maximum BGE similarity. The comparison
applies candidate thresholds to those saved scores without repeating BGE or
MiniCheck inference. It reports unsupported F1, precision and recall, plus
retrieval misses split by gold label. MiniCheck's threshold is held at the dev-tuned
`0.20`; the BGE threshold remains a candidate until this comparison is
reviewed. Download the full comparison output and scores from the no-threshold
run before the Colab runtime ends:

```python
%cd /content/RAG-Response-Validator
from google.colab import files
files.download("results/bge_similarity_threshold_comparison_dev.json")
files.download("results/minicheck_retrieval_dev_no_threshold.json")
files.download("data/processed/minicheck_retrieval_dev_no_threshold_scores.jsonl")
```

After reviewing the comparison, set the selected BGE threshold in
`configs/default.yaml`, then rerun the full dev evaluation with that threshold
to tune MiniCheck:

```python
%cd /content/RAG-Response-Validator
!python eval/run_minicheck.py --retrieval-mode hybrid --top-k 3
```

Update `models.minicheck.support_threshold` in the config to the dev-tuned value
reported by this run. This freezes both thresholds before test evaluation.
Then run the held-out test once; this command reports metrics at the configured
threshold and does **not** tune on test:

```python
%cd /content/RAG-Response-Validator
!python eval/run_minicheck.py --split test --output results/minicheck_retrieval_test_full.json --scores-output data/processed/minicheck_retrieval_test_full_scores.jsonl
```

Save and report the resulting metrics without changing thresholds based on
test performance.

The standalone number-check experiment can compare an optional numeric signal
against saved baseline scores without loading either model. It is not part of
the interactive app's validation flow:

```python
%cd /content/RAG-Response-Validator
!python eval/evaluate_number_check.py
```

The report is written to `results/minicheck_number_check_dev.json`.

### Calibrate the BGE similarity threshold

The BGE threshold is a cosine-similarity cutoff, not a probability. Use the
labeled dev split to compare candidate cutoffs; do not lower `0.71` by
intuition. The full-dev run without a BGE similarity threshold followed by the
offline comparison avoids rerunning MiniCheck for each candidate. Keep the held-out test split
untouched until the threshold is selected and frozen. RAGTruth dev is suitable
for this task-specific tuning; use data from other domains later to check
whether the selected threshold generalizes.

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
After activating `.venv` and installing the project with `pip install -e .`,
start the app from the repository root:

```powershell
uvicorn rrv.api:app --reload
```

Open <http://127.0.0.1:8000> and upload a text-based PDF or UTF-8 `.txt` file.
The source document stays in the left panel. On the right, choose **Ask a
question** to retrieve relevant passages, generate a Gemini answer, and check
its sentences, or choose **Check an answer** to validate text you provide.
Scanned/image-only PDFs are not supported because OCR has not been added.

The upload endpoint extracts and returns text, basic counts, and a temporary
document ID immediately. It then builds the document chunks and embeddings in
the background; the source text is shown while indexing continues. The UI
enables Ask and Validate once indexing is ready, and requests using the API
directly wait for the index if necessary. `/api/ask` uses the ID to retrieve
evidence for the question, calls Gemini with those excerpts, and validates the
generated answer. `/api/validate` uses the same index to check an answer you
provide. Both return sentence verdicts, MiniCheck scores, and evidence. The
server keeps at most 10 document indexes in memory for up to 30 minutes;
expired indexes are periodically removed, and restarting the app clears them.
No uploaded file, extracted text, or index is written to disk or a database.
The browser also keeps the extracted text locally for display until the page is
refreshed. At startup, the Gemini client and local validation models begin
loading concurrently in the background, so the UI is available immediately.
Document indexing proceeds after local models finish loading.
The BGE and MiniCheck models load sequentially to limit peak memory use. If
Gemini is not configured, the app still starts for local answer validation;
question requests report the configuration problem. Answer-sentence evidence
retrieval batches the sentence embeddings into one model call. The interactive
retrieval defaults use 150-word chunks (40-word overlap) and up to three
passages. The MiniCheck threshold (`0.20`) was dev-tuned with top-3 retrieval;
re-evaluate it with the current settings before treating verdict scores as
calibrated.

Gemini is prompted to keep answer sentences atomic, preserve the source's
qualifiers and normative wording, and avoid treating partial retrieved passages
as a complete document summary. A prompt cannot compensate for missing
evidence: broad summary questions may need section-aware or whole-document
retrieval.

On low-memory systems, MiniCheck may offload model weights to `ckpts/offload`;
allow disk space there and expect CPU inference to be slower.

The browser shows an indeterminate progress bar while upload, answer generation,
or validation is running. During question and validation requests, the small
label below the bar updates with the current backend stage. Progress is checked
once per second; successful progress-poll requests are omitted from Uvicorn's
access log, while failures and normal API requests remain visible. The app does
not estimate a percentage. The Uvicorn console prints concise `[rrv]` stage
logs for extraction, model loading, retrieval, Gemini generation, MiniCheck
scoring, and final verdict counts. Per-stage elapsed times include the Gemini
generation call, so its latency is visible separately from local retrieval and
validation. These logs include timings and counts, not document text, questions,
answers, or API keys.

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
  src/                       # mapped to the import package "rrv"
    api.py  chunk.py  split.py  retrieve.py  validate.py  generate.py
    signals/                  # MiniCheck and number-check helpers
    api.py
  eval/
    run_eval.py  compare_similarity_thresholds.py  metrics.py  make_ablation.py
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
3. **Retrieve** evidence: hybrid search (semantic BGE + BM25, fused by RRF), top-k chunks.
4. **Score** support with MiniCheck (probability of "supported").
5. **Decide**: no evidence or a support score below the configured threshold is unsupported.

The retrieval implementation is in `src/retrieve.py`. It supports no
retrieval, BM25, semantic BGE similarity, and hybrid BM25+semantic ranking. Hybrid mode
uses reciprocal-rank fusion. In semantic and hybrid modes, the configured BGE
similarity threshold is a cutoff: if no chunk reaches it, no evidence is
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
| M3 | Retrieval | Full-dev hybrid top-3 run complete; offline BGE similarity-threshold comparison is ready to run (see [M3 findings](findings/m3-minicheck-retrieval.md)) |
| M4 | Number check | Offline experiment measured on dev; not used by the interactive app |
| M5 | Final eval | Test runner is ready; execute only after dev thresholds are selected and frozen |
| M6 | App | API + Gemini question answering + sentence validation UI (implemented; real-model/API smoke test pending) |
| M7 | Packaging | README, tests green, secrets check |

---

## 5. Notes / open items
- Gemini model is configured in `configs/default.yaml`; API key comes from `.env`.
- Licences of RAGTruth (MIT) and each model rechecked before publishing.
- Full evaluation runs on a GPU (Colab connected from VS Code); local dev on CPU with small samples.
