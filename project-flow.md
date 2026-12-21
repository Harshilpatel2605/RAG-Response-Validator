# RAG Response Validator: app flow

This document describes the interactive app's flow from document upload
through Gemini answer generation and sentence-level validation.

## 1. Upload and index the document

1. The app extracts text from the uploaded PDF or text file and returns the
   extracted text and a temporary document ID.
2. In the background, it splits the text into approximately 150-word chunks
   with 40 words of overlap.
3. It builds a search index for those chunks: BM25 token data and BGE chunk
   embeddings. The document text and index stay in the server's in-memory
   cache; they are not saved to disk or a database.

## 2. Retrieve evidence for the question

1. `/api/ask` checks the question and waits for the document index and required
   models to be ready.
2. The app searches for passages relevant to the question using BM25 lexical
   matching and BGE semantic similarity. Hybrid mode combines their rankings
   with reciprocal rank fusion and returns up to three passages for Gemini.
3. If the best semantic similarity is below the configured threshold, hybrid
   retrieval keeps only passages with a positive BM25 match. If no passages
   remain, the app does not send the question to Gemini.

## 3. Generate an answer with Gemini

1. The question and retrieved passages are sent to Gemini as numbered evidence.
2. The prompt asks Gemini to use only that evidence, synthesize broad topic
   requests into a concise overview, combine related requirements without
   repeating them, preserve qualifiers and normative terms such as "shall,"
   "should," and "may," and avoid implying that partial passages represent the
   entire document.
3. Gemini returns the answer. The app rejects an empty response and reports an
   error if generation stopped at the configured output-token limit.

## 4. Validate the answer sentence by sentence

1. The app splits the answer into sentences.
2. Each sentence is searched against the same document index. The sentence
   embeddings are generated in a batch; BM25 and BGE hybrid rankings select
   the top three evidence chunks for each sentence.
3. The selected chunks are joined into evidence text for that sentence.
   MiniCheck receives a **claim-evidence text pair**: the answer sentence as
   the claim and the retrieved passages as the document. It does **not** receive
   the BGE embeddings; those are used by retrieval to find the passages. The
   document's existing chunk embeddings are reused rather than rebuilt for each
   answer sentence.
4. MiniCheck returns a support score from 0 to 1. A sentence is marked
   supported when it has retrieved evidence and meets the configured MiniCheck
   threshold (`0.20` by default).
5. The API returns each sentence's verdict, support score, reason, and evidence
   passages to the UI.

The MiniCheck threshold was dev-tuned with top-3 retrieval, matching the
sentence-level evidence limit. Question-answer retrieval uses up to three
passages. The retrieval implementation is in `src/retrieve.py`; sentence
splitting and validation are in `src/split.py` and `src/validate.py`.
Each evidence passage includes its exact source character offsets. Clicking an
answer sentence pins its evidence; the source panel navigates through the
available matches one at a time (for example, `1/3`, `2/3`, `3/3`) instead of
guessing passage locations from repeated text.
Ask mode shows each generated answer statement with its MiniCheck verdict and
support score, without an overall review summary. The standalone
answer-validation workflow retains its sentence verdicts and evidence.
