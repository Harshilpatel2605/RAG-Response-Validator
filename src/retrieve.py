import re
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np
from rank_bm25 import BM25Okapi


RetrievalMode = Literal["bm25", "semantic", "hybrid"]
_TOKEN_PATTERN = re.compile(r"\w+", flags=re.UNICODE)


class TextEmbedder(Protocol):
    def encode(
        self,
        sentences: list[str],
        *,
        convert_to_numpy: bool,
        normalize_embeddings: bool,
        show_progress_bar: bool,
    ) -> Any: ...


class TextReranker(Protocol):
    def predict(
        self,
        sentences: list[tuple[str, str]],
        *,
        show_progress_bar: bool = False,
    ) -> Any: ...


@dataclass(frozen=True)
class RetrievedChunk:
    index: int
    text: str
    score: float
    semantic_similarity: float | None = None
    bm25_score: float | None = None
    start: int | None = None
    end: int | None = None


def load_embedding_model(
    model_name: str, device: str | None = None
) -> TextEmbedder:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        model_name,
        device=device,
        local_files_only=True,
    )


def load_reranker_model(
    model_name: str, device: str | None = None
) -> TextReranker:
    from sentence_transformers import CrossEncoder

    return CrossEncoder(
        model_name,
        device=device,
        local_files_only=True,
    )


def _tokenize(text: str) -> list[str]:
    return _TOKEN_PATTERN.findall(text.casefold())


class ChunkRetriever:
    def __init__(
        self,
        chunks: list[str],
        mode: RetrievalMode = "hybrid",
        top_k: int = 3,
        rrf_k: int = 60,
        embedder: TextEmbedder | None = None,
        chunk_embeddings: np.ndarray | None = None,
        similarity_threshold: float | None = None,
        chunk_offsets: list[tuple[int, int]] | None = None,
        reranker: TextReranker | None = None,
        candidate_k: int | None = None,
    ) -> None:
        if mode not in {"bm25", "semantic", "hybrid"}:
            raise ValueError(f"Unsupported retrieval mode: {mode!r}.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if candidate_k is not None and candidate_k < top_k:
            raise ValueError("candidate_k must be at least top_k.")
        if rrf_k < 1:
            raise ValueError("rrf_k must be at least 1.")
        if similarity_threshold is not None and not 0 <= similarity_threshold <= 1:
            raise ValueError("similarity_threshold must be between 0 and 1.")
        if not chunks:
            raise ValueError("At least one evidence chunk is required.")
        if any(not isinstance(chunk, str) or not chunk.strip() for chunk in chunks):
            raise ValueError("Evidence chunks must be non-empty strings.")
        if chunk_offsets is not None:
            if len(chunk_offsets) != len(chunks):
                raise ValueError("Chunk offsets must match the number of chunks.")
            if any(start < 0 or end <= start for start, end in chunk_offsets):
                raise ValueError("Chunk offsets must be non-empty, non-negative ranges.")
        if mode in {"semantic", "hybrid"} and embedder is None:
            raise ValueError("Semantic and hybrid retrieval require an embedding model.")

        self.chunks = tuple(chunks)
        self.mode = mode
        self.top_k = top_k
        self.rrf_k = rrf_k
        self.embedder = embedder
        self.similarity_threshold = similarity_threshold
        self.chunk_offsets = (
            tuple(chunk_offsets) if chunk_offsets is not None else None
        )
        self.reranker = reranker
        self.candidate_k = (
            candidate_k if (reranker is not None and candidate_k is not None) else top_k
        )

        self._tokenized_chunks = [_tokenize(chunk) for chunk in self.chunks]
        self._bm25 = (
            BM25Okapi(self._tokenized_chunks)
            if mode in {"bm25", "hybrid"}
            and any(self._tokenized_chunks)
            else None
        )
        self._chunk_embeddings = None
        if mode in {"semantic", "hybrid"}:
            if chunk_embeddings is None:
                self._chunk_embeddings = self._encode(
                    list(self.chunks),
                    expected_rows=len(self.chunks),
                )
            else:
                self._chunk_embeddings = self._normalize_embeddings(
                    chunk_embeddings,
                    expected_rows=len(self.chunks),
                )

    def _encode(self, texts: list[str], expected_rows: int) -> np.ndarray:
        if self.embedder is None:
            raise RuntimeError("Embedding model is unavailable for semantic retrieval.")

        embeddings = np.asarray(
            self.embedder.encode(
                texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )
        if embeddings.ndim != 2 or embeddings.shape[0] != expected_rows:
            raise ValueError("Embedding model returned an unexpected embedding shape.")
        if embeddings.shape[1] == 0 or not np.isfinite(embeddings).all():
            raise ValueError("Embedding model returned invalid embedding values.")
        return self._normalize_embeddings(embeddings, expected_rows)

    @staticmethod
    def _normalize_embeddings(
        embeddings: np.ndarray, expected_rows: int
    ) -> np.ndarray:
        values = np.asarray(embeddings, dtype=np.float32)
        if values.ndim != 2 or values.shape[0] != expected_rows:
            raise ValueError("Embeddings have an unexpected shape.")
        if values.shape[1] == 0 or not np.isfinite(values).all():
            raise ValueError("Embeddings contain invalid values.")
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("Embeddings must not be zero vectors.")
        return values / norms

    @staticmethod
    def _rank(scores: np.ndarray) -> list[int]:
        return sorted(range(len(scores)), key=lambda index: (-scores[index], index))

    def search(self, query: str) -> list[RetrievedChunk]:
        results, _ = self.search_with_diagnostics(query)
        return results

    def search_with_diagnostics(
        self, query: str
    ) -> tuple[list[RetrievedChunk], float | None]:
        return self.search_many_with_diagnostics([query])[0]

    def search_many(self, queries: list[str]) -> list[list[RetrievedChunk]]:
        return [
            results
            for results, _ in self.search_many_with_diagnostics(queries)
        ]

    def search_many_with_diagnostics(
        self, queries: list[str]
    ) -> list[tuple[list[RetrievedChunk], float | None]]:
        if any(not isinstance(query, str) or not query.strip() for query in queries):
            raise ValueError("Search queries must be non-empty strings.")
        if not queries:
            return []

        bm25_scores = None
        if self.mode in {"bm25", "hybrid"}:
            bm25_scores = []
            for query in queries:
                tokens = _tokenize(query)
                bm25_scores.append(
                    np.asarray(self._bm25.get_scores(tokens), dtype=np.float32)
                    if self._bm25 is not None and tokens
                    else np.zeros(len(self.chunks), dtype=np.float32)
                )

        semantic_scores = None
        if self.mode in {"semantic", "hybrid"}:
            query_embeddings = self._encode(queries, expected_rows=len(queries))
            if self._chunk_embeddings is None:
                raise RuntimeError("Evidence embeddings are unavailable.")
            if query_embeddings.shape[1] != self._chunk_embeddings.shape[1]:
                raise ValueError("Query and evidence embeddings have different dimensions.")
            semantic_scores = query_embeddings @ self._chunk_embeddings.T

        results = []
        for query_index in range(len(queries)):
            results.append(
                self._rank_query(
                    bm25_scores[query_index] if bm25_scores is not None else None,
                    semantic_scores[query_index]
                    if semantic_scores is not None
                    else None,
                )
            )
        if self.reranker is not None:
            return self._rerank_results(queries, results)
        return results

    def _rerank_results(
        self,
        queries: list[str],
        stage1_results: list[tuple[list[RetrievedChunk], float | None]],
    ) -> list[tuple[list[RetrievedChunk], float | None]]:
        if self.reranker is None:
            return stage1_results

        pairs = [
            (query, candidate.text)
            for query, (candidates, _) in zip(queries, stage1_results)
            for candidate in candidates
        ]
        if not pairs:
            return stage1_results

        scores = np.asarray(
            self.reranker.predict(pairs, show_progress_bar=False),
            dtype=np.float32,
        )
        if scores.ndim != 1 or len(scores) != len(pairs) or not np.isfinite(scores).all():
            raise ValueError("Reranker returned invalid scores.")

        reranked = []
        offset = 0
        for candidates, max_semantic_similarity in stage1_results:
            count = len(candidates)
            if not count:
                reranked.append(([], max_semantic_similarity))
                continue
            chunk_scores = scores[offset : offset + count]
            offset += count
            order = sorted(range(count), key=lambda i: (-chunk_scores[i], i))
            reranked.append(
                (
                    [
                        RetrievedChunk(
                            index=candidates[i].index,
                            text=candidates[i].text,
                            score=float(chunk_scores[i]),
                            semantic_similarity=candidates[i].semantic_similarity,
                            bm25_score=candidates[i].bm25_score,
                            start=candidates[i].start,
                            end=candidates[i].end,
                        )
                        for i in order[: self.top_k]
                    ],
                    max_semantic_similarity,
                )
            )
        return reranked

    def _rank_query(
        self,
        bm25_scores: np.ndarray | None,
        semantic_scores: np.ndarray | None,
    ) -> tuple[list[RetrievedChunk], float | None]:
        if semantic_scores is not None:
            max_semantic_similarity = float(np.max(semantic_scores))
            if (
                self.mode == "semantic"
                and self.similarity_threshold is not None
                and max_semantic_similarity < self.similarity_threshold
            ):
                return [], max_semantic_similarity
        else:
            max_semantic_similarity = None

        if self.mode == "bm25":
            if bm25_scores is None:
                raise RuntimeError("BM25 scores are unavailable.")
            ranked_indices = self._rank(bm25_scores)
        elif self.mode == "semantic":
            if semantic_scores is None:
                raise RuntimeError("Semantic scores are unavailable.")
            ranked_indices = self._rank(semantic_scores)
        else:
            if bm25_scores is None or semantic_scores is None:
                raise RuntimeError("Hybrid retrieval scores are unavailable.")
            bm25_ranks = {
                index: rank
                for rank, index in enumerate(self._rank(bm25_scores), start=1)
            }
            semantic_ranks = {
                index: rank
                for rank, index in enumerate(self._rank(semantic_scores), start=1)
            }
            fused_scores = [
                1.0 / (self.rrf_k + bm25_ranks[index])
                + 1.0 / (self.rrf_k + semantic_ranks[index])
                for index in range(len(self.chunks))
            ]
            ranked_indices = self._rank(np.asarray(fused_scores, dtype=np.float32))
            if (
                self.similarity_threshold is not None
                and max_semantic_similarity < self.similarity_threshold
            ):
                ranked_indices = [
                    index for index in ranked_indices if bm25_scores[index] > 0
                ]

        results = []
        for index in ranked_indices[: self.candidate_k]:
            start, end = (
                self.chunk_offsets[index]
                if self.chunk_offsets is not None
                else (None, None)
            )
            if self.mode == "bm25":
                score = float(bm25_scores[index])
            elif self.mode == "semantic":
                score = float(semantic_scores[index])
            else:
                score = float(
                    1.0 / (self.rrf_k + bm25_ranks[index])
                    + 1.0 / (self.rrf_k + semantic_ranks[index])
                )
            results.append(
                RetrievedChunk(
                    index=index,
                    text=self.chunks[index],
                    score=score,
                    semantic_similarity=(
                        float(semantic_scores[index])
                        if semantic_scores is not None
                        else None
                    ),
                    bm25_score=(
                        float(bm25_scores[index])
                        if bm25_scores is not None
                        else None
                    ),
                    start=start,
                    end=end,
                )
            )
        return results, max_semantic_similarity
