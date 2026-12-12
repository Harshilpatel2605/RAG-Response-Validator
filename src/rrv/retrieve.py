import re
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np
from rank_bm25 import BM25Okapi


RetrievalMode = Literal["none", "bm25", "dense", "hybrid"]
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


@dataclass(frozen=True)
class RetrievedChunk:
    index: int
    text: str
    score: float
    dense_score: float | None = None
    bm25_score: float | None = None


def load_embedding_model(
    model_name: str, device: str | None = None
) -> TextEmbedder:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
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
    ) -> None:
        if mode not in {"none", "bm25", "dense", "hybrid"}:
            raise ValueError(f"Unsupported retrieval mode: {mode!r}.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if rrf_k < 1:
            raise ValueError("rrf_k must be at least 1.")
        if similarity_threshold is not None and not 0 <= similarity_threshold <= 1:
            raise ValueError("similarity_threshold must be between 0 and 1.")
        if not chunks:
            raise ValueError("At least one evidence chunk is required.")
        if any(not isinstance(chunk, str) or not chunk.strip() for chunk in chunks):
            raise ValueError("Evidence chunks must be non-empty strings.")
        if mode in {"dense", "hybrid"} and embedder is None:
            raise ValueError("Dense and hybrid retrieval require an embedding model.")

        self.chunks = tuple(chunks)
        self.mode = mode
        self.top_k = top_k
        self.rrf_k = rrf_k
        self.embedder = embedder
        self.similarity_threshold = similarity_threshold

        self._tokenized_chunks = [_tokenize(chunk) for chunk in self.chunks]
        self._bm25 = (
            BM25Okapi(self._tokenized_chunks)
            if mode in {"bm25", "hybrid"}
            and any(self._tokenized_chunks)
            else None
        )
        self._chunk_embeddings = None
        if mode in {"dense", "hybrid"}:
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
            raise RuntimeError("Embedding model is unavailable for dense retrieval.")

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
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query must be a non-empty string.")

        if self.mode == "none":
            return [
                RetrievedChunk(index=index, text=chunk, score=0.0)
                for index, chunk in enumerate(self.chunks)
            ]

        bm25_scores = None
        dense_scores = None
        if self.mode in {"bm25", "hybrid"}:
            tokens = _tokenize(query)
            bm25_scores = (
                np.asarray(self._bm25.get_scores(tokens), dtype=np.float32)
                if self._bm25 is not None and tokens
                else np.zeros(len(self.chunks), dtype=np.float32)
            )

        if self.mode in {"dense", "hybrid"}:
            query_embedding = self._encode([query], expected_rows=1)[0]
            if query_embedding.shape != self._chunk_embeddings.shape[1:]:
                raise ValueError("Query and evidence embeddings have different dimensions.")
            dense_scores = self._chunk_embeddings @ query_embedding
            if (
                self.similarity_threshold is not None
                and float(np.max(dense_scores)) < self.similarity_threshold
            ):
                return []

        if self.mode == "bm25":
            ranked_indices = self._rank(bm25_scores)
        elif self.mode == "dense":
            ranked_indices = self._rank(dense_scores)
        else:
            bm25_ranks = {
                index: rank
                for rank, index in enumerate(self._rank(bm25_scores), start=1)
            }
            dense_ranks = {
                index: rank
                for rank, index in enumerate(self._rank(dense_scores), start=1)
            }
            fused_scores = [
                1.0 / (self.rrf_k + bm25_ranks[index])
                + 1.0 / (self.rrf_k + dense_ranks[index])
                for index in range(len(self.chunks))
            ]
            ranked_indices = self._rank(np.asarray(fused_scores, dtype=np.float32))

        results = []
        for index in ranked_indices[: self.top_k]:
            if self.mode == "bm25":
                score = float(bm25_scores[index])
            elif self.mode == "dense":
                score = float(dense_scores[index])
            else:
                score = float(
                    1.0 / (self.rrf_k + bm25_ranks[index])
                    + 1.0 / (self.rrf_k + dense_ranks[index])
                )
            results.append(
                RetrievedChunk(
                    index=index,
                    text=self.chunks[index],
                    score=score,
                    dense_score=(
                        float(dense_scores[index])
                        if dense_scores is not None
                        else None
                    ),
                    bm25_score=(
                        float(bm25_scores[index])
                        if bm25_scores is not None
                        else None
                    ),
                )
            )
        return results
