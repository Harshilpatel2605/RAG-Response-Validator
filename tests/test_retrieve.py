import numpy as np
import pytest

from src.rrv.retrieve import ChunkRetriever


class FakeEmbedder:
    def __init__(self, vectors):
        self.vectors = vectors
        self.calls = []

    def encode(
        self,
        sentences,
        *,
        convert_to_numpy,
        normalize_embeddings,
        show_progress_bar,
    ):
        self.calls.append(list(sentences))
        return np.asarray([self.vectors[text] for text in sentences], dtype=np.float32)


def test_bm25_returns_most_relevant_chunks_in_rank_order():
    chunks = [
        "apples are sweet fruit",
        "cars use electric motors",
        "apple pie uses apples and cinnamon",
    ]
    retriever = ChunkRetriever(chunks, mode="bm25", top_k=2)

    results = retriever.search("apple cinnamon")

    assert [result.text for result in results] == [
        "apple pie uses apples and cinnamon",
        "apples are sweet fruit",
    ]
    assert all(result.bm25_score is not None for result in results)
    assert all(result.dense_score is None for result in results)


def test_dense_retrieval_encodes_chunks_once_and_ranks_by_cosine_similarity():
    chunks = ["high match", "low match"]
    embedder = FakeEmbedder(
        {
            "high match": [1.0, 0.0],
            "low match": [0.0, 1.0],
            "question": [0.8, 0.6],
        }
    )
    retriever = ChunkRetriever(
        chunks, mode="dense", top_k=1, embedder=embedder
    )

    first = retriever.search("question")
    second = retriever.search("question")

    assert first[0].text == "high match"
    assert first[0].score == pytest.approx(0.8)
    assert second == first
    assert embedder.calls == [["high match", "low match"], ["question"], ["question"]]


def test_dense_retrieval_uses_similarity_threshold_as_a_no_evidence_gate():
    embedder = FakeEmbedder(
        {
            "evidence": [1.0, 0.0],
            "weak claim": [0.6, 0.8],
        }
    )
    retriever = ChunkRetriever(
        ["evidence"],
        mode="dense",
        embedder=embedder,
        similarity_threshold=0.71,
    )

    assert retriever.search("weak claim") == []


def test_hybrid_retrieval_fuses_dense_and_bm25_rankings():
    chunks = ["rare keyword", "semantic match", "other topic"]
    embedder = FakeEmbedder(
        {
            "rare keyword": [-1.0, 0.0],
            "semantic match": [1.0, 0.0],
            "other topic": [0.0, 1.0],
            "rare": [1.0, 0.0],
        }
    )
    retriever = ChunkRetriever(
        chunks,
        mode="hybrid",
        top_k=2,
        rrf_k=10,
        embedder=embedder,
    )

    results = retriever.search("rare")

    assert [result.text for result in results] == ["semantic match", "rare keyword"]
    assert results[0].score == pytest.approx(1 / 12 + 1 / 11)
    assert results[1].score == pytest.approx(1 / 11 + 1 / 13)
    assert [result.index for result in results] == [1, 0]


def test_none_mode_returns_all_chunks_without_loading_an_embedder():
    retriever = ChunkRetriever(["first", "second"], mode="none", top_k=1)

    results = retriever.search("claim")

    assert [result.text for result in results] == ["first", "second"]


def test_retriever_rejects_invalid_modes_and_empty_inputs():
    with pytest.raises(ValueError, match="Unsupported retrieval mode"):
        ChunkRetriever(["evidence"], mode="invalid")
    with pytest.raises(ValueError, match="embedding model"):
        ChunkRetriever(["evidence"], mode="dense")
    with pytest.raises(ValueError, match="At least one evidence chunk"):
        ChunkRetriever([], mode="bm25")
    with pytest.raises(ValueError, match="non-empty string"):
        ChunkRetriever(["evidence"], mode="bm25").search(" ")
