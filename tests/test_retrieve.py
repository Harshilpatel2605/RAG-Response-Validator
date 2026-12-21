import numpy as np
import pytest

from src.retrieve import ChunkRetriever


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
    assert all(result.semantic_similarity is None for result in results)


def test_semantic_retrieval_encodes_chunks_once_and_ranks_by_cosine_similarity():
    chunks = ["high match", "low match"]
    embedder = FakeEmbedder(
        {
            "high match": [1.0, 0.0],
            "low match": [0.0, 1.0],
            "question": [0.8, 0.6],
        }
    )
    retriever = ChunkRetriever(
        chunks, mode="semantic", top_k=1, embedder=embedder
    )

    first = retriever.search("question")
    second = retriever.search("question")

    assert first[0].text == "high match"
    assert first[0].score == pytest.approx(0.8)
    assert second == first
    assert embedder.calls == [["high match", "low match"], ["question"], ["question"]]


def test_semantic_retrieval_batches_queries_in_one_embedding_call():
    chunks = ["high match", "low match"]
    embedder = FakeEmbedder(
        {
            "high match": [1.0, 0.0],
            "low match": [0.0, 1.0],
            "first query": [0.8, 0.6],
            "second query": [0.2, 0.98],
        }
    )
    retriever = ChunkRetriever(
        chunks, mode="semantic", top_k=1, embedder=embedder
    )

    results = retriever.search_many(["first query", "second query"])

    assert [result[0].text for result in results] == ["high match", "low match"]
    assert embedder.calls == [
        ["high match", "low match"],
        ["first query", "second query"],
    ]


def test_semantic_retrieval_returns_no_evidence_below_similarity_threshold():
    embedder = FakeEmbedder(
        {
            "evidence": [1.0, 0.0],
            "weak claim": [0.6, 0.8],
        }
    )
    retriever = ChunkRetriever(
        ["evidence"],
        mode="semantic",
        embedder=embedder,
        similarity_threshold=0.71,
    )

    assert retriever.search("weak claim") == []
    results, max_similarity = retriever.search_with_diagnostics("weak claim")
    assert results == []
    assert max_similarity == pytest.approx(0.6)


def test_hybrid_retrieval_fuses_semantic_and_bm25_rankings():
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


def test_hybrid_retrieval_uses_bm25_matches_below_semantic_threshold():
    relevant = (
        "Start Date: 28th Nov’25 | 12:00 PM End Date: 30th Nov’25 | 12:00 PM "
        "Opportunity: Final Placement Offer"
    )
    chunks = [
        relevant,
        "The datathon deliverables include models, an API and a pitch deck.",
        "Bajaj Finserv Health processes insurance claims and invoices.",
    ]
    embedder = FakeEmbedder(
        {
            relevant: [0.6731, 0.7395],
            chunks[1]: [0.0, 1.0],
            chunks[2]: [0.0, 1.0],
            "Start Date is 28 nov 2025": [1.0, 0.0],
        }
    )
    retriever = ChunkRetriever(
        chunks,
        mode="hybrid",
        top_k=3,
        embedder=embedder,
        similarity_threshold=0.71,
    )

    results, max_similarity = retriever.search_with_diagnostics(
        "Start Date is 28 nov 2025"
    )

    assert max_similarity == pytest.approx(0.6731, abs=0.0001)
    assert results
    assert results[0].text == relevant
    assert results[0].bm25_score > 0


def test_hybrid_retrieval_does_not_fall_back_without_lexical_match():
    chunks = ["Start Date: 28th Nov’25.", "The datathon has an API deliverable."]
    embedder = FakeEmbedder(
        {
            chunks[0]: [0.6, 0.8],
            chunks[1]: [0.4, 0.9165],
            "A quantum claim about unrelated events": [1.0, 0.0],
        }
    )
    retriever = ChunkRetriever(
        chunks,
        mode="hybrid",
        embedder=embedder,
        similarity_threshold=0.71,
    )

    assert retriever.search("A quantum claim about unrelated events") == []


def test_retriever_rejects_invalid_modes_and_empty_inputs():
    with pytest.raises(ValueError, match="Unsupported retrieval mode"):
        ChunkRetriever(["evidence"], mode="invalid")
    with pytest.raises(ValueError, match="Unsupported retrieval mode"):
        ChunkRetriever(["evidence"], mode="none")
    with pytest.raises(ValueError, match="embedding model"):
        ChunkRetriever(["evidence"], mode="semantic")
    with pytest.raises(ValueError, match="At least one evidence chunk"):
        ChunkRetriever([], mode="bm25")
    with pytest.raises(ValueError, match="non-empty string"):
        ChunkRetriever(["evidence"], mode="bm25").search(" ")


class FakeReranker:
    def __init__(self, score_by_text):
        self.score_by_text = score_by_text
        self.calls = []

    def predict(self, pairs, *, show_progress_bar=False):
        self.calls.append(pairs)
        return [self.score_by_text[text] for _, text in pairs]


def test_reranker_reorders_candidate_pool_and_returns_top_k():
    chunks = [
        "Authors: Alice, Bob, Carol.",
        "General paper overview and abstract.",
        "References: unrelated author list.",
    ]
    reranker = FakeReranker(
        {
            chunks[0]: 9.5,
            chunks[1]: 2.0,
            chunks[2]: -1.0,
        }
    )
    retriever = ChunkRetriever(
        chunks,
        mode="bm25",
        top_k=2,
        candidate_k=3,
        reranker=reranker,
    )

    results = retriever.search("paper overview")

    assert [result.index for result in results] == [0, 1]
    assert [result.score for result in results] == [9.5, 2.0]
    assert len(reranker.calls) == 1
    assert len(reranker.calls[0]) == 3


def test_retriever_rejects_candidate_k_smaller_than_top_k():
    with pytest.raises(ValueError, match="candidate_k must be at least top_k"):
        ChunkRetriever(["a", "b", "c"], mode="bm25", top_k=3, candidate_k=2)
