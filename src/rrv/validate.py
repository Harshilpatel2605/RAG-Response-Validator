import yaml
from pathlib import Path
from typing import Any

from .chunk import chunk_text
from .retrieve import (
    ChunkRetriever,
    RetrievedChunk,
    TextEmbedder,
    load_embedding_model,
)
from .signals.minicheck_signal import MiniCheckScorer, load_minicheck, score_support
from .split import split_sentences


class ResponseValidator:
    def __init__(
        self,
        config: dict[str, Any],
        embedder: TextEmbedder | None,
        minicheck: MiniCheckScorer,
    ) -> None:
        self.config = config
        self.embedder = embedder
        self.minicheck = minicheck

    def create_retriever(self, document: str) -> ChunkRetriever:
        if not isinstance(document, str) or not document.strip():
            raise ValueError("Document text must not be empty.")

        chunking = self.config["chunking"]
        retrieval = self.config["retrieval"]
        chunks = chunk_text(
            document,
            target_words=int(chunking["target_words"]),
            overlap_words=int(chunking["overlap_words"]),
        )
        if not chunks:
            raise ValueError("The document did not produce any evidence chunks.")

        mode = retrieval["mode"]
        similarity_threshold = float(retrieval["similarity_threshold"])
        return ChunkRetriever(
            chunks,
            mode=mode,
            top_k=int(retrieval["top_k"]),
            rrf_k=int(retrieval["rrf_k"]),
            embedder=self.embedder,
            similarity_threshold=(
                similarity_threshold if mode in {"dense", "hybrid"} else None
            ),
        )

    @staticmethod
    def retrieve_evidence(
        retriever: ChunkRetriever, query: str
    ) -> list[dict[str, Any]]:
        return ResponseValidator._serialize_evidence(retriever.search(query))

    @staticmethod
    def _serialize_evidence(
        results: list[RetrievedChunk],
    ) -> list[dict[str, Any]]:
        return [
            {
                "chunk_index": result.index,
                "text": result.text,
                "retrieval_score": result.score,
                "dense_similarity": result.dense_score,
                "bm25_score": result.bm25_score,
            }
            for result in results
        ]

    def validate(
        self,
        document: str,
        answer: str,
        *,
        retriever: ChunkRetriever | None = None,
    ) -> dict[str, Any]:
        if not isinstance(document, str) or not document.strip():
            raise ValueError("Document text must not be empty.")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Answer text must not be empty.")

        retrieval = self.config["retrieval"]
        minicheck_config = self.config["models"]["minicheck"]
        mode = retrieval["mode"]
        similarity_threshold = float(retrieval["similarity_threshold"])
        if retriever is None:
            retriever = self.create_retriever(document)

        sentences = split_sentences(answer)
        if not sentences:
            raise ValueError("The answer did not contain any sentences.")

        retrieved_by_sentence = []
        docs_to_score = []
        claims_to_score = []
        score_positions = []
        support_scores = [0.0] * len(sentences)
        for position, sentence in enumerate(sentences):
            retrieved = retriever.search(sentence.text)
            retrieved_by_sentence.append(retrieved)
            if not retrieved:
                continue

            evidence_text = "\n\n".join(
                result.text
                for result in sorted(retrieved, key=lambda result: result.index)
            )
            docs_to_score.append(evidence_text)
            claims_to_score.append(sentence.text)
            score_positions.append(position)

        if docs_to_score:
            scores = score_support(self.minicheck, docs_to_score, claims_to_score)
            for position, score in zip(score_positions, scores):
                support_scores[position] = score

        support_threshold = float(minicheck_config["support_threshold"])
        verdicts = []
        for sentence, support_score, retrieved in zip(
            sentences, support_scores, retrieved_by_sentence
        ):
            is_supported = bool(retrieved) and support_score >= support_threshold
            if not retrieved:
                reason = "No evidence chunk met the BGE similarity threshold."
            elif not is_supported:
                reason = "MiniCheck support score is below the configured threshold."
            else:
                reason = None

            verdicts.append(
                {
                    "sentence": sentence.text,
                    "verdict": "supported" if is_supported else "unsupported",
                    "support_score": support_score,
                    "reason": reason,
                    "evidence": self._serialize_evidence(
                        sorted(retrieved, key=lambda result: result.index)
                    ),
                }
            )

        return {
            "thresholds": {
                "bge_similarity": (
                    similarity_threshold
                    if mode in {"dense", "hybrid"}
                    else None
                ),
                "minicheck_support": support_threshold,
            },
            "sentences": verdicts,
        }


def load_response_validator(
    config_path: Path | None = None,
) -> ResponseValidator:
    project_root = Path(__file__).resolve().parents[2]
    if config_path is None:
        config_path = project_root / "configs" / "default.yaml"

    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    retrieval = config["retrieval"]
    embedder = None
    if retrieval["mode"] in {"dense", "hybrid"}:
        embedder = load_embedding_model(retrieval["embedding_model"])

    minicheck_config = config["models"]["minicheck"]
    cache_dir = Path(minicheck_config["cache_dir"])
    if not cache_dir.is_absolute():
        cache_dir = project_root / cache_dir
    minicheck = load_minicheck(
        minicheck_config["name"],
        cache_dir=cache_dir,
    )
    return ResponseValidator(config, embedder, minicheck)
