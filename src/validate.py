import logging
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Literal

import yaml

from .chunk import chunk_text_with_offsets
from .retrieve import (
    ChunkRetriever,
    RetrievedChunk,
    TextEmbedder,
    TextReranker,
    load_embedding_model,
    load_reranker_model,
)
from .signals.minicheck_signal import MiniCheckScorer, load_minicheck, score_support
from .split import split_sentences

logger = logging.getLogger("uvicorn.error")
ValidationProgressStage = Literal["retrieving", "checking"]


class ResponseValidator:
    def __init__(
        self,
        config: dict[str, Any],
        embedder: TextEmbedder | None,
        minicheck: MiniCheckScorer,
        reranker: TextReranker | None = None,
    ) -> None:
        self.config = config
        self.embedder = embedder
        self.minicheck = minicheck
        self.reranker = reranker

    def create_retriever(self, document: str) -> ChunkRetriever:
        if not isinstance(document, str) or not document.strip():
            raise ValueError("Document text must not be empty.")

        chunking = self.config["chunking"]
        retrieval = self.config["retrieval"]
        chunk_spans = chunk_text_with_offsets(
            document,
            target_words=int(chunking["target_words"]),
            overlap_words=int(chunking["overlap_words"]),
        )
        if not chunk_spans:
            raise ValueError("The document did not produce any evidence chunks.")
        chunks = [chunk.text for chunk in chunk_spans]

        mode = retrieval["mode"]
        raw_similarity_threshold = retrieval["similarity_threshold"]
        similarity_threshold = (
            float(raw_similarity_threshold)
            if raw_similarity_threshold is not None
            else None
        )
        return ChunkRetriever(
            chunks,
            mode=mode,
            top_k=int(retrieval["top_k"]),
            rrf_k=int(retrieval["rrf_k"]),
            embedder=self.embedder,
            chunk_offsets=[(chunk.start, chunk.end) for chunk in chunk_spans],
            similarity_threshold=(
                similarity_threshold if mode in {"semantic", "hybrid"} else None
            ),
            reranker=self.reranker,
            candidate_k=max(
                int(retrieval["top_k"]),
                int(retrieval.get("candidate_k", retrieval["top_k"])),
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
                "semantic_similarity": result.semantic_similarity,
                "bm25_score": result.bm25_score,
                "start": result.start,
                "end": result.end,
            }
            for result in results
        ]

    def validate(
        self,
        document: str,
        answer: str,
        *,
        retriever: ChunkRetriever | None = None,
        progress_callback: Callable[[ValidationProgressStage], None] | None = None,
    ) -> dict[str, Any]:
        if not isinstance(document, str) or not document.strip():
            raise ValueError("Document text must not be empty.")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Answer text must not be empty.")

        retrieval = self.config["retrieval"]
        minicheck_config = self.config["models"]["minicheck"]
        mode = retrieval["mode"]
        raw_similarity_threshold = retrieval["similarity_threshold"]
        similarity_threshold = (
            float(raw_similarity_threshold)
            if raw_similarity_threshold is not None
            else None
        )
        if retriever is None:
            retriever = self.create_retriever(document)

        sentences = split_sentences(answer)
        if not sentences:
            raise ValueError("The answer did not contain any sentences.")
        if progress_callback is not None:
            progress_callback("retrieving")
        validation_started_at = perf_counter()
        retrieval_started_at = perf_counter()
        logger.info("[rrv] Retrieving evidence for %d sentence(s).", len(sentences))

        validation_top_k = int(retrieval.get("validation_top_k", retrieval["top_k"]))
        if validation_top_k < 1:
            raise ValueError("retrieval.validation_top_k must be at least 1.")
        retrieved_by_sentence = [
            results[:validation_top_k]
            for results in retriever.search_many(
                [sentence.text for sentence in sentences]
            )
        ]
        docs_to_score = []
        claims_to_score = []
        score_positions = []
        support_scores = [0.0] * len(sentences)
        for position, (sentence, retrieved) in enumerate(
            zip(sentences, retrieved_by_sentence)
        ):
            if not retrieved:
                continue

            evidence_text = "\n\n".join(
                result.text
                for result in sorted(retrieved, key=lambda result: result.index)
            )
            docs_to_score.append(evidence_text)
            claims_to_score.append(sentence.text)
            score_positions.append(position)

        evidence_sentence_count = sum(bool(items) for items in retrieved_by_sentence)
        logger.info(
            "[rrv] Evidence retrieval complete: evidence for %d/%d sentence(s) "
            "in %.2fs.",
            evidence_sentence_count,
            len(sentences),
            perf_counter() - retrieval_started_at,
        )

        if docs_to_score:
            if progress_callback is not None:
                progress_callback("checking")
            minicheck_started_at = perf_counter()
            logger.info("[rrv] MiniCheck scoring %d sentence(s).", len(docs_to_score))
            scores = score_support(self.minicheck, docs_to_score, claims_to_score)
            for position, score in zip(score_positions, scores):
                support_scores[position] = score
            logger.info(
                "[rrv] MiniCheck scoring complete in %.2fs.",
                perf_counter() - minicheck_started_at,
            )
        else:
            if progress_callback is not None:
                progress_callback("checking")
            logger.info("[rrv] MiniCheck skipped: no evidence was retrieved.")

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

        supported_count = sum(item["verdict"] == "supported" for item in verdicts)
        logger.info(
            "[rrv] Sentence validation complete: supported=%d unsupported=%d "
            "elapsed=%.2fs.",
            supported_count,
            len(verdicts) - supported_count,
            perf_counter() - validation_started_at,
        )
        return {
            "thresholds": {
                "bge_similarity": (
                    similarity_threshold
                    if mode in {"semantic", "hybrid"}
                    else None
                ),
                "minicheck_support": support_threshold,
            },
            "sentences": verdicts,
        }


def load_response_validator(
    config_path: Path | None = None,
) -> ResponseValidator:
    started_at = perf_counter()
    project_root = Path(__file__).resolve().parents[1]
    if config_path is None:
        config_path = project_root / "configs" / "default.yaml"

    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    retrieval = config["retrieval"]
    embedder = None
    if retrieval["mode"] in {"semantic", "hybrid"}:
        logger.info(
            "[rrv] Loading embedding model: %s.",
            retrieval["embedding_model"],
        )
        embedding_started_at = perf_counter()
        embedder = load_embedding_model(retrieval["embedding_model"])
        logger.info(
            "[rrv] Embedding model ready in %.2fs.",
            perf_counter() - embedding_started_at,
        )

    reranker = None
    reranker_config = retrieval.get("reranker") or {}
    if reranker_config.get("enabled"):
        logger.info(
            "[rrv] Loading reranker model: %s.",
            reranker_config["model"],
        )
        reranker_started_at = perf_counter()
        reranker = load_reranker_model(reranker_config["model"])
        logger.info(
            "[rrv] Reranker model ready in %.2fs.",
            perf_counter() - reranker_started_at,
        )

    minicheck_config = config["models"]["minicheck"]
    cache_dir = Path(minicheck_config["cache_dir"])
    if not cache_dir.is_absolute():
        cache_dir = project_root / cache_dir
    logger.info("[rrv] Loading MiniCheck model: %s.", minicheck_config["name"])
    minicheck_started_at = perf_counter()
    minicheck = load_minicheck(
        minicheck_config["name"],
        cache_dir=cache_dir,
    )
    logger.info(
        "[rrv] MiniCheck model ready in %.2fs.",
        perf_counter() - minicheck_started_at,
    )
    logger.info(
        "[rrv] Validation models ready in %.2fs.",
        perf_counter() - started_at,
    )
    return ResponseValidator(config, embedder, minicheck, reranker=reranker)
