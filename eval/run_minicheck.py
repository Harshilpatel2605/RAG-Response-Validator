import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chunk import chunk_text
from src.metrics import (
    find_best_unsupported_threshold,
    unsupported_metrics_at_threshold,
)
from src.retrieve import ChunkRetriever, load_embedding_model, load_reranker_model
from src.signals.minicheck_signal import load_minicheck, score_support


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON.") from error
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object.")
            records.append(record)
    return records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def set_similarity_threshold(
    retrieval_config: dict[str, Any], threshold: float | None
) -> None:
    if retrieval_config["mode"] not in {"semantic", "hybrid"}:
        raise ValueError(
            "The BGE similarity threshold applies only to semantic or hybrid retrieval."
        )
    if threshold is not None and not 0 <= threshold <= 1:
        raise ValueError("The BGE similarity threshold must be between 0 and 1.")
    retrieval_config["similarity_threshold"] = threshold


def run_dev(
    data_dir: Path,
    config: dict[str, Any],
    model_name: str,
    cache_dir: Path,
    batch_size: int,
    embedding_device: str | None,
    seed: int,
    max_examples: int | None,
    split: str = "dev",
    tune_minicheck_threshold: bool | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if split not in {"dev", "test"}:
        raise ValueError("split must be 'dev' or 'test'.")
    if tune_minicheck_threshold is None:
        tune_minicheck_threshold = split == "dev"
    if split == "test" and tune_minicheck_threshold:
        raise ValueError("The MiniCheck threshold must not be tuned on test.")
    if split == "test" and max_examples is not None:
        raise ValueError("Test evaluation must use the full held-out split.")

    examples = read_jsonl(data_dir / f"{split}.jsonl")
    if not examples:
        raise ValueError(
            f"No {split} examples found in {data_dir}. Run data/prepare.py first."
        )
    full_split_sentence_count = len(examples)
    if max_examples is not None:
        if max_examples < 1:
            raise ValueError("max_examples must be at least 1.")
        if max_examples < len(examples):
            examples = random.Random(seed).sample(examples, max_examples)

    evidence_records = read_jsonl(data_dir / "evidence.jsonl")
    evidence_by_id = {
        str(record["source_id"]): str(record["text"]) for record in evidence_records
    }

    retrieval_config = config["retrieval"]
    chunking_config = config["chunking"]
    retrieval_mode = retrieval_config["mode"]
    top_k = int(retrieval_config["top_k"])
    rrf_k = int(retrieval_config["rrf_k"])
    configured_similarity_threshold = retrieval_config["similarity_threshold"]
    similarity_threshold = (
        float(configured_similarity_threshold)
        if configured_similarity_threshold is not None
        else None
    )

    evidence_ids = list(
        dict.fromkeys(str(example["evidence_id"]) for example in examples)
    )
    chunks_by_id = {}
    for evidence_id in evidence_ids:
        if evidence_id not in evidence_by_id:
            raise ValueError(f"Missing evidence for source_id {evidence_id}.")
        chunks = chunk_text(
            evidence_by_id[evidence_id],
            target_words=int(chunking_config["target_words"]),
            overlap_words=int(chunking_config["overlap_words"]),
        )
        if not chunks:
            raise ValueError(f"Evidence {evidence_id} produced no chunks.")
        chunks_by_id[evidence_id] = chunks

    embedder = None
    embeddings_by_id = {}
    if retrieval_mode in {"semantic", "hybrid"}:
        embedder = load_embedding_model(
            retrieval_config["embedding_model"],
            device=embedding_device,
        )
        flat_chunks = [
            chunk for evidence_id in evidence_ids for chunk in chunks_by_id[evidence_id]
        ]
        flat_embeddings = embedder.encode(
            flat_chunks,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        if len(flat_embeddings) != len(flat_chunks):
            raise ValueError("Embedding model returned an unexpected number of chunks.")

        offset = 0
        for evidence_id in evidence_ids:
            count = len(chunks_by_id[evidence_id])
            embeddings_by_id[evidence_id] = flat_embeddings[offset : offset + count]
            offset += count

    reranker_config = retrieval_config.get("reranker") or {}
    reranker_enabled = bool(reranker_config.get("enabled"))
    reranker_model_name = (
        str(reranker_config["model"]) if reranker_enabled else None
    )
    reranker = (
        load_reranker_model(reranker_model_name, device=embedding_device)
        if reranker_enabled and reranker_model_name is not None
        else None
    )
    candidate_k = (
        max(top_k, int(retrieval_config.get("candidate_k", top_k)))
        if reranker is not None
        else top_k
    )

    retrievers = {}
    for evidence_id in evidence_ids:
        retrievers[evidence_id] = ChunkRetriever(
            chunks_by_id[evidence_id],
            mode=retrieval_mode,
            top_k=top_k,
            rrf_k=rrf_k,
            embedder=embedder,
            chunk_embeddings=embeddings_by_id.get(evidence_id),
            similarity_threshold=(
                similarity_threshold
                if retrieval_mode in {"semantic", "hybrid"}
                else None
            ),
            reranker=reranker,
            candidate_k=candidate_k,
        )

    retrieved_by_example = []
    max_semantic_similarities = []
    docs_to_score = []
    claims_to_score = []
    score_positions = []
    support_scores = [0.0] * len(examples)
    for position, example in enumerate(examples):
        evidence_id = str(example["evidence_id"])
        retrieved, max_semantic_similarity = retrievers[
            evidence_id
        ].search_with_diagnostics(str(example["sentence"]))
        retrieved_by_example.append(retrieved)
        max_semantic_similarities.append(max_semantic_similarity)
        if not retrieved:
            continue

        evidence_text = "\n\n".join(
            result.text for result in sorted(retrieved, key=lambda result: result.index)
        )
        docs_to_score.append(evidence_text)
        claims_to_score.append(str(example["sentence"]))
        score_positions.append(position)

    minicheck_config = config["models"]["minicheck"]
    scorer = load_minicheck(
        model_name=model_name,
        cache_dir=cache_dir,
        batch_size=batch_size,
    )
    if docs_to_score:
        retrieved_support_scores = score_support(
            scorer,
            docs_to_score,
            claims_to_score,
        )
        for position, score in zip(score_positions, retrieved_support_scores):
            support_scores[position] = score

    labels = [int(example["label"]) for example in examples]
    metrics = (
        find_best_unsupported_threshold(support_scores, labels)
        if tune_minicheck_threshold
        else None
    )
    configured_threshold = float(minicheck_config["support_threshold"])
    configured_metrics = unsupported_metrics_at_threshold(
        support_scores,
        labels,
        configured_threshold,
    )

    score_records = [
        {
            "source_id": str(example["source_id"]),
            "response_id": str(example["response_id"]),
            "sentence_id": int(example["sentence_id"]),
            "label": label,
            "support_score": score,
            "max_semantic_similarity": max_similarity,
            "retrieved_chunk_indices": [result.index for result in retrieved],
        }
        for example, label, score, max_similarity, retrieved in zip(
            examples,
            labels,
            support_scores,
            max_semantic_similarities,
            retrieved_by_example,
        )
    ]
    result = {
        "split": split,
        "sampled": len(examples) < full_split_sentence_count,
        "method": "MiniCheck on top-k retrieved evidence chunks",
        "retrieval_mode": retrieval_mode,
        "top_k": top_k,
        "candidate_k": candidate_k,
        "rrf_k": rrf_k,
        "reranker_model": reranker_model_name,
        "embedding_model": (
            retrieval_config["embedding_model"]
            if retrieval_mode in {"semantic", "hybrid"}
            else None
        ),
        "bge_similarity_threshold": (
            similarity_threshold
            if retrieval_mode in {"semantic", "hybrid"}
            else None
        ),
        "minicheck_model": model_name,
        "configured_minicheck_threshold": configured_threshold,
        "metrics_at_configured_threshold": configured_metrics,
        "seed": seed,
        "sentence_count": len(examples),
        f"full_{split}_sentence_count": full_split_sentence_count,
        "unsupported_sentence_count": sum(labels),
        "evidence_document_count": len(evidence_ids),
        "evidence_chunk_count": sum(len(chunks) for chunks in chunks_by_id.values()),
        "retrieval_miss_count": sum(not retrieved for retrieved in retrieved_by_example),
        "retrieval_miss_supported_count": sum(
            label == 0
            for label, retrieved in zip(labels, retrieved_by_example)
            if not retrieved
        ),
        "retrieval_miss_unsupported_count": sum(
            label == 1
            for label, retrieved in zip(labels, retrieved_by_example)
            if not retrieved
        ),
        "tuned_minicheck_threshold": (
            metrics["threshold"] if metrics is not None else None
        ),
        "metrics_at_tuned_threshold": metrics,
        **(metrics or {}),
    }
    return result, score_records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate MiniCheck on dev, or measure once on held-out test."
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--max-examples",
        type=int,
        help="Score a reproducible dev sample instead of the full dev split.",
    )
    parser.add_argument(
        "--retrieval-mode",
        choices=["bm25", "semantic", "hybrid"],
        help="Override the configured retrieval mode.",
    )
    parser.add_argument("--top-k", type=int, help="Override the configured top-k.")
    threshold_options = parser.add_mutually_exclusive_group()
    threshold_options.add_argument(
        "--similarity-threshold",
        type=float,
        help="Override the BGE similarity threshold for semantic or hybrid retrieval.",
    )
    threshold_options.add_argument(
        "--disable-similarity-threshold",
        action="store_true",
        help="Return top-k evidence without applying the BGE similarity threshold.",
    )
    parser.add_argument(
        "--disable-reranker",
        action="store_true",
        help="Disable the configured Stage-2 cross-encoder reranker on dev.",
    )
    parser.add_argument(
        "--embedding-device",
        help="Device for BGE, e.g. cuda or cpu. Defaults to SentenceTransformers auto.",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--scores-output", type=Path)
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.split == "test" and args.max_examples is not None:
        parser.error("--max-examples is only available for dev.")
    if args.split == "test" and (
        args.similarity_threshold is not None
        or args.disable_similarity_threshold
        or args.disable_reranker
    ):
        parser.error(
            "Do not override retrieval thresholds or reranking during held-out test evaluation."
        )

    with (ROOT / "configs" / "default.yaml").open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    config["retrieval"] = dict(config["retrieval"])
    if args.retrieval_mode:
        config["retrieval"]["mode"] = args.retrieval_mode
    if args.top_k is not None:
        config["retrieval"]["top_k"] = args.top_k
    if args.disable_reranker and isinstance(config["retrieval"].get("reranker"), dict):
        config["retrieval"]["reranker"] = dict(config["retrieval"]["reranker"])
        config["retrieval"]["reranker"]["enabled"] = False
    if args.disable_similarity_threshold or args.similarity_threshold is not None:
        threshold = (
            None
            if args.disable_similarity_threshold
            else args.similarity_threshold
        )
        try:
            set_similarity_threshold(config["retrieval"], threshold)
        except ValueError as error:
            parser.error(str(error))

    minicheck_config = config["models"]["minicheck"]
    cache_dir = Path(minicheck_config["cache_dir"])
    if not cache_dir.is_absolute():
        cache_dir = ROOT / cache_dir

    result, score_records = run_dev(
        args.data_dir,
        config=config,
        model_name=minicheck_config["name"],
        cache_dir=cache_dir,
        batch_size=args.batch_size,
        embedding_device=args.embedding_device,
        seed=int(config["seed"]),
        max_examples=args.max_examples,
        split=args.split,
        tune_minicheck_threshold=args.split == "dev",
    )
    suffix = "sample" if result["sampled"] else "full"
    output_path = (
        args.output
        or ROOT / "results" / f"minicheck_retrieval_{args.split}_{suffix}.json"
    )
    scores_path = (
        args.scores_output
        or ROOT
        / "data"
        / "processed"
        / f"minicheck_retrieval_{args.split}_{suffix}_scores.jsonl"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    write_jsonl(scores_path, score_records)

    metrics = result["metrics_at_configured_threshold"]
    summary = (
        f"MiniCheck {result['split']} "
        f"{'sample' if result['sampled'] else 'full'}: "
        f"F1={metrics['f1_unsupported']:.4f}, "
        f"precision={metrics['precision_unsupported']:.4f}, "
        f"recall={metrics['recall_unsupported']:.4f}, "
        f"configured MiniCheck threshold={result['configured_minicheck_threshold']:.2f}"
    )
    if result["tuned_minicheck_threshold"] is not None:
        summary += (
            f", dev-tuned threshold={result['tuned_minicheck_threshold']:.2f}"
        )
    print(summary)
    print(
        f"Sentences: {result['sentence_count']}; "
        f"unsupported gold labels: {result['unsupported_sentence_count']}"
    )
    print(f"Metrics written to {output_path}")
    print(f"Raw {args.split} scores written to {scores_path}")


if __name__ == "__main__":
    main()
