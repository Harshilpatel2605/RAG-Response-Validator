import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rrv.chunk import chunk_text
from rrv.metrics import (
    sweep_unsupported_thresholds,
    unsupported_metrics_at_threshold,
)
from rrv.retrieve import ChunkRetriever, load_embedding_model
from rrv.signals.minicheck_signal import load_minicheck, score_support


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


def run_dev(
    data_dir: Path,
    config: dict[str, Any],
    model_name: str,
    cache_dir: Path,
    batch_size: int,
    embedding_device: str | None,
    seed: int,
    max_examples: int | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    examples = read_jsonl(data_dir / "dev.jsonl")
    if not examples:
        raise ValueError(f"No dev examples found in {data_dir}. Run data/prepare.py first.")
    full_dev_sentence_count = len(examples)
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
    similarity_threshold = float(retrieval_config["similarity_threshold"])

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
    if retrieval_mode in {"dense", "hybrid"}:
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
                if retrieval_mode in {"dense", "hybrid"}
                else None
            ),
        )

    retrieved_by_example = []
    docs_to_score = []
    claims_to_score = []
    score_positions = []
    support_scores = [0.0] * len(examples)
    for position, example in enumerate(examples):
        evidence_id = str(example["evidence_id"])
        retrieved = retrievers[evidence_id].search(str(example["sentence"]))
        retrieved_by_example.append(retrieved)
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
    metrics = sweep_unsupported_thresholds(support_scores, labels)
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
            "retrieved_chunk_indices": [result.index for result in retrieved],
        }
        for example, label, score, retrieved in zip(
            examples, labels, support_scores, retrieved_by_example
        )
    ]
    result = {
        "split": "dev",
        "sampled": len(examples) < full_dev_sentence_count,
        "method": "MiniCheck on top-k retrieved evidence chunks",
        "retrieval_mode": retrieval_mode,
        "top_k": top_k,
        "rrf_k": rrf_k,
        "embedding_model": (
            retrieval_config["embedding_model"]
            if retrieval_mode in {"dense", "hybrid"}
            else None
        ),
        "bge_similarity_threshold": (
            similarity_threshold
            if retrieval_mode in {"dense", "hybrid"}
            else None
        ),
        "minicheck_model": model_name,
        "configured_minicheck_threshold": configured_threshold,
        "metrics_at_configured_threshold": configured_metrics,
        "seed": seed,
        "sentence_count": len(examples),
        "full_dev_sentence_count": full_dev_sentence_count,
        "unsupported_sentence_count": sum(labels),
        "evidence_document_count": len(evidence_ids),
        "evidence_chunk_count": sum(len(chunks) for chunks in chunks_by_id.values()),
        "retrieval_miss_count": sum(not retrieved for retrieved in retrieved_by_example),
        "tuned_minicheck_threshold": metrics["threshold"],
        "metrics_at_tuned_threshold": metrics,
        **metrics,
    }
    return result, score_records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score MiniCheck on dev and tune its unsupported threshold."
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--max-examples",
        type=int,
        help="Score a reproducible dev sample instead of the full dev split.",
    )
    parser.add_argument(
        "--retrieval-mode",
        choices=["none", "bm25", "dense", "hybrid"],
        help="Override the configured retrieval mode.",
    )
    parser.add_argument("--top-k", type=int, help="Override the configured top-k.")
    parser.add_argument(
        "--embedding-device",
        help="Device for BGE, e.g. cuda or cpu. Defaults to SentenceTransformers auto.",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--scores-output", type=Path)
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    with (ROOT / "configs" / "default.yaml").open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    config["retrieval"] = dict(config["retrieval"])
    if args.retrieval_mode:
        config["retrieval"]["mode"] = args.retrieval_mode
    if args.top_k is not None:
        config["retrieval"]["top_k"] = args.top_k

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
    )
    suffix = "sample" if result["sampled"] else "full"
    output_path = (
        args.output
        or ROOT / "results" / f"minicheck_retrieval_dev_{suffix}.json"
    )
    scores_path = (
        args.scores_output
        or ROOT
        / "data"
        / "processed"
        / f"minicheck_retrieval_dev_{suffix}_scores.jsonl"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    write_jsonl(scores_path, score_records)

    print(
        f"MiniCheck {result['split']} "
        f"{'sample' if result['sampled'] else 'full'}: "
        f"F1={result['f1_unsupported']:.4f}, "
        f"precision={result['precision_unsupported']:.4f}, "
        f"recall={result['recall_unsupported']:.4f}, "
        f"MiniCheck threshold={result['tuned_minicheck_threshold']:.2f}, "
        f"configured temporary={result['configured_minicheck_threshold']:.2f}"
    )
    print(
        f"Sentences: {result['sentence_count']}; "
        f"unsupported gold labels: {result['unsupported_sentence_count']}"
    )
    print(f"Metrics written to {output_path}")
    print(f"Raw dev scores written to {scores_path}")


if __name__ == "__main__":
    main()
