import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rrv.chunk import chunk_text
from rrv.metrics import find_best_unsupported_threshold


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


def evaluate_dev(
    data_dir: Path,
    model_name: str,
    batch_size: int = 32,
    device: str = "cpu",
) -> dict[str, Any]:
    examples = read_jsonl(data_dir / "dev.jsonl")
    if not examples:
        raise ValueError(
            f"No dev examples found in {data_dir}. Run data/prepare.py first."
        )

    evidence_records = read_jsonl(data_dir / "evidence.jsonl")
    evidence_by_id = {
        str(record["source_id"]): record["text"] for record in evidence_records
    }
    missing_ids = sorted(
        {str(example["evidence_id"]) for example in examples}
        - set(evidence_by_id)
    )
    if missing_ids:
        raise ValueError(
            "Missing evidence for dev source_id(s): " + ", ".join(missing_ids[:5])
        )

    with (ROOT / "configs" / "default.yaml").open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    chunking = config["chunking"]

    chunks_by_id = {}
    for example in examples:
        evidence_id = str(example["evidence_id"])
        if evidence_id not in chunks_by_id:
            chunks = chunk_text(
                evidence_by_id[evidence_id],
                target_words=int(chunking["target_words"]),
                overlap_words=int(chunking["overlap_words"]),
            )
            if not chunks:
                raise ValueError(f"Evidence {evidence_id} produced no chunks.")
            chunks_by_id[evidence_id] = chunks

    evidence_ids = list(chunks_by_id)
    flat_chunks = [
        chunk for evidence_id in evidence_ids for chunk in chunks_by_id[evidence_id]
    ]

    model = SentenceTransformer(
        model_name,
        device=device,
        local_files_only=True,
    )
    chunk_embeddings = model.encode(
        flat_chunks,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    embeddings_by_id = {}
    offset = 0
    for evidence_id in evidence_ids:
        count = len(chunks_by_id[evidence_id])
        embeddings_by_id[evidence_id] = chunk_embeddings[offset : offset + count]
        offset += count

    sentence_embeddings = model.encode(
        [example["sentence"] for example in examples],
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    scores = np.asarray(
        [
            float(
                np.max(
                    embeddings_by_id[str(example["evidence_id"])]
                    @ sentence_embedding
                )
            )
            for example, sentence_embedding in zip(examples, sentence_embeddings)
        ],
        dtype=np.float32,
    )
    labels = np.asarray([int(example["label"]) for example in examples], dtype=np.int8)

    best = find_best_unsupported_threshold(scores.tolist(), labels.tolist())

    return {
        "split": "dev",
        "method": "maximum cosine similarity to an evidence chunk",
        "embedding_model": model_name,
        "sentence_count": len(examples),
        "unsupported_sentence_count": int(labels.sum()),
        "evidence_document_count": len(chunks_by_id),
        "evidence_chunk_count": len(flat_chunks),
        **best,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tune and report the embedding-similarity baseline on dev."
    )
    parser.add_argument(
        "--data-dir", type=Path, default=ROOT / "data" / "processed"
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "v1_similarity_dev.json",
    )
    args = parser.parse_args()

    with (ROOT / "configs" / "default.yaml").open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    model_name = args.model or config["retrieval"]["embedding_model"]
    result = evaluate_dev(
        args.data_dir,
        model_name=model_name,
        batch_size=args.batch_size,
        device=args.device,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(result, file, indent=2)
        file.write("\n")

    print(
        f"V1 similarity baseline on dev: "
        f"F1={result['f1_unsupported']:.4f}, "
        f"precision={result['precision_unsupported']:.4f}, "
        f"recall={result['recall_unsupported']:.4f}, "
        f"threshold={result['threshold']:.2f}"
    )
    print(
        f"Sentences: {result['sentence_count']}; "
        f"unsupported gold labels: {result['unsupported_sentence_count']}; "
        f"evidence chunks: {result['evidence_chunk_count']}"
    )
    print(f"Result written to {args.output}")


if __name__ == "__main__":
    main()
