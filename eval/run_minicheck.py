import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rrv.metrics import sweep_unsupported_thresholds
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
    model_name: str,
    cache_dir: Path,
    batch_size: int,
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

    docs = []
    claims = []
    for example in examples:
        evidence_id = str(example["evidence_id"])
        if evidence_id not in evidence_by_id:
            raise ValueError(f"Missing evidence for source_id {evidence_id}.")
        docs.append(evidence_by_id[evidence_id])
        claims.append(str(example["sentence"]))

    scorer = load_minicheck(
        model_name=model_name,
        cache_dir=cache_dir,
        batch_size=batch_size,
    )
    support_scores = score_support(scorer, docs, claims)
    labels = [int(example["label"]) for example in examples]
    metrics = sweep_unsupported_thresholds(support_scores, labels)

    score_records = [
        {
            "source_id": str(example["source_id"]),
            "response_id": str(example["response_id"]),
            "sentence_id": int(example["sentence_id"]),
            "label": label,
            "support_score": score,
        }
        for example, label, score in zip(examples, labels, support_scores)
    ]
    result = {
        "split": "dev",
        "sampled": len(examples) < full_dev_sentence_count,
        "method": "MiniCheck-Flan-T5-Large on the full evidence document",
        "minicheck_model": model_name,
        "seed": seed,
        "sentence_count": len(examples),
        "full_dev_sentence_count": full_dev_sentence_count,
        "unsupported_sentence_count": sum(labels),
        "evidence_document_count": len({str(example["evidence_id"]) for example in examples}),
        "document_chunking": "MiniCheck default (500 words for flan-t5-large)",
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
    parser.add_argument("--output", type=Path)
    parser.add_argument("--scores-output", type=Path)
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    with (ROOT / "configs" / "default.yaml").open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    minicheck_config = config["models"]["minicheck"]
    cache_dir = Path(minicheck_config["cache_dir"])
    if not cache_dir.is_absolute():
        cache_dir = ROOT / cache_dir

    result, score_records = run_dev(
        args.data_dir,
        model_name=minicheck_config["name"],
        cache_dir=cache_dir,
        batch_size=args.batch_size,
        seed=int(config["seed"]),
        max_examples=args.max_examples,
    )
    suffix = "sample" if result["sampled"] else "full"
    output_path = args.output or ROOT / "results" / f"minicheck_dev_{suffix}.json"
    scores_path = (
        args.scores_output
        or ROOT / "data" / "processed" / f"minicheck_dev_{suffix}_scores.jsonl"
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
        f"threshold={result['threshold']:.2f}"
    )
    print(
        f"Sentences: {result['sentence_count']}; "
        f"unsupported gold labels: {result['unsupported_sentence_count']}"
    )
    print(f"Metrics written to {output_path}")
    print(f"Raw dev scores written to {scores_path}")


if __name__ == "__main__":
    main()
