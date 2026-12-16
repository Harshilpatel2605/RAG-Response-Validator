import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml
from sklearn.metrics import f1_score, precision_score, recall_score


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_THRESHOLDS = (0.30, 0.40, 0.50, 0.60, 0.71, 0.80, 0.90, 0.95)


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


def _metrics(labels: list[int], predictions: list[int]) -> dict[str, Any]:
    return {
        "f1_unsupported": float(
            f1_score(labels, predictions, pos_label=1, zero_division=0)
        ),
        "precision_unsupported": float(
            precision_score(labels, predictions, pos_label=1, zero_division=0)
        ),
        "recall_unsupported": float(
            recall_score(labels, predictions, pos_label=1, zero_division=0)
        ),
        "predicted_unsupported": int(sum(predictions)),
    }


def _score_map(
    examples: list[dict[str, Any]], score_records: list[dict[str, Any]]
) -> tuple[list[int], list[float], list[float]]:
    records_by_key = {}
    for record in score_records:
        key = (
            str(record["source_id"]),
            str(record["response_id"]),
            int(record["sentence_id"]),
        )
        if key in records_by_key:
            raise ValueError(f"Duplicate score record for sentence {key}.")
        records_by_key[key] = record

    labels = []
    support_scores = []
    max_similarities = []
    expected_keys = set()
    for example in examples:
        key = (
            str(example["source_id"]),
            str(example["response_id"]),
            int(example["sentence_id"]),
        )
        expected_keys.add(key)
        record = records_by_key.get(key)
        if record is None:
            raise ValueError(f"Missing score record for sentence {key}.")
        if int(record["label"]) != int(example["label"]):
            raise ValueError(f"Score label mismatch for sentence {key}.")
        max_similarity = record.get("max_semantic_similarity")
        if max_similarity is None:
            raise ValueError(
                f"Missing max_semantic_similarity for sentence {key}; "
                "run MiniCheck with --disable-similarity-threshold."
            )
        support_score = float(record["support_score"])
        max_similarity = float(max_similarity)
        if not 0 <= support_score <= 1 or not -1 <= max_similarity <= 1:
            raise ValueError(f"Invalid scores for sentence {key}.")
        labels.append(int(example["label"]))
        support_scores.append(support_score)
        max_similarities.append(max_similarity)

    if expected_keys != set(records_by_key):
        raise ValueError("Score records do not match the examples in the dev split.")
    if not labels:
        raise ValueError("At least one dev example is required.")
    return labels, support_scores, max_similarities


def compare_similarity_thresholds(
    labels: list[int],
    support_scores: list[float],
    max_similarities: list[float],
    minicheck_threshold: float,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    if not 0 <= minicheck_threshold <= 1:
        raise ValueError("MiniCheck threshold must be between 0 and 1.")
    if not (len(labels) == len(support_scores) == len(max_similarities)):
        raise ValueError("Labels and score lists must have the same length.")

    candidates: list[float | None] = [None]
    candidates.extend(thresholds)
    results = []
    for threshold in candidates:
        retrieval_misses = (
            [False] * len(labels)
            if threshold is None
            else [similarity < threshold for similarity in max_similarities]
        )
        predictions = [
            int(missed or score < minicheck_threshold)
            for missed, score in zip(retrieval_misses, support_scores)
        ]
        misses_supported = sum(
            missed and label == 0 for missed, label in zip(retrieval_misses, labels)
        )
        misses_unsupported = sum(
            missed and label == 1 for missed, label in zip(retrieval_misses, labels)
        )
        results.append(
            {
                "bge_similarity_threshold": threshold,
                "retrieval_miss_count": sum(retrieval_misses),
                "retrieval_miss_supported_count": misses_supported,
                "retrieval_miss_unsupported_count": misses_unsupported,
                "metrics": _metrics(labels, predictions),
            }
        )

    return {
        "split": "dev",
        "sentence_count": len(labels),
        "minicheck_threshold": minicheck_threshold,
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare BGE similarity thresholds offline using a MiniCheck run "
            "without a similarity threshold."
        )
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument(
        "--scores-file",
        type=Path,
        default=ROOT
        / "data"
        / "processed"
        / "minicheck_retrieval_dev_no_threshold_scores.jsonl",
    )
    parser.add_argument(
        "--minicheck-threshold",
        type=float,
        help="Override the configured MiniCheck support threshold.",
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=list(DEFAULT_THRESHOLDS),
        help="Candidate BGE similarity thresholds. A no-threshold result is included.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bge_similarity_threshold_comparison_dev.json",
    )
    args = parser.parse_args()

    if any(not 0 <= threshold <= 1 for threshold in args.thresholds):
        parser.error("All BGE thresholds must be between 0 and 1.")

    with (ROOT / "configs" / "default.yaml").open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    minicheck_threshold = (
        float(config["models"]["minicheck"]["support_threshold"])
        if args.minicheck_threshold is None
        else args.minicheck_threshold
    )

    examples = read_jsonl(args.data_dir / "dev.jsonl")
    labels, support_scores, max_similarities = _score_map(
        examples,
        read_jsonl(args.scores_file),
    )
    result = compare_similarity_thresholds(
        labels,
        support_scores,
        max_similarities,
        minicheck_threshold,
        tuple(args.thresholds),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(result, file, indent=2)
        file.write("\n")

    best = max(
        result["results"],
        key=lambda item: item["metrics"]["f1_unsupported"],
    )
    print(
        "Best dev F1="
        f"{best['metrics']['f1_unsupported']:.4f} "
        f"at BGE threshold={best['bge_similarity_threshold']}"
    )
    print(f"Results written to {args.output}")


if __name__ == "__main__":
    main()
