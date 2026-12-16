import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml
from sklearn.metrics import f1_score, precision_score, recall_score


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rrv.chunk import chunk_text
from rrv.signals.numbers import find_missing_numbers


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


def evaluate_number_check(
    examples: list[dict[str, Any]],
    evidence_by_id: dict[str, str],
    score_records: list[dict[str, Any]],
    chunking_config: dict[str, Any],
    minicheck_threshold: float,
    split: str = "dev",
) -> dict[str, Any]:
    if not examples:
        raise ValueError("At least one example is required.")
    if not 0 <= minicheck_threshold <= 1:
        raise ValueError("MiniCheck threshold must be between 0 and 1.")

    scores_by_key = {}
    for record in score_records:
        key = (
            str(record["source_id"]),
            str(record["response_id"]),
            int(record["sentence_id"]),
        )
        if key in scores_by_key:
            raise ValueError(f"Duplicate score record for sentence {key}.")
        scores_by_key[key] = record

    labels = []
    baseline_predictions = []
    enforced_predictions = []
    number_mismatch_count = 0
    supported_number_mismatch_count = 0
    additional_false_alarms = 0
    additional_true_positives = 0
    chunks_by_id: dict[str, list[str]] = {}
    expected_keys = set()

    for example in examples:
        key = (
            str(example["source_id"]),
            str(example["response_id"]),
            int(example["sentence_id"]),
        )
        expected_keys.add(key)
        score_record = scores_by_key.get(key)
        if score_record is None:
            raise ValueError(f"Missing score record for sentence {key}.")
        if int(score_record["label"]) != int(example["label"]):
            raise ValueError(f"Score label mismatch for sentence {key}.")

        evidence_id = str(example["evidence_id"])
        if evidence_id not in evidence_by_id:
            raise ValueError(f"Missing evidence for source_id {evidence_id}.")
        if evidence_id not in chunks_by_id:
            chunks_by_id[evidence_id] = chunk_text(
                evidence_by_id[evidence_id],
                target_words=int(chunking_config["target_words"]),
                overlap_words=int(chunking_config["overlap_words"]),
            )

        chunks = chunks_by_id[evidence_id]
        retrieved_indices = score_record["retrieved_chunk_indices"]
        if not isinstance(retrieved_indices, list):
            raise ValueError(f"Invalid retrieved chunk indices for sentence {key}.")
        if any(
            not isinstance(index, int) or not 0 <= index < len(chunks)
            for index in retrieved_indices
        ):
            raise ValueError(f"Retrieved chunk index out of range for sentence {key}.")

        retrieved_texts = [chunks[index] for index in retrieved_indices]
        label = int(example["label"])
        score = float(score_record["support_score"])
        baseline_unsupported = not retrieved_texts or score < minicheck_threshold
        missing_numbers = (
            find_missing_numbers(str(example["sentence"]), retrieved_texts)
            if retrieved_texts
            else []
        )
        number_unsupported = baseline_unsupported or bool(missing_numbers)
        labels.append(label)
        baseline_predictions.append(int(baseline_unsupported))
        enforced_predictions.append(int(number_unsupported))

        if missing_numbers:
            number_mismatch_count += 1
            if label == 0:
                supported_number_mismatch_count += 1
                if not baseline_unsupported:
                    additional_false_alarms += 1
            elif not baseline_unsupported:
                additional_true_positives += 1

    if expected_keys != set(scores_by_key):
        raise ValueError("Score records do not match the examples in the dev split.")

    return {
        "split": split,
        "method": "Saved hybrid retrieval and MiniCheck scores, with digit-based "
        "numeric-token consistency check",
        "minicheck_threshold": minicheck_threshold,
        "sentence_count": len(examples),
        "baseline_without_number_check": _metrics(labels, baseline_predictions),
        "with_number_check_enforced": _metrics(labels, enforced_predictions),
        "number_mismatch_count": number_mismatch_count,
        "supported_number_mismatch_count": supported_number_mismatch_count,
        "additional_false_alarms": additional_false_alarms,
        "additional_true_positives": additional_true_positives,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure numeric-check impact using saved retrieval and MiniCheck scores."
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument(
        "--scores-file",
        type=Path,
    )
    parser.add_argument(
        "--minicheck-threshold",
        type=float,
        help="Override MiniCheck threshold (dev only).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "minicheck_number_check_dev.json",
    )
    args = parser.parse_args()
    if args.split == "test" and args.minicheck_threshold is not None:
        parser.error("Do not override the MiniCheck threshold during test evaluation.")

    with (ROOT / "configs" / "default.yaml").open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    threshold = (
        float(config["models"]["minicheck"]["support_threshold"])
        if args.minicheck_threshold is None
        else args.minicheck_threshold
    )
    scores_file = args.scores_file or (
        ROOT
        / "data"
        / "processed"
        / f"minicheck_retrieval_{args.split}_full_scores.jsonl"
    )

    result = evaluate_number_check(
        examples=read_jsonl(args.data_dir / f"{args.split}.jsonl"),
        evidence_by_id={
            str(record["source_id"]): str(record["text"])
            for record in read_jsonl(args.data_dir / "evidence.jsonl")
        },
        score_records=read_jsonl(scores_file),
        chunking_config=config["chunking"],
        minicheck_threshold=threshold,
        split=args.split,
    )
    output_path = args.output or (
        ROOT / "results" / f"minicheck_number_check_{args.split}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(result, file, indent=2)
        file.write("\n")

    print(
        "Baseline F1="
        f"{result['baseline_without_number_check']['f1_unsupported']:.4f}; "
        "with strict number check F1="
        f"{result['with_number_check_enforced']['f1_unsupported']:.4f}; "
        f"new false alarms={result['additional_false_alarms']}"
    )
    print(f"Results written to {output_path}")


if __name__ == "__main__":
    main()
