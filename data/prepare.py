import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rrv.split import split_sentences


TASK_TYPES = {"QA", "Summary"}
OFFICIAL_SPLITS = {"train", "test"}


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


def _get_evidence(source_record: dict[str, Any], task_type: str) -> str:
    source_info = source_record.get("source_info")
    if task_type == "QA":
        if not isinstance(source_info, dict):
            raise ValueError(
                f"QA source {source_record.get('source_id')} has no source-info object."
            )
        evidence = source_info.get("passages")
    else:
        evidence = source_info

    if not isinstance(evidence, str) or not evidence.strip():
        raise ValueError(
            f"{task_type} source {source_record.get('source_id')} has no evidence text."
        )
    return evidence.strip()


def _get_labels(response: dict[str, Any]) -> list[tuple[int, int]]:
    response_text = response.get("response")
    if not isinstance(response_text, str) or not response_text.strip():
        raise ValueError(f"Response {response.get('id')} has no response text.")

    labels = response.get("labels")
    if not isinstance(labels, list):
        raise ValueError(f"Response {response.get('id')} has invalid labels.")

    spans = []
    for label in labels:
        if not isinstance(label, dict):
            raise ValueError(f"Response {response.get('id')} has an invalid label.")
        start = label.get("start")
        end = label.get("end")
        if (
            not isinstance(start, int)
            or not isinstance(end, int)
            or start < 0
            or end <= start
            or end > len(response_text)
        ):
            raise ValueError(
                f"Response {response.get('id')} has an out-of-range label span."
            )
        spans.append((start, end))
    return spans


def prepare_records(
    responses: list[dict[str, Any]],
    source_records: list[dict[str, Any]],
    dev_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, str]]]:
    if not 0 < dev_fraction < 1:
        raise ValueError("dev_fraction must be between 0 and 1.")

    sources_by_id = {}
    for source_record in source_records:
        source_id = str(source_record.get("source_id", ""))
        if not source_id:
            raise ValueError("A source-info record is missing source_id.")
        if source_id in sources_by_id:
            raise ValueError(f"Duplicate source-info record for source_id {source_id}.")
        sources_by_id[source_id] = source_record

    examples_by_official_split: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "test": [],
    }
    evidence_by_id = {}
    task_by_source_id = {}

    for response in responses:
        if response.get("quality") != "good":
            continue
        source_id = str(response.get("source_id", ""))
        if source_id not in sources_by_id:
            raise ValueError(f"Missing source-info record for source_id {source_id}.")

        source_record = sources_by_id[source_id]
        task_type = source_record.get("task_type")
        if task_type not in TASK_TYPES:
            continue

        official_split = response.get("split")
        if official_split not in OFFICIAL_SPLITS:
            raise ValueError(
                f"Response {response.get('id')} has unknown split {official_split!r}."
            )
        previous_task = task_by_source_id.setdefault(source_id, task_type)
        if previous_task != task_type:
            raise ValueError(f"Source {source_id} has conflicting task types.")

        evidence = _get_evidence(source_record, task_type)
        existing_evidence = evidence_by_id.setdefault(
            source_id,
            {"source_id": source_id, "task_type": task_type, "text": evidence},
        )
        if existing_evidence["text"] != evidence:
            raise ValueError(f"Source {source_id} has inconsistent evidence.")

        response_text = response["response"]
        spans = _get_labels(response)
        response_id = str(response.get("id", ""))
        if not response_id:
            raise ValueError(f"A response for source {source_id} is missing id.")

        for sentence_id, sentence in enumerate(split_sentences(response_text)):
            is_unsupported = any(
                sentence.start < span_end and span_start < sentence.end
                for span_start, span_end in spans
            )
            examples_by_official_split[official_split].append(
                {
                    "source_id": source_id,
                    "evidence_id": source_id,
                    "task_type": task_type,
                    "response_id": response_id,
                    "sentence_id": sentence_id,
                    "sentence": sentence.text,
                    "start": sentence.start,
                    "end": sentence.end,
                    "label": int(is_unsupported),
                    "official_split": official_split,
                }
            )

    train_source_ids = {
        example["source_id"] for example in examples_by_official_split["train"]
    }
    test_source_ids = {
        example["source_id"] for example in examples_by_official_split["test"]
    }
    overlap = train_source_ids & test_source_ids
    if overlap:
        raise ValueError(
            "The official RAGTruth train/test splits share source_ids: "
            + ", ".join(sorted(overlap)[:5])
        )

    sources_by_task: dict[str, set[str]] = defaultdict(set)
    for example in examples_by_official_split["train"]:
        sources_by_task[example["task_type"]].add(example["source_id"])

    rng = random.Random(seed)
    dev_source_ids = set()
    for task_type in sorted(sources_by_task):
        source_ids = sorted(sources_by_task[task_type])
        if len(source_ids) < 2:
            continue
        dev_count = min(
            len(source_ids) - 1,
            max(1, int(len(source_ids) * dev_fraction + 0.5)),
        )
        dev_source_ids.update(rng.sample(source_ids, dev_count))

    splits: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "dev": [],
        "test": [],
    }
    for example in examples_by_official_split["train"]:
        split = "dev" if example["source_id"] in dev_source_ids else "train"
        splits[split].append({**example, "split": split})
    for example in examples_by_official_split["test"]:
        splits["test"].append({**example, "split": "test"})

    return splits, list(evidence_by_id.values())


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def _print_summary(splits: dict[str, list[dict[str, Any]]]) -> None:
    print("split  task_type  sentences  unsupported  unsupported_rate")
    for split_name, examples in splits.items():
        counts = Counter(example["task_type"] for example in examples)
        for task_type in sorted(TASK_TYPES):
            task_examples = [
                example
                for example in examples
                if example["task_type"] == task_type
            ]
            if not task_examples:
                continue
            unsupported = sum(example["label"] for example in task_examples)
            rate = unsupported / len(task_examples)
            print(
                f"{split_name:<6} {task_type:<9} {len(task_examples):>9} "
                f"{unsupported:>12} {rate:>16.3%}"
            )
        if not counts:
            print(f"{split_name:<6} (no examples)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare sentence-level RAGTruth train/dev/test data."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=ROOT / "data" / "raw" / "RAGTruth" / "dataset",
        help="Directory containing response.jsonl and source_info.jsonl.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "processed",
        help="Directory for prepared JSONL files.",
    )
    parser.add_argument("--dev-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    responses = read_jsonl(args.raw_dir / "response.jsonl")
    source_records = read_jsonl(args.raw_dir / "source_info.jsonl")
    splits, evidence_records = prepare_records(
        responses,
        source_records,
        dev_fraction=args.dev_fraction,
        seed=args.seed,
    )

    for split_name, records in splits.items():
        write_jsonl(args.output_dir / f"{split_name}.jsonl", records)
    write_jsonl(args.output_dir / "evidence.jsonl", evidence_records)

    print(f"Prepared data written to {args.output_dir}")
    print(
        f"Evidence documents: {len(evidence_records)}; "
        f"dev fraction: {args.dev_fraction:.0%}; seed: {args.seed}"
    )
    _print_summary(splits)


if __name__ == "__main__":
    main()
