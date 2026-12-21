import pytest

from data.prepare import prepare_records


def _response(response_id, source_id, split, response, labels=None, quality="good"):
    return {
        "id": response_id,
        "source_id": source_id,
        "split": split,
        "quality": quality,
        "response": response,
        "labels": labels or [],
    }


def _source(source_id, task_type, source_info):
    return {
        "source_id": source_id,
        "task_type": task_type,
        "source_info": source_info,
    }


def test_prepare_records_splits_by_source_and_converts_span_labels():
    responses = [
        _response(
            "q1-response",
            "q1",
            "train",
            "Okay. False.",
            labels=[{"start": 6, "end": 11}],
        ),
        _response("q2-response", "q2", "train", "All good."),
        _response("s1-response", "s1", "train", "A summary."),
        _response("s2-response", "s2", "train", "Another summary."),
        _response("q-test-response", "q-test", "test", "Test answer."),
        _response(
            "low-quality",
            "q1",
            "train",
            "Do not include this.",
            quality="truncated",
        ),
        _response("data2txt", "structured", "train", "Excluded task."),
    ]
    sources = [
        _source("q1", "QA", {"passages": "Evidence one."}),
        _source("q2", "QA", {"passages": "Evidence two."}),
        _source("s1", "Summary", "Summary evidence one."),
        _source("s2", "Summary", "Summary evidence two."),
        _source("q-test", "QA", {"passages": "Test evidence."}),
        _source(
            "structured",
            "Data2txt",
            {"business": "Not included in this milestone."},
        ),
    ]

    splits, evidence = prepare_records(
        responses, sources, dev_fraction=0.5, seed=42
    )

    assert {row["source_id"] for row in splits["train"]}.isdisjoint(
        {row["source_id"] for row in splits["dev"]}
    )
    assert {row["source_id"] for row in splits["test"]} == {"q-test"}
    assert all(row["task_type"] in {"QA", "Summary"} for rows in splits.values() for row in rows)

    first_response = [
        row for rows in splits.values() for row in rows
        if row["response_id"] == "q1-response"
    ]
    assert [(row["sentence"], row["label"]) for row in first_response] == [
        ("Okay.", 0),
        ("False.", 1),
    ]
    assert all(row["evidence_id"] == row["source_id"] for row in first_response)
    assert {record["source_id"] for record in evidence} == {
        "q1", "q2", "s1", "s2", "q-test"
    }


def test_prepare_records_rejects_invalid_annotation_offsets():
    responses = [
        _response(
            "bad-response",
            "q1",
            "train",
            "Too short.",
            labels=[{"start": 0, "end": 100}],
        )
    ]
    sources = [_source("q1", "QA", {"passages": "Evidence."})]

    with pytest.raises(ValueError, match="out-of-range"):
        prepare_records(responses, sources)
