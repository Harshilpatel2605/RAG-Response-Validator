import pytest

from eval.evaluate_number_check import evaluate_number_check


def test_number_check_evaluation_reports_added_false_alarms_and_true_positives():
    examples = [
        {
            "source_id": "source-1",
            "evidence_id": "source-1",
            "response_id": "response-1",
            "sentence_id": 0,
            "sentence": "The amount is 12.",
            "label": 0,
        },
        {
            "source_id": "source-1",
            "evidence_id": "source-1",
            "response_id": "response-1",
            "sentence_id": 1,
            "sentence": "The amount is 24.",
            "label": 1,
        },
    ]
    scores = [
        {
            "source_id": "source-1",
            "response_id": "response-1",
            "sentence_id": 0,
            "label": 0,
            "support_score": 0.9,
            "retrieved_chunk_indices": [0],
        },
        {
            "source_id": "source-1",
            "response_id": "response-1",
            "sentence_id": 1,
            "label": 1,
            "support_score": 0.9,
            "retrieved_chunk_indices": [0],
        },
    ]

    result = evaluate_number_check(
        examples,
        {"source-1": "The source amount is 12."},
        scores,
        {"target_words": 200, "overlap_words": 40},
        minicheck_threshold=0.2,
    )

    assert result["baseline_without_number_check"]["f1_unsupported"] == 0.0
    assert result["with_number_check_enforced"]["f1_unsupported"] == 1.0
    assert result["number_mismatch_count"] == 1
    assert result["supported_number_mismatch_count"] == 0
    assert result["additional_false_alarms"] == 0
    assert result["additional_true_positives"] == 1


def test_number_check_evaluation_rejects_mismatched_score_records():
    with pytest.raises(ValueError, match="Missing score record"):
        evaluate_number_check(
            [
                {
                    "source_id": "source-1",
                    "evidence_id": "source-1",
                    "response_id": "response-1",
                    "sentence_id": 0,
                    "sentence": "The amount is 12.",
                    "label": 0,
                }
            ],
            {"source-1": "The source amount is 12."},
            [],
            {"target_words": 200, "overlap_words": 40},
            minicheck_threshold=0.2,
        )
