import pytest

from eval.compare_similarity_thresholds import compare_similarity_thresholds


def test_threshold_comparison_reuses_scores_and_counts_retrieval_misses():
    result = compare_similarity_thresholds(
        labels=[0, 1],
        support_scores=[0.9, 0.9],
        max_similarities=[0.8, 0.4],
        minicheck_threshold=0.2,
        thresholds=(0.5,),
    )

    no_threshold, threshold_applied = result["results"]
    assert no_threshold["bge_similarity_threshold"] is None
    assert no_threshold["retrieval_miss_count"] == 0
    assert no_threshold["metrics"]["f1_unsupported"] == 0.0
    assert threshold_applied["retrieval_miss_count"] == 1
    assert threshold_applied["retrieval_miss_supported_count"] == 0
    assert threshold_applied["retrieval_miss_unsupported_count"] == 1
    assert threshold_applied["metrics"]["f1_unsupported"] == 1.0


def test_threshold_comparison_rejects_invalid_minicheck_threshold():
    with pytest.raises(ValueError, match="between 0 and 1"):
        compare_similarity_thresholds(
            labels=[0],
            support_scores=[0.9],
            max_similarities=[0.8],
            minicheck_threshold=1.1,
        )
