import pytest

from src.rrv.metrics import (
    find_best_unsupported_threshold,
    unsupported_metrics_at_threshold,
)


def test_threshold_comparison_optimizes_unsupported_f1():
    result = find_best_unsupported_threshold(
        scores=[0.2, 0.3, 0.7, 0.8],
        labels=[1, 1, 0, 0],
    )

    assert result["threshold"] == 0.31
    assert result["f1_unsupported"] == 1.0
    assert result["precision_unsupported"] == 1.0
    assert result["recall_unsupported"] == 1.0


def test_threshold_comparison_rejects_mismatched_inputs():
    with pytest.raises(ValueError, match="same length"):
        find_best_unsupported_threshold([0.2], [0, 1])


def test_threshold_comparison_rejects_non_binary_labels():
    with pytest.raises(ValueError, match="0 .* or 1"):
        find_best_unsupported_threshold([0.2], [2])


def test_metrics_at_threshold_reports_temporary_configuration_score():
    result = unsupported_metrics_at_threshold(
        scores=[0.2, 0.7],
        labels=[1, 0],
        threshold=0.5,
    )

    assert result == {
        "threshold": 0.5,
        "f1_unsupported": 1.0,
        "precision_unsupported": 1.0,
        "recall_unsupported": 1.0,
        "predicted_unsupported": 1,
    }


def test_metrics_at_threshold_rejects_out_of_range_threshold():
    with pytest.raises(ValueError, match="between 0 and 1"):
        unsupported_metrics_at_threshold([0.2], [1], 1.1)
