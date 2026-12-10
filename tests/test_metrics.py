import pytest

from src.rrv.metrics import sweep_unsupported_thresholds


def test_threshold_sweep_optimizes_unsupported_f1():
    result = sweep_unsupported_thresholds(
        scores=[0.2, 0.3, 0.7, 0.8],
        labels=[1, 1, 0, 0],
    )

    assert result["threshold"] == 0.31
    assert result["f1_unsupported"] == 1.0
    assert result["precision_unsupported"] == 1.0
    assert result["recall_unsupported"] == 1.0


def test_threshold_sweep_rejects_mismatched_inputs():
    with pytest.raises(ValueError, match="same length"):
        sweep_unsupported_thresholds([0.2], [0, 1])


def test_threshold_sweep_rejects_non_binary_labels():
    with pytest.raises(ValueError, match="0 .* or 1"):
        sweep_unsupported_thresholds([0.2], [2])
