import pytest

from src.rrv.signals.minicheck_signal import score_support


class FakeMiniCheck:
    def score(self, docs, claims, chunk_size=None):
        return [1, 0], [0.83, 0.14], [["doc a"], ["doc b"]], [[[0.83]], [[0.14]]]


def test_score_support_returns_support_probabilities():
    scores = score_support(
        FakeMiniCheck(),
        docs=["Evidence A", "Evidence B"],
        claims=["Claim A", "Claim B"],
    )

    assert scores == [0.83, 0.14]


def test_score_support_rejects_mismatched_inputs():
    with pytest.raises(ValueError, match="same length"):
        score_support(FakeMiniCheck(), docs=["Evidence"], claims=[])


def test_score_support_rejects_unexpected_library_result():
    class BrokenMiniCheck:
        def score(self, docs, claims, chunk_size=None):
            return [0.5]

    with pytest.raises(RuntimeError, match="unexpected"):
        score_support(BrokenMiniCheck(), docs=["Evidence"], claims=["Claim"])
