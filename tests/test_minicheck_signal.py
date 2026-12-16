import pytest

from src.rrv.signals.minicheck_signal import load_minicheck, score_support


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


def test_load_minicheck_passes_offload_folder_and_restores_loader(
    tmp_path, monkeypatch
):
    import minicheck.inference as minicheck_inference
    import minicheck.minicheck as minicheck_module

    calls = []

    def fake_from_pretrained(*args, **kwargs):
        calls.append((args, kwargs.copy()))
        return "loaded model"

    class FakeMiniCheck:
        def __init__(self, model_name, cache_dir, batch_size):
            self.model = minicheck_inference.AutoModelForSeq2SeqLM.from_pretrained(
                "checkpoint",
                cache_dir=cache_dir,
                device_map="auto",
            )

    monkeypatch.setattr(
        minicheck_module,
        "MiniCheck",
        FakeMiniCheck,
    )
    monkeypatch.setattr(
        minicheck_inference.AutoModelForSeq2SeqLM,
        "from_pretrained",
        fake_from_pretrained,
    )
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")

    scorer = load_minicheck("flan-t5-large", cache_dir=tmp_path)

    assert isinstance(scorer, FakeMiniCheck)
    assert calls == [
        (
            ("checkpoint",),
            {
                "cache_dir": str(tmp_path),
                "device_map": "auto",
                "offload_folder": str(tmp_path / "offload"),
            },
        )
    ]
    assert (tmp_path / "offload").is_dir()
    assert (
        minicheck_inference.AutoModelForSeq2SeqLM.from_pretrained
        is fake_from_pretrained
    )
