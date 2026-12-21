from pathlib import Path

import pytest

from eval import run_minicheck


class FakeEmbedder:
    def encode(
        self,
        sentences,
        *,
        convert_to_numpy,
        normalize_embeddings,
        show_progress_bar,
    ):
        vectors = {
            "Evidence supports the verified statement.": [1.0, 0.0],
            "verified statement": [1.0, 0.0],
            "unmatched claim": [0.0, 1.0],
        }
        return [vectors[sentence] for sentence in sentences]


class FakeMiniCheck:
    def __init__(self):
        self.docs = None
        self.claims = None

    def score(self, docs, claims, chunk_size=None):
        self.docs = docs
        self.claims = claims
        count = len(claims)
        return [1] * count, [0.9] * count, [[] for _ in claims], [[] for _ in claims]


def test_run_dev_scores_retrieved_chunks_and_applies_similarity_threshold(
    tmp_path: Path, monkeypatch
):
    examples = [
        {
            "source_id": "source-1",
            "evidence_id": "source-1",
            "response_id": "response-1",
            "sentence_id": 0,
            "sentence": "verified statement",
            "label": 0,
        },
        {
            "source_id": "source-1",
            "evidence_id": "source-1",
            "response_id": "response-1",
            "sentence_id": 1,
            "sentence": "unmatched claim",
            "label": 1,
        },
    ]
    evidence = [
        {
            "source_id": "source-1",
            "text": "Evidence supports the verified statement.",
        }
    ]
    data_dir = tmp_path / "processed"
    run_minicheck.write_jsonl(data_dir / "dev.jsonl", examples)
    run_minicheck.write_jsonl(data_dir / "evidence.jsonl", evidence)

    config = {
        "chunking": {"target_words": 200, "overlap_words": 40},
        "retrieval": {
            "mode": "hybrid",
            "top_k": 1,
            "rrf_k": 60,
            "embedding_model": "fake",
            "similarity_threshold": 0.71,
        },
        "models": {"minicheck": {"support_threshold": 0.5}},
    }
    fake_minicheck = FakeMiniCheck()
    monkeypatch.setattr(
        run_minicheck, "load_embedding_model", lambda model_name, device: FakeEmbedder()
    )
    monkeypatch.setattr(
        run_minicheck,
        "load_minicheck",
        lambda model_name, cache_dir, batch_size: fake_minicheck,
    )

    result, score_records = run_minicheck.run_dev(
        data_dir=data_dir,
        config=config,
        model_name="fake-minicheck",
        cache_dir=tmp_path / "ckpts",
        batch_size=1,
        embedding_device=None,
        seed=42,
        max_examples=None,
    )

    assert fake_minicheck.docs == ["Evidence supports the verified statement."]
    assert fake_minicheck.claims == ["verified statement"]
    assert [record["support_score"] for record in score_records] == [0.9, 0.0]
    assert [record["retrieved_chunk_indices"] for record in score_records] == [[0], []]
    assert result["retrieval_miss_count"] == 1
    assert result["retrieval_miss_supported_count"] == 0
    assert result["retrieval_miss_unsupported_count"] == 1
    assert result["configured_minicheck_threshold"] == 0.5
    assert result["metrics_at_configured_threshold"]["f1_unsupported"] == 1.0

    config["retrieval"]["similarity_threshold"] = None
    result_without_threshold, scores_without_threshold = run_minicheck.run_dev(
        data_dir=data_dir,
        config=config,
        model_name="fake-minicheck",
        cache_dir=tmp_path / "ckpts",
        batch_size=1,
        embedding_device=None,
        seed=42,
        max_examples=None,
    )

    assert result_without_threshold["bge_similarity_threshold"] is None
    assert result_without_threshold["retrieval_miss_count"] == 0
    assert [record["max_semantic_similarity"] for record in scores_without_threshold] == [
        1.0,
        0.0,
    ]
    assert [record["retrieved_chunk_indices"] for record in scores_without_threshold] == [
        [0],
        [0],
    ]

    run_minicheck.write_jsonl(data_dir / "test.jsonl", examples)
    config["retrieval"]["similarity_threshold"] = 0.71
    test_result, _ = run_minicheck.run_dev(
        data_dir=data_dir,
        config=config,
        model_name="fake-minicheck",
        cache_dir=tmp_path / "ckpts",
        batch_size=1,
        embedding_device=None,
        seed=42,
        max_examples=None,
        split="test",
    )

    assert test_result["split"] == "test"
    assert test_result["tuned_minicheck_threshold"] is None
    assert test_result["metrics_at_tuned_threshold"] is None
    assert "f1_unsupported" not in test_result
    assert test_result["metrics_at_configured_threshold"]["f1_unsupported"] == 1.0
    with pytest.raises(ValueError, match="must not be tuned on test"):
        run_minicheck.run_dev(
            data_dir=data_dir,
            config=config,
            model_name="fake-minicheck",
            cache_dir=tmp_path / "ckpts",
            batch_size=1,
            embedding_device=None,
            seed=42,
            max_examples=None,
            split="test",
            tune_minicheck_threshold=True,
        )


def test_set_similarity_threshold_validates_and_updates_config():
    retrieval_config = {"mode": "hybrid", "similarity_threshold": 0.71}

    run_minicheck.set_similarity_threshold(retrieval_config, 0.45)
    assert retrieval_config["similarity_threshold"] == 0.45

    run_minicheck.set_similarity_threshold(retrieval_config, None)
    assert retrieval_config["similarity_threshold"] is None

    retrieval_config["mode"] = "bm25"
    try:
        run_minicheck.set_similarity_threshold(retrieval_config, 0.45)
    except ValueError as error:
        assert "semantic or hybrid" in str(error)
    else:
        raise AssertionError("Expected a non-BGE retrieval mode to be rejected.")
