from pathlib import Path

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
        return [1], [0.9], [[]], [[]]


def test_run_dev_scores_retrieved_chunks_and_gates_bge_misses(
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
    assert result["configured_minicheck_threshold"] == 0.5
    assert result["metrics_at_configured_threshold"]["f1_unsupported"] == 1.0
