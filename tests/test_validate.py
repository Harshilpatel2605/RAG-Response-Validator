from src.rrv.validate import ResponseValidator


class FakeEmbedder:
    def __init__(self, query_vector):
        self.query_vector = query_vector

    def encode(
        self,
        sentences,
        *,
        convert_to_numpy,
        normalize_embeddings,
        show_progress_bar,
    ):
        return [
            [1.0, 0.0] if sentence == "Evidence supports the verified statement."
            else self.query_vector
            for sentence in sentences
        ]


class FakeMiniCheck:
    def __init__(self, support_score):
        self.support_score = support_score
        self.docs = []
        self.claims = []

    def score(self, docs, claims, chunk_size=None):
        self.docs.extend(docs)
        self.claims.extend(claims)
        scores = [self.support_score] * len(claims)
        return [int(score > 0.5) for score in scores], scores, [[]], [[]]


def _config():
    return {
        "chunking": {"target_words": 200, "overlap_words": 40},
        "retrieval": {
            "mode": "hybrid",
            "top_k": 3,
            "rrf_k": 60,
            "similarity_threshold": 0.71,
        },
        "models": {"minicheck": {"support_threshold": 0.5}},
    }


def test_validator_returns_sentence_verdict_with_retrieved_evidence():
    minicheck = FakeMiniCheck(0.9)
    validator = ResponseValidator(
        _config(),
        FakeEmbedder([1.0, 0.0]),
        minicheck,
    )

    result = validator.validate(
        "Evidence supports the verified statement.",
        "Verified statement.",
    )

    assert result["sentences"][0]["verdict"] == "supported"
    assert result["sentences"][0]["support_score"] == 0.9
    assert result["sentences"][0]["evidence"][0]["text"] == (
        "Evidence supports the verified statement."
    )
    assert minicheck.docs == ["Evidence supports the verified statement."]
    assert minicheck.claims == ["Verified statement."]
    assert result["thresholds"] == {
        "bge_similarity": 0.71,
        "minicheck_support": 0.5,
    }


def test_validator_marks_claim_unsupported_when_bge_finds_no_evidence():
    minicheck = FakeMiniCheck(0.9)
    validator = ResponseValidator(
        _config(),
        FakeEmbedder([0.0, 1.0]),
        minicheck,
    )

    result = validator.validate(
        "Evidence supports the verified statement.",
        "A different claim.",
    )

    assert result["sentences"][0]["verdict"] == "unsupported"
    assert result["sentences"][0]["support_score"] == 0.0
    assert result["sentences"][0]["evidence"] == []
    assert "BGE similarity threshold" in result["sentences"][0]["reason"]
    assert minicheck.docs == []
    assert minicheck.claims == []


def test_validator_rejects_empty_document_or_answer():
    validator = ResponseValidator(
        _config(),
        FakeEmbedder([1.0, 0.0]),
        FakeMiniCheck(0.9),
    )

    try:
        validator.validate(" ", "Claim.")
    except ValueError as error:
        assert str(error) == "Document text must not be empty."
    else:
        raise AssertionError("Expected empty document to be rejected.")

    try:
        validator.validate("Evidence text.", " ")
    except ValueError as error:
        assert str(error) == "Answer text must not be empty."
    else:
        raise AssertionError("Expected empty answer to be rejected.")
