from src.rrv.retrieve import ChunkRetriever
from src.rrv.validate import ResponseValidator


class FakeEmbedder:
    def __init__(self, query_vector):
        self.query_vector = query_vector
        self.calls = []

    def encode(
        self,
        sentences,
        *,
        convert_to_numpy,
        normalize_embeddings,
        show_progress_bar,
    ):
        self.calls.append(list(sentences))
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
        "decision": {
            "number_check_enabled": True,
            "number_check_enforce": False,
        },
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


def test_validator_batches_retrieval_embeddings_for_answer_sentences():
    embedder = FakeEmbedder([1.0, 0.0])
    minicheck = FakeMiniCheck(0.9)
    validator = ResponseValidator(_config(), embedder, minicheck)
    answer_sentences = ["First supported claim.", "Second supported claim."]

    result = validator.validate(
        "Evidence source.",
        " ".join(answer_sentences),
    )

    assert embedder.calls == [
        ["Evidence source."],
        answer_sentences,
    ]
    assert minicheck.claims == answer_sentences
    assert all(item["verdict"] == "supported" for item in result["sentences"])


def test_validator_runs_minicheck_for_bm25_fallback_evidence():
    claim = "Start Date is 28 nov 2025."
    relevant = (
        "Start Date: 28th Nov’25 | 12:00 PM End Date: 30th Nov’25 | 12:00 PM "
        "Opportunity: Final Placement Offer"
    )
    other_chunks = [
        "The datathon deliverables include models, an API and a pitch deck.",
        "Bajaj Finserv Health processes insurance claims and invoices.",
    ]

    class DateClaimEmbedder:
        def encode(
            self,
            sentences,
            *,
            convert_to_numpy,
            normalize_embeddings,
            show_progress_bar,
        ):
            vectors = {
                relevant: [0.6731, 0.7395],
                other_chunks[0]: [0.0, 1.0],
                other_chunks[1]: [0.0, 1.0],
                claim: [1.0, 0.0],
            }
            return [vectors[sentence] for sentence in sentences]

    minicheck = FakeMiniCheck(0.9)
    retriever = ChunkRetriever(
        [relevant, *other_chunks],
        mode="hybrid",
        top_k=3,
        embedder=DateClaimEmbedder(),
        similarity_threshold=0.71,
    )
    validator = ResponseValidator(_config(), None, minicheck)

    result = validator.validate("Uploaded document text.", claim, retriever=retriever)

    sentence = result["sentences"][0]
    assert sentence["verdict"] == "supported"
    assert sentence["evidence"][0]["text"] == relevant
    assert minicheck.claims == [claim]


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
    assert result["sentences"][0]["number_check"] == {
        "enabled": True,
        "enforced": False,
        "passed": None,
        "checked_numbers": [],
        "missing_numbers": [],
    }


def test_validator_marks_numeric_claim_unsupported_when_value_is_absent():
    validator = ResponseValidator(
        _config(),
        FakeEmbedder([1.0, 0.0]),
        FakeMiniCheck(0.9),
    )

    result = validator.validate(
        "The verified amount is 1,000 and the rate is 25 percent.",
        "The amount is 1000 and the rate is 30%.",
    )

    sentence = result["sentences"][0]
    assert sentence["verdict"] == "supported"
    assert sentence["support_score"] == 0.9
    assert sentence["number_check"] == {
        "enabled": True,
        "enforced": False,
        "passed": False,
        "checked_numbers": ["1000", "30%"],
        "missing_numbers": ["30%"],
    }
    assert sentence["reason"] is None


def test_validator_can_enforce_numeric_mismatches():
    config = _config()
    config["decision"]["number_check_enforce"] = True
    validator = ResponseValidator(
        config,
        FakeEmbedder([1.0, 0.0]),
        FakeMiniCheck(0.9),
    )

    result = validator.validate(
        "The verified amount is 10.",
        "The amount is 20.",
    )

    assert result["sentences"][0]["verdict"] == "unsupported"
    assert result["sentences"][0]["number_check"]["enforced"] is True
    assert "numbers" in result["sentences"][0]["reason"]


def test_validator_reports_numeric_check_disabled():
    config = _config()
    config["decision"]["number_check_enabled"] = False
    validator = ResponseValidator(
        config,
        FakeEmbedder([1.0, 0.0]),
        FakeMiniCheck(0.9),
    )

    result = validator.validate(
        "The verified amount is 10.",
        "The amount is 20.",
    )

    assert result["sentences"][0]["verdict"] == "supported"
    assert result["sentences"][0]["number_check"] == {
        "enabled": False,
        "enforced": False,
        "passed": None,
        "checked_numbers": [],
        "missing_numbers": [],
    }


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
