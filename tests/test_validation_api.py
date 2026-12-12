from fastapi.testclient import TestClient

from src.rrv import api
from src.rrv.generate import GenerationConfigurationError


class FakeValidator:
    def validate(self, document, answer):
        return {
            "thresholds": {"bge_similarity": 0.71, "minicheck_support": 0.5},
            "sentences": [
                {
                    "sentence": answer,
                    "verdict": "supported",
                    "support_score": 0.9,
                    "reason": None,
                    "evidence": [
                        {
                            "chunk_index": 0,
                            "text": document,
                            "retrieval_score": 0.03,
                            "dense_similarity": 0.9,
                            "bm25_score": 1.0,
                        }
                    ],
                }
            ],
        }


class FakeAskValidator(FakeValidator):
    def __init__(self):
        self.events = []

    def create_retriever(self, document):
        self.events.append(("retrieve_index", document))
        return "fake retriever"

    def retrieve_evidence(self, retriever, question):
        self.events.append(("retrieve", retriever, question))
        return [
            {
                "chunk_index": 0,
                "text": "The library closes at six.",
                "retrieval_score": 0.03,
                "dense_similarity": 0.9,
                "bm25_score": 1.0,
            }
        ]

    def validate(self, document, answer, *, retriever=None):
        self.events.append(("validate", document, answer, retriever))
        return super().validate(document, answer)


class FakeGenerator:
    def __init__(self, events):
        self.events = events

    def generate(self, question, evidence):
        self.events.append(("generate", question, evidence))
        return "The library closes at six."


def test_validate_endpoint_returns_sentence_results(monkeypatch):
    fake_validator = FakeValidator()
    monkeypatch.setattr(api, "load_response_validator", lambda: fake_validator)
    previous_validator = api.app.state.response_validator
    api.app.state.response_validator = None

    try:
        with TestClient(api.app) as client:
            response = client.post(
                "/api/validate",
                json={"document": "Source evidence.", "answer": "Claim."},
            )
    finally:
        api.app.state.response_validator = previous_validator

    assert response.status_code == 200
    assert response.json()["sentences"][0]["verdict"] == "supported"
    assert response.json()["sentences"][0]["evidence"][0]["text"] == "Source evidence."


def test_ask_endpoint_retrieves_generates_then_validates(monkeypatch):
    fake_validator = FakeAskValidator()
    fake_generator = FakeGenerator(fake_validator.events)
    monkeypatch.setattr(api, "load_response_validator", lambda: fake_validator)
    monkeypatch.setattr(api, "load_answer_generator", lambda: fake_generator)
    previous_validator = api.app.state.response_validator
    previous_generator = api.app.state.answer_generator
    api.app.state.response_validator = None
    api.app.state.answer_generator = None

    try:
        with TestClient(api.app) as client:
            response = client.post(
                "/api/ask",
                json={
                    "document": "The library closes at six.",
                    "question": "When does the library close?",
                },
            )
    finally:
        api.app.state.response_validator = previous_validator
        api.app.state.answer_generator = previous_generator

    assert response.status_code == 200
    assert response.json()["answer"] == "The library closes at six."
    assert response.json()["evidence"][0]["text"] == "The library closes at six."
    assert response.json()["validation"]["sentences"][0]["verdict"] == "supported"
    assert [event[0] for event in fake_validator.events] == [
        "retrieve_index",
        "retrieve",
        "generate",
        "validate",
    ]


def test_ask_endpoint_requires_gemini_key_before_loading_models(monkeypatch):
    def missing_key():
        raise GenerationConfigurationError("GEMINI_API_KEY is not set.")

    def unexpected_model_load():
        raise AssertionError("Models must not load without a Gemini API key.")

    monkeypatch.setattr(api, "load_answer_generator", missing_key)
    monkeypatch.setattr(api, "load_response_validator", unexpected_model_load)
    previous_validator = api.app.state.response_validator
    previous_generator = api.app.state.answer_generator
    api.app.state.response_validator = None
    api.app.state.answer_generator = None

    try:
        with TestClient(api.app) as client:
            response = client.post(
                "/api/ask",
                json={"document": "Source.", "question": "Question?"},
            )
    finally:
        api.app.state.response_validator = previous_validator
        api.app.state.answer_generator = previous_generator

    assert response.status_code == 503
    assert response.json()["detail"] == "GEMINI_API_KEY is not set."


def test_validate_endpoint_rejects_empty_input_without_loading_models(monkeypatch):
    def unexpected_model_load():
        raise AssertionError("Models must not load for invalid input.")

    monkeypatch.setattr(api, "load_response_validator", unexpected_model_load)
    previous_validator = api.app.state.response_validator
    api.app.state.response_validator = None

    try:
        with TestClient(api.app) as client:
            response = client.post(
                "/api/validate",
                json={"document": " ", "answer": "Claim."},
            )
    finally:
        api.app.state.response_validator = previous_validator

    assert response.status_code == 400
    assert response.json()["detail"] == "Document text must not be empty."
