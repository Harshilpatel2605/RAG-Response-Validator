import asyncio
import logging
from threading import Barrier, Event
from time import monotonic
from uuid import uuid4

from fastapi.testclient import TestClient

from src.rrv import api
from src.rrv.generate import GenerationConfigurationError


class FakeValidator:
    def __init__(self):
        self.progress_stages = []
        self.received_retriever = None

    def validate(
        self, document, answer, *, retriever=None, progress_callback=None
    ):
        self.received_retriever = retriever
        if progress_callback is not None:
            progress_callback("retrieving")
            self.progress_stages.append("retrieving")
            progress_callback("checking")
            self.progress_stages.append("checking")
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
                            "semantic_similarity": 0.9,
                            "bm25_score": 1.0,
                        }
                    ],
                }
            ],
        }


class FakeAskValidator(FakeValidator):
    def __init__(self):
        super().__init__()
        self.events = []

    def create_retriever(self, document):
        retriever = FakeRetriever(document)
        self.events.append(("retrieve_index", document))
        return retriever

    def retrieve_evidence(self, retriever, question):
        self.events.append(("retrieve", retriever, question))
        return [
            {
                "chunk_index": 0,
                "text": "The library closes at six.",
                "retrieval_score": 0.03,
                "semantic_similarity": 0.9,
                "bm25_score": 1.0,
            }
        ]

    def validate(
        self, document, answer, *, retriever=None, progress_callback=None
    ):
        self.events.append(("validate", document, answer, retriever))
        return super().validate(
            document,
            answer,
            progress_callback=progress_callback,
        )


class FakeGenerator:
    def __init__(self, events):
        self.events = events

    def generate(self, question, evidence):
        self.events.append(("generate", question, evidence))
        return "The library closes at six."


class FakeRetriever:
    def __init__(self, document):
        self.chunks = (document,)


def test_startup_loads_generator_and_validator_concurrently(monkeypatch):
    startup_barrier = Barrier(2)
    fake_generator = object()
    fake_validator = object()

    def load_generator():
        startup_barrier.wait(timeout=5)
        return fake_generator

    def load_validator():
        startup_barrier.wait(timeout=5)
        return fake_validator

    monkeypatch.setattr(api, "load_answer_generator", load_generator)
    monkeypatch.setattr(api, "load_response_validator", load_validator)
    previous_generator = api.app.state.answer_generator
    previous_validator = api.app.state.response_validator
    previous_generator_error = api.app.state.answer_generator_error
    previous_validator_error = api.app.state.response_validator_error
    api.app.state.answer_generator = None
    api.app.state.response_validator = None

    try:
        asyncio.run(api._warm_models(api.app))
        assert api.app.state.answer_generator is fake_generator
        assert api.app.state.response_validator is fake_validator
    finally:
        api.app.state.answer_generator = previous_generator
        api.app.state.response_validator = previous_validator
        api.app.state.answer_generator_error = previous_generator_error
        api.app.state.response_validator_error = previous_validator_error


def test_startup_continues_when_gemini_configuration_is_missing(monkeypatch):
    fake_validator = object()

    def missing_generator_configuration():
        raise GenerationConfigurationError("GEMINI_API_KEY is not set.")

    monkeypatch.setattr(
        api,
        "load_answer_generator",
        missing_generator_configuration,
    )
    monkeypatch.setattr(api, "load_response_validator", lambda: fake_validator)
    previous_generator = api.app.state.answer_generator
    previous_validator = api.app.state.response_validator
    previous_generator_error = api.app.state.answer_generator_error
    previous_validator_error = api.app.state.response_validator_error
    api.app.state.answer_generator = None
    api.app.state.response_validator = None

    try:
        asyncio.run(api._warm_models(api.app))
        assert api.app.state.answer_generator is None
        assert api.app.state.response_validator is fake_validator
    finally:
        api.app.state.answer_generator = previous_generator
        api.app.state.response_validator = previous_validator
        api.app.state.answer_generator_error = previous_generator_error
        api.app.state.response_validator_error = previous_validator_error


def test_ui_is_served_while_models_warm_in_background(monkeypatch):
    loaders_started = Barrier(2)
    finish_loading = Event()

    def wait_for_finish():
        loaders_started.wait(timeout=5)
        if not finish_loading.wait(timeout=5):
            raise TimeoutError("Test warmup was not released.")
        return object()

    monkeypatch.setattr(api, "load_answer_generator", wait_for_finish)
    monkeypatch.setattr(api, "load_response_validator", wait_for_finish)

    try:
        with TestClient(api.app) as client:
            assert client.get("/").status_code == 200
            assert not api.app.state.model_warmup_task.done()
            finish_loading.set()
    finally:
        finish_loading.set()


def test_document_cache_expires_old_entries_and_evicts_lru_entries():
    with api.app.state.document_cache_lock:
        previous_cache = api.app.state.document_cache.copy()
        api.app.state.document_cache.clear()
    try:
        expired_id = api._cache_document(api.app, "expired source", object())
        with api.app.state.document_cache_lock:
            api.app.state.document_cache[expired_id].expires_at = monotonic() - 1
        assert api._get_cached_document(api.app, expired_id) is None

        document_ids = [
            api._cache_document(api.app, f"source {index}", object())
            for index in range(api.DOCUMENT_CACHE_MAX_ENTRIES + 1)
        ]
        assert api._get_cached_document(api.app, document_ids[0]) is None
        assert api._get_cached_document(api.app, document_ids[-1]) is not None
    finally:
        with api.app.state.document_cache_lock:
            api.app.state.document_cache.clear()
            api.app.state.document_cache.update(previous_cache)


def test_validate_endpoint_reuses_the_uploaded_document_index():
    document = "Source evidence."
    fake_validator = FakeValidator()
    cached_retriever = object()
    document_id = api._cache_document(api.app, document, cached_retriever)
    previous_validator = api.app.state.response_validator
    api.app.state.response_validator = fake_validator

    try:
        response = TestClient(api.app).post(
            "/api/validate",
            json={
                "document_id": str(document_id),
                "answer": "Claim.",
            },
        )
    finally:
        api.app.state.response_validator = previous_validator
        with api.app.state.document_cache_lock:
            api.app.state.document_cache.pop(document_id, None)

    assert response.status_code == 200
    assert fake_validator.received_retriever is cached_retriever


def test_validate_endpoint_returns_sentence_results(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    request_id = uuid4()
    fake_validator = FakeValidator()
    monkeypatch.setattr(api, "load_response_validator", lambda: fake_validator)
    previous_validator = api.app.state.response_validator
    api.app.state.response_validator = None

    try:
        response = TestClient(api.app).post(
            "/api/validate",
            json={
                "document": "Source evidence.",
                "answer": "Claim.",
                "request_id": str(request_id),
            },
        )
    finally:
        api.app.state.response_validator = previous_validator

    assert response.status_code == 200
    assert response.json()["sentences"][0]["verdict"] == "supported"
    assert response.json()["sentences"][0]["evidence"][0]["text"] == "Source evidence."
    assert "number_check" not in response.json()["sentences"][0]
    assert "[rrv] Answer validation request started." in caplog.text
    assert "[rrv] Answer validation complete: sentences=1 supported=1" in caplog.text
    assert fake_validator.progress_stages == ["retrieving", "checking"]
    with api.app.state.progress_lock:
        assert request_id not in api.app.state.progress_states


def test_progress_endpoint_returns_current_stage():
    request_id = uuid4()
    with api.app.state.progress_lock:
        api.app.state.progress_states[request_id] = "generating"
    try:
        response = TestClient(api.app).get(f"/api/progress/{request_id}")
    finally:
        with api.app.state.progress_lock:
            api.app.state.progress_states.pop(request_id, None)

    assert response.status_code == 200
    assert response.json() == {
        "stage": "generating",
        "message": "Generating an answer with Gemini…",
    }


def test_progress_access_log_filter_only_suppresses_successful_polls():
    access_filter = api.ProgressAccessLogFilter()

    def make_record(
        method: str, path: str, status_code: int
    ) -> logging.LogRecord:
        return logging.LogRecord(
            "uvicorn.access",
            logging.INFO,
            __file__,
            1,
            '%s - "%s %s HTTP/%s" %d',
            ("127.0.0.1", method, path, "1.1", status_code),
            None,
        )

    assert not access_filter.filter(
        make_record("GET", "/api/progress/123", 200)
    )
    assert access_filter.filter(make_record("GET", "/api/progress/123", 404))
    assert access_filter.filter(make_record("POST", "/api/ask", 200))
    assert access_filter.filter(make_record("GET", "/", 200))


def test_ask_endpoint_retrieves_generates_then_validates(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    fake_validator = FakeAskValidator()
    fake_generator = FakeGenerator(fake_validator.events)
    monkeypatch.setattr(api, "load_response_validator", lambda: fake_validator)
    monkeypatch.setattr(api, "load_answer_generator", lambda: fake_generator)
    previous_validator = api.app.state.response_validator
    previous_generator = api.app.state.answer_generator
    api.app.state.response_validator = None
    api.app.state.answer_generator = None

    try:
        response = TestClient(api.app).post(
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
    assert "[rrv] Question retrieval returned 1 passage(s) elapsed=" in caplog.text
    assert "[rrv] Sending question and passages to Gemini." in caplog.text
    assert "[rrv] Gemini generation completed: chars=26 elapsed=" in caplog.text
    assert "[rrv] Generated answer validation finished: sentences=1 elapsed=" in (
        caplog.text
    )
    assert "When does the library close?" not in caplog.text
    assert "The library closes at six." not in caplog.text


def test_ask_endpoint_reuses_the_uploaded_document_index(monkeypatch):
    document = "The library closes at six."
    fake_validator = FakeAskValidator()
    fake_generator = FakeGenerator(fake_validator.events)
    cached_retriever = fake_validator.create_retriever(document)
    document_id = api._cache_document(api.app, document, cached_retriever)
    fake_validator.events.clear()
    previous_validator = api.app.state.response_validator
    previous_generator = api.app.state.answer_generator
    api.app.state.response_validator = fake_validator
    api.app.state.answer_generator = fake_generator

    try:
        response = TestClient(api.app).post(
            "/api/ask",
            json={
                "document_id": str(document_id),
                "question": "When does the library close?",
            },
        )
    finally:
        api.app.state.response_validator = previous_validator
        api.app.state.answer_generator = previous_generator
        with api.app.state.document_cache_lock:
            api.app.state.document_cache.pop(document_id, None)

    assert response.status_code == 200
    assert ("retrieve_index", document) not in fake_validator.events
    assert (
        "validate",
        document,
        "The library closes at six.",
        cached_retriever,
    ) in (
        fake_validator.events
    )


def test_ask_endpoint_rejects_an_expired_document_index():
    document_id = api._cache_document(api.app, "Source.", object())
    with api.app.state.document_cache_lock:
        api.app.state.document_cache[document_id].expires_at = monotonic() - 1

    response = TestClient(api.app).post(
        "/api/ask",
        json={
            "document_id": str(document_id),
            "question": "Question?",
        },
    )

    with api.app.state.document_cache_lock:
        api.app.state.document_cache.pop(document_id, None)
    assert response.status_code == 404
    assert "Re-upload it to continue" in response.json()["detail"]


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
        response = TestClient(api.app).post(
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
        response = TestClient(api.app).post(
            "/api/validate",
            json={"document": " ", "answer": "Claim."},
        )
    finally:
        api.app.state.response_validator = previous_validator

    assert response.status_code == 400
    assert response.json()["detail"] == "Document text must not be empty."
