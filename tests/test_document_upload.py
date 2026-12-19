import asyncio
import logging
import uuid
from io import BytesIO

import pytest
from fastapi import BackgroundTasks
from starlette.requests import Request
from starlette.datastructures import UploadFile
from fastapi.testclient import TestClient

from src import api
from src.api import app
from src.retrieve import ChunkRetriever


client = TestClient(app)


class FakeUploadValidator:
    def __init__(self):
        self.indexed_documents = []

    def create_retriever(self, document):
        self.indexed_documents.append(document)
        return ChunkRetriever([document], mode="bm25")


@pytest.fixture(autouse=True)
def isolate_upload_cache():
    previous_validator = app.state.response_validator
    validator = FakeUploadValidator()
    app.state.response_validator = validator
    with app.state.document_cache_lock:
        app.state.document_cache.clear()
    yield validator
    app.state.response_validator = previous_validator
    with app.state.document_cache_lock:
        app.state.document_cache.clear()


def test_home_serves_upload_page():
    response = client.get("/")

    assert response.status_code == 200
    assert '<span class="brand-name">RAG Response Validator</span>' in response.text
    assert "Make every Response Traceable." in response.text
    assert "Generate or review" in response.text
    assert (
        "Your question and retrieved passages are sent to Google for Gemini; "
        "validation runs locally."
    ) in response.text
    assert "Generate answer" in response.text
    assert "Statement review" in response.text
    assert "Passages used to generate this answer" in response.text
    assert 'id="ask-verdicts"' in response.text
    assert ">Validate an answer</button>" in response.text
    assert "Validate answer" in response.text
    assert "Document workspace" not in response.text
    assert ">RRV<" not in response.text
    assert 'class="step-index" aria-hidden="true">01</span>' in response.text
    assert 'class="step-index" aria-hidden="true">02</span>' in response.text
    assert 'id="ask-tab"' in response.text
    assert 'id="check-tab"' in response.text
    assert 'id="source-match-nav"' in response.text
    assert 'id="source-match-count"' in response.text
    assert 'id="source-match-next"' in response.text
    assert (
        'id="upload-button" class="primary-button" type="submit" disabled'
        in response.text
    )
    assert ".source-empty[hidden]" in response.text
    assert 'id="ask-progress"' in response.text
    assert 'id="check-progress"' in response.text
    assert response.text.count(
        'class="progress-spinner" aria-hidden="true"'
    ) == 3
    assert "role=\"progressbar\"" not in response.text
    assert 'class="progress-label">Preparing request…</p>' in response.text
    assert "Click a sentence to pin its supporting text." in response.text


def make_text_pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n"
        + stream
        + b"\nendstream",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{index} 0 obj\n".encode("ascii"))
        pdf.extend(obj)
        pdf.extend(b"\nendobj\n")

    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(pdf)


def test_upload_plain_text_extracts_utf8_content(caplog):
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    response = client.post(
        "/api/documents",
        files={"file": ("notes.txt", b"First line.\nSecond line.", "text/plain")},
    )

    assert response.status_code == 200
    data = response.json()
    assert uuid.UUID(data["document_id"])
    assert data == {
        "document_id": data["document_id"],
        "filename": "notes.txt",
        "text": "First line.\nSecond line.",
        "char_count": 24,
        "word_count": 4,
        "page_count": None,
    }
    cached = api._get_cached_document(app, uuid.UUID(data["document_id"]))
    assert cached is not None
    assert cached.text == "First line.\nSecond line."
    assert cached.retriever.chunks == ("First line.\nSecond line.",)
    assert "[rrv] Document extracted: chars=24 words=4" in caplog.text
    assert "First line." not in caplog.text


def test_upload_returns_extracted_text_before_background_indexing(
    monkeypatch, isolate_upload_cache
):
    monkeypatch.setattr(
        api,
        "extract_document_text",
        lambda filename, content: ("Extracted source text.", None),
    )
    request = Request({"type": "http", "app": app})
    upload = UploadFile(
        file=BytesIO(b"raw source"),
        filename="notes.txt",
    )
    background_tasks = BackgroundTasks()

    response = asyncio.run(
        api.upload_document(request, background_tasks, upload)
    )
    cached = api._get_cached_document(app, response.document_id)

    assert response.text == "Extracted source text."
    assert cached is not None
    assert cached.status == "indexing"
    assert isolate_upload_cache.indexed_documents == []
    assert len(background_tasks.tasks) == 1
    status = client.get(f"/api/documents/{response.document_id}/status")
    assert status.json() == {
        "status": "indexing",
        "message": "Text extracted. Preparing the search index…",
    }

    asyncio.run(background_tasks())

    assert cached.status == "ready"
    assert isolate_upload_cache.indexed_documents == ["Extracted source text."]
    assert client.get(
        f"/api/documents/{response.document_id}/status"
    ).json()["status"] == "ready"


def test_upload_pdf_extracts_text_and_page_count():
    response = client.post(
        "/api/documents",
        files={"file": ("source.pdf", make_text_pdf("PDF source text"), "application/pdf")},
    )

    assert response.status_code == 200
    assert response.json()["text"] == "PDF source text"
    assert response.json()["page_count"] == 1
    assert response.json()["document_id"]


def test_upload_rejects_unsupported_file_type():
    response = client.post(
        "/api/documents",
        files={"file": ("source.docx", b"not supported", "application/octet-stream")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Only PDF and plain-text (.txt) files are supported."


def test_upload_rejects_text_without_readable_content():
    response = client.post(
        "/api/documents",
        files={"file": ("empty.txt", b" \n\t", "text/plain")},
    )

    assert response.status_code == 400
    assert "No readable text was found" in response.json()["detail"]


def test_upload_rejects_malformed_pdf():
    response = client.post(
        "/api/documents",
        files={"file": ("broken.pdf", b"not a PDF", "application/pdf")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "The uploaded PDF could not be read."
