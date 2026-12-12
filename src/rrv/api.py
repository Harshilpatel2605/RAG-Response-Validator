import asyncio
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from .document import extract_document_text
from .generate import (
    AnswerGenerationError,
    GenerationConfigurationError,
    load_answer_generator,
)
from .validate import load_response_validator


class DocumentUploadResponse(BaseModel):
    filename: str
    text: str
    char_count: int
    word_count: int
    page_count: int | None


class ValidationRequest(BaseModel):
    document: str
    answer: str


class AskRequest(BaseModel):
    document: str
    question: str


class EvidenceResponse(BaseModel):
    chunk_index: int
    text: str
    retrieval_score: float
    dense_similarity: float | None
    bm25_score: float | None


class SentenceValidationResponse(BaseModel):
    sentence: str
    verdict: Literal["supported", "unsupported"]
    support_score: float
    reason: str | None
    evidence: list[EvidenceResponse]


class ValidationResponse(BaseModel):
    thresholds: dict[str, float | None]
    sentences: list[SentenceValidationResponse]


class AskResponse(BaseModel):
    question: str
    answer: str
    evidence: list[EvidenceResponse]
    validation: ValidationResponse


app = FastAPI(title="RAG Response Validator")
UI_FILE = Path(__file__).resolve().parents[2] / "ui" / "index.html"
app.state.response_validator = None
app.state.answer_generator = None
app.state.validation_lock = asyncio.Lock()


@app.get("/", include_in_schema=False)
async def home() -> FileResponse:
    return FileResponse(UI_FILE)


@app.post("/api/documents", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)) -> DocumentUploadResponse:
    try:
        content = await file.read()
        text, page_count = extract_document_text(file.filename or "", content)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    finally:
        await file.close()

    return DocumentUploadResponse(
        filename=file.filename or "uploaded document",
        text=text,
        char_count=len(text),
        word_count=len(text.split()),
        page_count=page_count,
    )


@app.post("/api/validate", response_model=ValidationResponse)
async def validate_response(
    payload: ValidationRequest, request: Request
) -> ValidationResponse:
    if not payload.document.strip():
        raise HTTPException(status_code=400, detail="Document text must not be empty.")
    if not payload.answer.strip():
        raise HTTPException(status_code=400, detail="Answer text must not be empty.")

    async with request.app.state.validation_lock:
        validator = request.app.state.response_validator
        if validator is None:
            validator = await run_in_threadpool(load_response_validator)
            request.app.state.response_validator = validator
        try:
            result = await run_in_threadpool(
                validator.validate,
                payload.document,
                payload.answer,
            )
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    return ValidationResponse(**result)


@app.post("/api/ask", response_model=AskResponse)
async def ask_question(payload: AskRequest, request: Request) -> AskResponse:
    if not payload.document.strip():
        raise HTTPException(status_code=400, detail="Document text must not be empty.")
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    async with request.app.state.validation_lock:
        generator = request.app.state.answer_generator
        if generator is None:
            try:
                generator = await run_in_threadpool(load_answer_generator)
            except GenerationConfigurationError as error:
                raise HTTPException(status_code=503, detail=str(error)) from error
            request.app.state.answer_generator = generator

        validator = request.app.state.response_validator
        if validator is None:
            validator = await run_in_threadpool(load_response_validator)
            request.app.state.response_validator = validator

        try:
            retriever = await run_in_threadpool(
                validator.create_retriever,
                payload.document,
            )
            evidence = await run_in_threadpool(
                validator.retrieve_evidence,
                retriever,
                payload.question,
            )
            if not evidence:
                raise HTTPException(
                    status_code=422,
                    detail="No relevant evidence was found in the document for this question.",
                )

            answer = await run_in_threadpool(
                generator.generate,
                payload.question,
                [item["text"] for item in evidence],
            )
            validation_result = await run_in_threadpool(
                validator.validate,
                payload.document,
                answer,
                retriever=retriever,
            )
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except AnswerGenerationError as error:
            raise HTTPException(status_code=502, detail=str(error)) from error

    return AskResponse(
        question=payload.question,
        answer=answer,
        evidence=evidence,
        validation=ValidationResponse(**validation_result),
    )
