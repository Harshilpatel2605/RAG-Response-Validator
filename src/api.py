import asyncio
import logging
from collections import OrderedDict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from time import monotonic, perf_counter
from typing import Callable, Literal
from uuid import UUID, uuid4

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from .document import extract_document_text
from .generate import (
    AnswerGenerationError,
    GenerationConfigurationError,
    load_answer_generator,
)
from .retrieve import ChunkRetriever
from .validate import (
    ValidationProgressStage,
    load_response_validator,
)

DOCUMENT_CACHE_TTL_SECONDS = 30 * 60
DOCUMENT_CACHE_MAX_ENTRIES = 10


ProgressStage = Literal[
    "preparing",
    "loading_gemini",
    "loading_models",
    "retrieving",
    "generating",
    "checking",
]
PROGRESS_MESSAGES: dict[ProgressStage, str] = {
    "preparing": "Preparing your request…",
    "loading_gemini": "Connecting to Gemini…",
    "loading_models": "Loading local validation models…",
    "retrieving": "Retrieving relevant evidence…",
    "generating": "Generating an answer with Gemini…",
    "checking": "Checking answer support…",
}


class DocumentUploadResponse(BaseModel):
    document_id: UUID
    filename: str
    text: str
    char_count: int
    word_count: int
    page_count: int | None


class ValidationRequest(BaseModel):
    document: str | None = None
    document_id: UUID | None = None
    answer: str
    request_id: UUID | None = None


class AskRequest(BaseModel):
    document: str | None = None
    document_id: UUID | None = None
    question: str
    request_id: UUID | None = None


class ProgressResponse(BaseModel):
    stage: ProgressStage
    message: str


class DocumentIndexStatusResponse(BaseModel):
    status: Literal["indexing", "ready", "failed"]
    message: str


class EvidenceResponse(BaseModel):
    chunk_index: int
    text: str
    retrieval_score: float
    semantic_similarity: float | None
    bm25_score: float | None
    start: int | None = None
    end: int | None = None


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


@dataclass
class CachedDocument:
    text: str
    retriever: ChunkRetriever | None
    expires_at: float
    status: Literal["indexing", "ready", "failed"]
    indexing_error: str | None = None
    index_ready: asyncio.Event = field(default_factory=asyncio.Event)


logger = logging.getLogger("uvicorn.error")
UI_FILE = Path(__file__).resolve().parents[1] / "ui" / "index.html"


async def _warm_models(application: FastAPI) -> None:
    started_at = perf_counter()
    logger.info(
        "[rrv] Model warmup started: Gemini and validation models loading concurrently."
    )
    generator_result, validator_result = await asyncio.gather(
        run_in_threadpool(load_answer_generator),
        run_in_threadpool(load_response_validator),
        return_exceptions=True,
    )

    if isinstance(generator_result, BaseException):
        if not isinstance(generator_result, Exception):
            raise generator_result
        error = str(generator_result) or type(generator_result).__name__
        application.state.answer_generator_error = error
        if isinstance(generator_result, GenerationConfigurationError):
            logger.warning("[rrv] Gemini is unavailable: %s", error)
        else:
            logger.error("[rrv] Gemini initialization failed: %s", error)
    else:
        application.state.answer_generator = generator_result
        application.state.answer_generator_error = None

    if isinstance(validator_result, BaseException):
        if not isinstance(validator_result, Exception):
            raise validator_result
        error = str(validator_result) or type(validator_result).__name__
        application.state.response_validator_error = error
        logger.error("[rrv] Validation model initialization failed: %s", error)
    else:
        application.state.response_validator = validator_result
        application.state.response_validator_error = None

    logger.info(
        "[rrv] Model warmup finished in %.2fs: Gemini=%s validation_models=%s.",
        perf_counter() - started_at,
        (
            "ready"
            if application.state.answer_generator is not None
            else "unavailable"
        ),
        (
            "ready"
            if application.state.response_validator is not None
            else "failed"
        ),
    )


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    application.state.answer_generator = None
    application.state.answer_generator_error = None
    application.state.response_validator = None
    application.state.response_validator_error = None
    warmup_task = asyncio.create_task(_warm_models(application))
    application.state.model_warmup_task = warmup_task
    cleanup_task = asyncio.create_task(_expire_document_cache(application))
    try:
        yield
    finally:
        cleanup_task.cancel()
        try:
            await cleanup_task
        except asyncio.CancelledError:
            pass
        if not warmup_task.done():
            warmup_task.cancel()
        try:
            await warmup_task
        except asyncio.CancelledError:
            pass
        application.state.model_warmup_task = None
        with application.state.document_cache_lock:
            cached_documents = list(application.state.document_cache.values())
            application.state.document_cache.clear()
            for cached in cached_documents:
                _mark_document_index_failed(
                    cached,
                    "The server is shutting down; upload the document again.",
                )


app = FastAPI(title="RAG Response Validator", lifespan=lifespan)
app.state.answer_generator = None
app.state.answer_generator_error = None
app.state.response_validator = None
app.state.response_validator_error = None
app.state.model_warmup_task = None
app.state.validation_lock = asyncio.Lock()
app.state.progress_states = {}
app.state.progress_lock = Lock()
app.state.document_cache: OrderedDict[UUID, CachedDocument] = OrderedDict()
app.state.document_cache_lock = Lock()


class ProgressAccessLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if record.name != "uvicorn.access" or not isinstance(args, tuple):
            return True
        if len(args) < 5:
            return True

        method, path, status_code = args[1], args[2], args[4]
        return not (
            method == "GET"
            and isinstance(path, str)
            and (
                path.startswith("/api/progress/")
                or (
                    path.startswith("/api/documents/")
                    and path.endswith("/status")
                )
            )
            and status_code == 200
        )


logging.getLogger("uvicorn.access").addFilter(ProgressAccessLogFilter())


def _set_progress(
    app: FastAPI, request_id: UUID | None, stage: ProgressStage
) -> None:
    if request_id is None:
        return
    with app.state.progress_lock:
        app.state.progress_states[request_id] = stage


def _clear_progress(app: FastAPI, request_id: UUID | None) -> None:
    if request_id is None:
        return
    with app.state.progress_lock:
        app.state.progress_states.pop(request_id, None)


def _purge_expired_documents(app: FastAPI, now: float) -> None:
    expired_ids = [
        document_id
        for document_id, cached in app.state.document_cache.items()
        if cached.expires_at <= now
    ]
    for document_id in expired_ids:
        cached = app.state.document_cache.pop(document_id)
        _mark_document_index_failed(cached, "The temporary document index expired.")


def _mark_document_index_failed(cached: CachedDocument, message: str) -> None:
    if cached.status == "indexing":
        cached.indexing_error = message
        cached.status = "failed"
        cached.index_ready.set()


async def _expire_document_cache(app: FastAPI) -> None:
    while True:
        await asyncio.sleep(60)
        with app.state.document_cache_lock:
            _purge_expired_documents(app, monotonic())


def _cache_document(
    app: FastAPI, document: str, retriever: ChunkRetriever | None = None
) -> UUID:
    now = monotonic()
    document_id = uuid4()
    with app.state.document_cache_lock:
        _purge_expired_documents(app, now)
        app.state.document_cache[document_id] = CachedDocument(
            text=document,
            retriever=retriever,
            expires_at=now + DOCUMENT_CACHE_TTL_SECONDS,
            status="ready" if retriever is not None else "indexing",
        )
        if retriever is not None:
            app.state.document_cache[document_id].index_ready.set()
        while len(app.state.document_cache) > DOCUMENT_CACHE_MAX_ENTRIES:
            _, evicted = app.state.document_cache.popitem(last=False)
            _mark_document_index_failed(
                evicted,
                "The temporary document index was evicted from the server cache.",
            )
    return document_id


def _get_cached_document(app: FastAPI, document_id: UUID) -> CachedDocument | None:
    now = monotonic()
    with app.state.document_cache_lock:
        _purge_expired_documents(app, now)
        cached = app.state.document_cache.get(document_id)
        if cached is not None:
            app.state.document_cache.move_to_end(document_id)
        return cached


def _resolve_document(
    app: FastAPI, document: str | None, document_id: UUID | None
) -> tuple[str, CachedDocument | None]:
    if document_id is not None:
        cached = _get_cached_document(app, document_id)
        if cached is None:
            raise HTTPException(
                status_code=404,
                detail="This document's temporary index expired or is unavailable. Re-upload it to continue.",
            )
        return cached.text, cached
    if document is None or not document.strip():
        raise HTTPException(status_code=400, detail="Document text must not be empty.")
    return document, None


async def _build_document_index(app: FastAPI, document_id: UUID) -> None:
    cached = _get_cached_document(app, document_id)
    if cached is None:
        return

    started_at = perf_counter()
    logger.info("[rrv] Background document indexing started.")
    try:
        await _wait_for_model_warmup(app)
        async with app.state.validation_lock:
            with app.state.document_cache_lock:
                if app.state.document_cache.get(document_id) is not cached:
                    return

            validator = app.state.response_validator
            if validator is None:
                error = app.state.response_validator_error or "Models are unavailable."
                raise RuntimeError(f"Local validation models failed to load: {error}")
            retriever = await run_in_threadpool(
                validator.create_retriever,
                cached.text,
            )

        with app.state.document_cache_lock:
            if app.state.document_cache.get(document_id) is not cached:
                return
            cached.retriever = retriever
            cached.status = "ready"
            cached.index_ready.set()
        logger.info(
            "[rrv] Background document index ready: chunks=%d elapsed=%.2fs.",
            len(retriever.chunks),
            perf_counter() - started_at,
        )
    except Exception as error:
        message = str(error) or type(error).__name__
        with app.state.document_cache_lock:
            if app.state.document_cache.get(document_id) is cached:
                cached.indexing_error = message
                cached.status = "failed"
                cached.index_ready.set()
        logger.exception(
            "[rrv] Background document indexing failed after %.2fs: %s.",
            perf_counter() - started_at,
            message,
        )


async def _require_document_index(
    app: FastAPI, cached: CachedDocument
) -> ChunkRetriever:
    await cached.index_ready.wait()
    if cached.status == "failed":
        raise HTTPException(
            status_code=503,
            detail=f"Document indexing failed: {cached.indexing_error or 'unknown error'}",
        )
    if cached.retriever is None:
        raise HTTPException(
            status_code=503,
            detail="The document index is not available. Please re-upload the document.",
        )
    return cached.retriever


async def _wait_for_model_warmup(app: FastAPI) -> None:
    warmup_task = app.state.model_warmup_task
    if warmup_task is not None:
        await warmup_task


def _validation_progress_callback(
    app: FastAPI, request_id: UUID | None
) -> Callable[[ValidationProgressStage], None]:
    def report(stage: ValidationProgressStage) -> None:
        _set_progress(app, request_id, stage)

    return report


@app.get("/", include_in_schema=False)
async def home() -> FileResponse:
    return FileResponse(UI_FILE)


@app.get(
    "/api/progress/{request_id}",
    response_model=ProgressResponse,
    include_in_schema=False,
)
async def get_progress(request_id: UUID, request: Request) -> ProgressResponse:
    with request.app.state.progress_lock:
        stage = request.app.state.progress_states.get(request_id)
    if stage is None:
        raise HTTPException(status_code=404, detail="No active request progress.")
    return ProgressResponse(stage=stage, message=PROGRESS_MESSAGES[stage])


@app.get(
    "/api/documents/{document_id}/status",
    response_model=DocumentIndexStatusResponse,
    include_in_schema=False,
)
async def get_document_index_status(
    document_id: UUID, request: Request
) -> DocumentIndexStatusResponse:
    cached = _get_cached_document(request.app, document_id)
    if cached is None:
        raise HTTPException(
            status_code=404,
            detail="This document's temporary index expired or is unavailable. Re-upload it to continue.",
        )
    if cached.status == "ready":
        message = "Document index ready."
    elif cached.status == "failed":
        message = (
            f"Document indexing failed: {cached.indexing_error or 'unknown error'}"
        )
    else:
        message = "Text extracted. Preparing the search index…"
    return DocumentIndexStatusResponse(
        status=cached.status,
        message=message,
    )


@app.post("/api/documents", response_model=DocumentUploadResponse)
async def upload_document(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
) -> DocumentUploadResponse:
    started_at = perf_counter()
    logger.info("[rrv] Document upload started.")
    try:
        content = await file.read()
        text, page_count = extract_document_text(file.filename or "", content)
    except ValueError as error:
        logger.warning("[rrv] Document extraction rejected: %s", error)
        raise HTTPException(status_code=400, detail=str(error)) from error
    finally:
        await file.close()

    word_count = len(text.split())
    logger.info(
        "[rrv] Document extracted: chars=%d words=%d pages=%s elapsed=%.2fs.",
        len(text),
        word_count,
        page_count if page_count is not None else "n/a",
        perf_counter() - started_at,
    )

    document_id = _cache_document(request.app, text)
    background_tasks.add_task(_build_document_index, request.app, document_id)
    return DocumentUploadResponse(
        document_id=document_id,
        filename=file.filename or "uploaded document",
        text=text,
        char_count=len(text),
        word_count=word_count,
        page_count=page_count,
    )


@app.post("/api/validate", response_model=ValidationResponse)
async def validate_response(
    payload: ValidationRequest, request: Request
) -> ValidationResponse:
    started_at = perf_counter()
    logger.info("[rrv] Answer validation request started.")
    document, cached_document = _resolve_document(
        request.app,
        payload.document,
        payload.document_id,
    )
    if not payload.answer.strip():
        logger.warning("[rrv] Validation rejected: answer text is empty.")
        raise HTTPException(status_code=400, detail="Answer text must not be empty.")

    _set_progress(request.app, payload.request_id, "preparing")
    try:
        await _wait_for_model_warmup(request.app)
        cached_retriever = (
            await _require_document_index(request.app, cached_document)
            if cached_document is not None
            else None
        )
        async with request.app.state.validation_lock:
            validator = request.app.state.response_validator
            if validator is None:
                error = request.app.state.response_validator_error
                if error is not None:
                    raise HTTPException(
                        status_code=503,
                        detail=f"Local validation models failed to load: {error}",
                    )
                logger.info("[rrv] Loading local validation models.")
                _set_progress(request.app, payload.request_id, "loading_models")
                validator = await run_in_threadpool(load_response_validator)
                request.app.state.response_validator = validator
            try:
                result = await run_in_threadpool(
                    validator.validate,
                    document,
                    payload.answer,
                    retriever=cached_retriever,
                    progress_callback=_validation_progress_callback(
                        request.app, payload.request_id
                    ),
                )
            except ValueError as error:
                logger.warning("[rrv] Answer validation failed: %s", error)
                raise HTTPException(status_code=400, detail=str(error)) from error

        response = ValidationResponse(**result)
        supported = sum(item.verdict == "supported" for item in response.sentences)
        logger.info(
            "[rrv] Answer validation complete: sentences=%d supported=%d "
            "unsupported=%d elapsed=%.2fs.",
            len(response.sentences),
            supported,
            len(response.sentences) - supported,
            perf_counter() - started_at,
        )
        return response
    finally:
        _clear_progress(request.app, payload.request_id)


@app.post("/api/ask", response_model=AskResponse)
async def ask_question(payload: AskRequest, request: Request) -> AskResponse:
    started_at = perf_counter()
    logger.info("[rrv] Question request started.")
    document, cached_document = _resolve_document(
        request.app,
        payload.document,
        payload.document_id,
    )
    if not payload.question.strip():
        logger.warning("[rrv] Question request rejected: question text is empty.")
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    _set_progress(request.app, payload.request_id, "preparing")
    try:
        await _wait_for_model_warmup(request.app)
        cached_retriever = (
            await _require_document_index(request.app, cached_document)
            if cached_document is not None
            else None
        )
        async with request.app.state.validation_lock:
            generator = request.app.state.answer_generator
            if generator is None:
                error = request.app.state.answer_generator_error
                if error is not None:
                    logger.error("[rrv] Gemini initialization unavailable: %s", error)
                    raise HTTPException(status_code=503, detail=error)
                generator_started_at = perf_counter()
                logger.info("[rrv] Initializing Gemini client.")
                _set_progress(request.app, payload.request_id, "loading_gemini")
                try:
                    generator = await run_in_threadpool(load_answer_generator)
                except GenerationConfigurationError as error:
                    logger.error("[rrv] Gemini configuration failed: %s", error)
                    raise HTTPException(status_code=503, detail=str(error)) from error
                request.app.state.answer_generator = generator
                logger.info(
                    "[rrv] Gemini client ready in %.2fs.",
                    perf_counter() - generator_started_at,
                )

            validator = request.app.state.response_validator
            if validator is None:
                error = request.app.state.response_validator_error
                if error is not None:
                    raise HTTPException(
                        status_code=503,
                        detail=f"Local validation models failed to load: {error}",
                    )
                logger.info("[rrv] Loading local validation models.")
                _set_progress(request.app, payload.request_id, "loading_models")
                validator = await run_in_threadpool(load_response_validator)
                request.app.state.response_validator = validator

            try:
                logger.info("[rrv] Retrieving passages for the question.")
                _set_progress(request.app, payload.request_id, "retrieving")
                retrieval_started_at = perf_counter()
                retriever = cached_retriever
                if retriever is None:
                    index_started_at = perf_counter()
                    retriever = await run_in_threadpool(
                        validator.create_retriever,
                        document,
                    )
                    logger.info(
                        "[rrv] Request document index built: chunks=%d elapsed=%.2fs.",
                        len(retriever.chunks),
                        perf_counter() - index_started_at,
                    )
                evidence = await run_in_threadpool(
                    validator.retrieve_evidence,
                    retriever,
                    payload.question,
                )
                logger.info(
                    "[rrv] Question retrieval returned %d passage(s) elapsed=%.2fs.",
                    len(evidence),
                    perf_counter() - retrieval_started_at,
                )
                if not evidence:
                    logger.warning(
                        "[rrv] Question request stopped: no relevant passages found."
                    )
                    raise HTTPException(
                        status_code=422,
                        detail="No relevant evidence was found in the document for this question.",
                    )

                logger.info("[rrv] Sending question and passages to Gemini.")
                _set_progress(request.app, payload.request_id, "generating")
                generation_started_at = perf_counter()
                try:
                    answer = await run_in_threadpool(
                        generator.generate,
                        payload.question,
                        [item["text"] for item in evidence],
                    )
                except AnswerGenerationError as error:
                    logger.error(
                        "[rrv] Gemini generation failed after %.2fs: %s",
                        perf_counter() - generation_started_at,
                        error,
                    )
                    raise
                logger.info(
                    "[rrv] Gemini generation completed: chars=%d elapsed=%.2fs.",
                    len(answer),
                    perf_counter() - generation_started_at,
                )
                validation_started_at = perf_counter()
                validation_result = await run_in_threadpool(
                    validator.validate,
                    document,
                    answer,
                    retriever=retriever,
                    progress_callback=_validation_progress_callback(
                        request.app, payload.request_id
                    ),
                )
                logger.info(
                    "[rrv] Generated answer validation finished: sentences=%d elapsed=%.2fs.",
                    len(validation_result["sentences"]),
                    perf_counter() - validation_started_at,
                )
            except ValueError as error:
                logger.warning("[rrv] Question request failed: %s", error)
                raise HTTPException(status_code=400, detail=str(error)) from error
            except AnswerGenerationError as error:
                raise HTTPException(status_code=502, detail=str(error)) from error

        validation = ValidationResponse(**validation_result)
        supported = sum(item.verdict == "supported" for item in validation.sentences)
        logger.info(
            "[rrv] Question request complete: passages=%d sentences=%d supported=%d "
            "unsupported=%d elapsed=%.2fs.",
            len(evidence),
            len(validation.sentences),
            supported,
            len(validation.sentences) - supported,
            perf_counter() - started_at,
        )
        return AskResponse(
            question=payload.question,
            answer=answer,
            evidence=evidence,
            validation=validation,
        )
    finally:
        _clear_progress(request.app, payload.request_id)
