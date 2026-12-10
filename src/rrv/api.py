from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .document import extract_document_text


class DocumentUploadResponse(BaseModel):
    filename: str
    text: str
    char_count: int
    word_count: int
    page_count: int | None


app = FastAPI(title="RAG Response Validator")
UI_FILE = Path(__file__).resolve().parents[2] / "ui" / "index.html"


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
