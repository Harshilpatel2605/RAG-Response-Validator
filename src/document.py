from io import BytesIO
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError


def extract_document_text(filename: str, content: bytes) -> tuple[str, int | None]:
    extension = Path(filename).suffix.lower()
    if extension not in {".pdf", ".txt"}:
        raise ValueError("Only PDF and plain-text (.txt) files are supported.")
    if not content:
        raise ValueError("The uploaded file is empty.")

    if extension == ".txt":
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise ValueError("Text files must use UTF-8 encoding.") from error
        page_count = None
    else:
        try:
            reader = PdfReader(BytesIO(content))
            if reader.is_encrypted:
                raise ValueError("Password-protected PDF files are not supported.")
            page_count = len(reader.pages)
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        except PdfReadError as error:
            raise ValueError("The uploaded PDF could not be read.") from error

    if not text.strip():
        raise ValueError(
            "No readable text was found. Scanned or image-only PDFs are not supported yet."
        )

    return text.strip(), page_count
