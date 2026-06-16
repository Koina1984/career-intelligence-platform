"""
parser.py - PDF Resume Parser

Handles PDF upload ingestion and raw text extraction using PyMuPDF (fitz).
PyMuPDF is chosen for its speed and high-fidelity text extraction, including
proper handling of multi-column layouts and varied fonts common in resumes.
"""

import io
import fitz  # PyMuPDF
from fastapi import UploadFile, HTTPException
import logging

logger = logging.getLogger(__name__)


class ResumeParser:
    """
    Parses uploaded PDF resumes into clean plain text.
    
    Designed to handle various resume formats:
    - Single-column traditional resumes
    - Two-column modern templates
    - Mixed layout documents
    """

    SUPPORTED_MIME_TYPES = {"application/pdf", "application/x-pdf"}
    MAX_FILE_SIZE_MB = 10

    async def extract_text_from_upload(self, file: UploadFile) -> str:
        """
        Reads an uploaded PDF file and extracts all text content.

        Args:
            file: FastAPI UploadFile object from the multipart form.

        Returns:
            A single string containing all extracted text, pages
            separated by newlines.

        Raises:
            HTTPException 400: If the file is not a valid PDF or is empty.
            HTTPException 413: If the file exceeds the size limit.
            HTTPException 422: If PyMuPDF cannot parse the PDF (corrupted).
        """
        # --- Validation ---
        content_type = file.content_type or ""
        filename = file.filename or ""

        if content_type not in self.SUPPORTED_MIME_TYPES and not filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid file type '{content_type}'. Only PDF files are accepted."
            )

        raw_bytes = await file.read()

        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        size_mb = len(raw_bytes) / (1024 * 1024)
        if size_mb > self.MAX_FILE_SIZE_MB:
            raise HTTPException(
                status_code=413,
                detail=f"File size ({size_mb:.1f} MB) exceeds the {self.MAX_FILE_SIZE_MB} MB limit."
            )

        # --- Extraction ---
        try:
            text = self._extract_text_from_bytes(raw_bytes)
        except fitz.FileDataError as exc:
            logger.error("PyMuPDF failed to parse PDF: %s", exc)
            raise HTTPException(
                status_code=422,
                detail="Could not parse the PDF. The file may be corrupted or password-protected."
            ) from exc

        if not text.strip():
            raise HTTPException(
                status_code=422,
                detail=(
                    "No readable text found in the PDF. "
                    "It may be a scanned image without OCR text."
                )
            )

        logger.info("Extracted %d characters from '%s'", len(text), filename)
        return text

    def _extract_text_from_bytes(self, pdf_bytes: bytes) -> str:
        """
        Core extraction logic: opens PDF from bytes and iterates pages.

        Uses 'text' extraction mode which preserves reading order better
        than raw character position extraction.

        Args:
            pdf_bytes: Raw PDF file content as bytes.

        Returns:
            Concatenated text from all pages.
        """
        pages_text: list[str] = []

        # Open from memory stream — avoids temp file I/O
        with fitz.open(stream=io.BytesIO(pdf_bytes), filetype="pdf") as doc:
            logger.debug("PDF has %d page(s)", doc.page_count)

            for page_num, page in enumerate(doc, start=1):
                # "text" flag gives us plain text in reading order
                page_text = page.get_text("text")
                if page_text.strip():
                    pages_text.append(page_text)
                    logger.debug("Page %d: %d chars", page_num, len(page_text))

        return "\n".join(pages_text)
