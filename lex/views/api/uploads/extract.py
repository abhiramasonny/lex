import os
import logging
import traceback
from io import BytesIO

from flask import current_app, jsonify, request
from werkzeug.utils import secure_filename

from lex.utils import get_limiter

TEXT_EXTENSIONS = {
    ".csv",
    ".json",
    ".md",
    ".rtf",
    ".text",
    ".txt",
    ".tsv",
}

WORD_EXTENSIONS = {".docx"}

SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | WORD_EXTENSIONS | {".pdf"}


def _get_int_env(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, default))
        return value if value > 0 else default
    except Exception:
        return default


def _extension_for(filename: str) -> str:
    _, extension = os.path.splitext(filename.lower())
    return extension


def _decode_text(data: bytes) -> str:
    for encoding in ["utf-8-sig", "utf-8", "latin-1"]:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue

    return data.decode("utf-8", errors="replace")


def _extract_pdf_text(data: bytes) -> str:
    from pypdf import PdfReader

    stripped = data.lstrip()
    if (
        not stripped.startswith(b"%PDF")
        or b"%%EOF" not in stripped[-min(len(stripped), 1024 * 1024) :]
    ):
        raise ValueError("PDF appears to be malformed or incomplete.")

    logging.getLogger("pypdf").setLevel(logging.CRITICAL)
    reader = PdfReader(BytesIO(data))
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = text.strip()
        if text:
            pages.append(f"[Page {page_number}]\n{text}")

    return "\n\n".join(pages).strip()


def _extract_docx_text(data: bytes) -> str:
    from docx import Document

    document = Document(BytesIO(data))
    paragraphs = [paragraph.text.strip() for paragraph in document.paragraphs]
    paragraphs = [paragraph for paragraph in paragraphs if paragraph]

    table_rows = []
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            cells = [cell for cell in cells if cell]
            if cells:
                table_rows.append(" | ".join(cells))

    return "\n\n".join(paragraphs + table_rows).strip()


def _extract_file_text(filename: str, data: bytes) -> str:
    extension = _extension_for(filename)

    if extension == ".pdf":
        return _extract_pdf_text(data)

    if extension in WORD_EXTENSIONS:
        return _extract_docx_text(data)

    if extension in TEXT_EXTENSIONS:
        return _decode_text(data).strip()

    raise ValueError(f"{filename} is not a supported file type.")


@current_app.route("/api/files/extract", methods=["POST"])
@get_limiter().limit()
def post_extract_files():
    """
    [POST] /api/files/extract

    Accepts multipart uploads and returns extracted text attachments.
    Supported: PDF, DOCX, TXT, MD, CSV, TSV, JSON, RTF.
    """
    files = request.files.getlist("files")
    max_files = _get_int_env("FILE_UPLOAD_MAX_FILES", 5)
    max_bytes = _get_int_env("FILE_UPLOAD_MAX_BYTES", 20 * 1024 * 1024)
    max_chars = _get_int_env("FILE_UPLOAD_MAX_EXTRACTED_CHARS", 500000)

    if not files:
        return jsonify({"error": "No files provided."}), 400

    if len(files) > max_files:
        return jsonify({"error": f"Upload at most {max_files} files at a time."}), 400

    attachments = []

    try:
        for uploaded_file in files:
            filename = secure_filename(uploaded_file.filename or "attachment")
            extension = _extension_for(filename)

            if extension not in SUPPORTED_EXTENSIONS:
                supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
                return (
                    jsonify({"error": f"{filename} is unsupported. Supported: {supported}."}),
                    400,
                )

            data = uploaded_file.read()
            if len(data) > max_bytes:
                mb = max_bytes // (1024 * 1024)
                return jsonify({"error": f"{filename} exceeds the {mb} MB upload limit."}), 400

            text = _extract_file_text(filename, data)
            if not text:
                return jsonify({"error": f"Could not extract text from {filename}."}), 400

            if len(text) > max_chars:
                marker = "\n\n[Attachment text trimmed after extraction.]"
                text = text[: max(0, max_chars - len(marker))].rstrip() + marker

            attachments.append(
                {
                    "name": filename,
                    "mime_type": uploaded_file.mimetype or "application/octet-stream",
                    "size": len(data),
                    "text": text,
                }
            )

    except Exception:
        current_app.logger.error(traceback.format_exc())
        return jsonify({"error": "Could not extract text from the uploaded file."}), 500

    return jsonify({"attachments": attachments}), 200
