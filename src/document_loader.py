"""
document_loader.py — PDF and TXT Document Loading with Metadata
===============================================================

WHAT IT DOES:
    Reads uploaded PDF and TXT files, extracts their text content, and
    attaches metadata (source filename, page number, document type) to
    every chunk of text.

WHY IT'S NEEDED:
    Raw files aren't directly searchable. We need to:
    1. Extract plain text from binary PDF format
    2. Break text into per-page segments (for PDFs) so we can cite pages
    3. Attach metadata so the final answer can say "from paper1.pdf, page 7"

HOW IT WORKS (PDF):
    1. PyMuPDF (fitz) opens the PDF binary data
    2. We iterate over each page and extract its text
    3. Each page becomes a LangChain Document with metadata: source, page, type
    4. Empty pages are skipped (they add no value to retrieval)

HOW IT WORKS (TXT):
    1. We decode the raw bytes to UTF-8 text
    2. The entire file becomes one Document (TXT files don't have pages)
    3. Metadata includes source filename and type="txt"

INPUT:  UploadedFile objects from Streamlit's file_uploader
OUTPUT: List of LangChain Document objects, each with text + metadata

CONNECTS TO: text chunking (next step in the RAG pipeline)
"""

from typing import BinaryIO

import fitz  # PyMuPDF — fast, reliable PDF text extraction
from langchain_core.documents import Document


def load_pdf(file_bytes: bytes, filename: str) -> list[Document]:
    """
    Extract text from a PDF file, one Document per page.

    Why per-page? Because it lets us tell the user exactly which page
    the answer came from. The metadata travels with the chunk all the
    way through embedding, retrieval, and final response.

    Args:
        file_bytes: Raw PDF binary content
        filename:   Original filename for metadata

    Returns:
        List of Documents, each containing one page's text and metadata

    Raises:
        ValueError: If the PDF is corrupted or contains no extractable text
    """
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as e:
        raise ValueError(
            f"Could not open '{filename}'. The file may be corrupted or "
            f"password-protected. Error: {e}"
        )

    documents = []
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        text = page.get_text("text")  # Extract as plain text

        # Skip empty pages — they add nothing to the vector index
        # and would dilute retrieval quality
        if text.strip():
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": filename,
                        "page": page_num + 1,  # 1-indexed for human readability
                        "type": "pdf",
                    },
                )
            )

    doc.close()

    if not documents:
        raise ValueError(
            f"'{filename}' contains no extractable text. It may be a "
            f"scanned/image-only PDF. Consider using OCR first."
        )

    return documents


def load_txt(file_bytes: bytes, filename: str) -> list[Document]:
    """
    Load a plain text file as a single Document.

    TXT files don't have pages, so we set page=1 as a convention.
    The entire file content becomes one Document that will later be
    split into chunks by the text splitter.

    Args:
        file_bytes: Raw text file content as bytes
        filename:   Original filename for metadata

    Returns:
        List containing a single Document with the file's text

    Raises:
        ValueError: If the file is empty or can't be decoded
    """
    try:
        text = file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        # Try a more forgiving encoding
        try:
            text = file_bytes.decode("latin-1")
        except Exception as e:
            raise ValueError(
                f"Could not decode '{filename}'. Unsupported encoding. Error: {e}"
            )

    if not text.strip():
        raise ValueError(f"'{filename}' is empty — no text to process.")

    return [
        Document(
            page_content=text,
            metadata={
                "source": filename,
                "page": 1,
                "type": "txt",
            },
        )
    ]


def load_document(file_bytes: bytes, filename: str) -> list[Document]:
    """
    Router function: detects file type and calls the appropriate loader.

    This is the main entry point used by the Streamlit app. It handles
    both supported file types and raises clear errors for unsupported ones.

    Args:
        file_bytes: Raw file content
        filename:   Original filename (used to detect type and for metadata)

    Returns:
        List of Documents with text and metadata

    Raises:
        ValueError: For unsupported file types or loading errors
    """
    filename_lower = filename.lower()

    if filename_lower.endswith(".pdf"):
        return load_pdf(file_bytes, filename)
    elif filename_lower.endswith(".txt"):
        return load_txt(file_bytes, filename)
    else:
        raise ValueError(
            f"Unsupported file type: '{filename}'. "
            f"Please upload PDF or TXT files only."
        )


def load_multiple_documents(
    files: list[tuple[bytes, str]],
) -> tuple[list[Document], list[str]]:
    """
    Load multiple files, collecting errors without stopping on the first failure.

    This is important for UX: if a user uploads 5 files and one is corrupted,
    we still process the other 4 and report the error.

    Args:
        files: List of (file_bytes, filename) tuples

    Returns:
        Tuple of (successfully loaded Documents, list of error messages)
    """
    all_documents = []
    errors = []

    for file_bytes, filename in files:
        try:
            docs = load_document(file_bytes, filename)
            all_documents.extend(docs)
        except ValueError as e:
            errors.append(str(e))

    return all_documents, errors
