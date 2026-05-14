from __future__ import annotations

import contextlib
import io
from pathlib import Path

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader

from studio.models import PdfParseReport


SUPPORTED_SUFFIXES = {".md", ".txt", ".pdf"}


def load_documents(path: str | Path) -> list[Document]:
    documents, _, _ = load_documents_with_report(path)
    return documents


def load_documents_with_report(path: str | Path) -> tuple[list[Document], list[PdfParseReport], list[str]]:
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"Document path does not exist: {root}")

    files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
    documents: list[Document] = []
    pdf_reports: list[PdfParseReport] = []
    failed_documents: list[str] = []
    for file_path in files:
        if file_path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        if file_path.suffix.lower() == ".pdf":
            loaded_documents, report = _load_pdf_with_report(file_path)
            pdf_reports.append(report)
            if report.status == "failed":
                failed_documents.append(file_path.as_posix())
                continue
        else:
            loaded_documents = _load_file(file_path)
        documents.extend(_standardize_metadata(document, file_path) for document in loaded_documents)
    return documents, pdf_reports, failed_documents


def _load_file(file_path: Path) -> list[Document]:
    suffix = file_path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return TextLoader(str(file_path), encoding="utf-8").load()
    if suffix == ".pdf":
        return PyPDFLoader(str(file_path)).load()
    return []


def _load_pdf_with_report(file_path: Path) -> tuple[list[Document], PdfParseReport]:
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            loaded_documents = PyPDFLoader(str(file_path)).load()
    except Exception as exc:
        return [], PdfParseReport(
            source=file_path.as_posix(),
            pages_total=0,
            pages_loaded=0,
            pages_failed=[],
            empty_pages=[],
            status="failed",
            error_summary=f"not a pdf or unreadable pdf: {exc}",
        )

    indexed_documents: list[Document] = []
    empty_pages: list[int] = []
    for index, document in enumerate(loaded_documents):
        page = int(document.metadata.get("page", index))
        if not document.page_content.strip():
            empty_pages.append(page)
            continue
        indexed_documents.append(document)

    status = "ok" if indexed_documents else "empty"
    return indexed_documents, PdfParseReport(
        source=file_path.as_posix(),
        pages_total=len(loaded_documents),
        pages_loaded=len(indexed_documents),
        pages_failed=[],
        empty_pages=empty_pages,
        status=status,
        error_summary=None,
    )


def _standardize_metadata(document: Document, file_path: Path) -> Document:
    metadata = dict(document.metadata)
    metadata.update(
        {
            "source": file_path.as_posix(),
            "title": file_path.stem,
            "file_type": file_path.suffix.lower(),
        }
    )
    return Document(page_content=document.page_content, metadata=metadata)
