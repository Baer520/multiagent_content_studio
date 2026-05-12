from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader


SUPPORTED_SUFFIXES = {".md", ".txt", ".pdf"}


def load_documents(path: str | Path) -> list[Document]:
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"Document path does not exist: {root}")

    files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
    documents: list[Document] = []
    for file_path in files:
        if file_path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        loaded_documents = _load_file(file_path)
        documents.extend(_standardize_metadata(document, file_path) for document in loaded_documents)
    return documents


def _load_file(file_path: Path) -> list[Document]:
    suffix = file_path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return TextLoader(str(file_path), encoding="utf-8").load()
    if suffix == ".pdf":
        return PyPDFLoader(str(file_path)).load()
    return []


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
