from __future__ import annotations

from pathlib import Path

from studio.models.schemas import Document


SUPPORTED_SUFFIXES = {".md", ".txt"}


def load_documents(path: str | Path) -> list[Document]:
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"Document path does not exist: {root}")

    files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
    documents: list[Document] = []
    for file_path in files:
        if file_path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        content = file_path.read_text(encoding="utf-8")
        documents.append(
            Document(
                content=content,
                metadata={
                    "source": str(file_path.as_posix()),
                    "title": file_path.stem,
                },
            )
        )
    return documents

