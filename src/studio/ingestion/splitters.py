from __future__ import annotations

import re
from collections.abc import Iterable

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)


def split_documents(
    documents: Iterable[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 160,
) -> list[Document]:
    chunks: list[Document] = []
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "。", ". ", "\n", " ", ""],
    )
    for document in documents:
        sections = _split_markdown_sections(document.page_content)
        for section_index, (section_title, section_text) in enumerate(sections):
            section_document = Document(page_content=section_text, metadata=document.metadata)
            section_chunks = text_splitter.split_documents([section_document])
            for chunk_index, chunk_document in enumerate(section_chunks):
                metadata = dict(document.metadata)
                normalized_section = _section_title(metadata, section_title, section_text)
                metadata.update(
                    {
                        "section": normalized_section,
                        "chunk_id": _chunk_id(metadata, section_index, chunk_index),
                    }
                )
                chunks.append(
                    Document(
                        page_content=chunk_document.page_content.strip(),
                        metadata=metadata,
                    )
                )
    return chunks


def _section_title(metadata: dict[str, object], section_title: str, section_text: str) -> str:
    if metadata.get("file_type") != ".pdf":
        return section_title or str(metadata.get("title", ""))

    first_line = _first_non_empty_line(section_text)
    if first_line and len(first_line) <= 80:
        return first_line
    if metadata.get("title"):
        return str(metadata["title"])
    if "page" in metadata:
        return f"page_{metadata['page']}"
    return "page_unknown"


def _first_non_empty_line(text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


def _chunk_id(metadata: dict[str, object], section_index: int, chunk_index: int) -> str:
    title = str(metadata.get("title", "doc")).replace(" ", "_").lower()
    if metadata.get("file_type") == ".pdf" and "page" in metadata:
        return f"{title}_{metadata['page']}_{section_index}_{chunk_index}"
    return f"{title}_{section_index}_{chunk_index}"


def _split_markdown_sections(content: str) -> list[tuple[str, str]]:
    matches = list(HEADING_PATTERN.finditer(content))
    if not matches:
        return [("", content.strip())] if content.strip() else []

    sections: list[tuple[str, str]] = []
    for index, match in enumerate(matches):
        title = match.group(2).strip()
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(content)
        body = content[start:end].strip()
        section_text = f"{title}\n\n{body}".strip()
        if section_text:
            sections.append((title, section_text))
    return sections
