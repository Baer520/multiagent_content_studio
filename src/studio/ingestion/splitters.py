from __future__ import annotations

import re
from collections.abc import Iterable

from studio.models.schemas import Document


HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)


def split_documents(
    documents: Iterable[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 160,
) -> list[Document]:
    chunks: list[Document] = []
    for document in documents:
        sections = _split_markdown_sections(document.content)
        for section_index, (section_title, section_text) in enumerate(sections):
            for chunk_index, text in enumerate(_recursive_chunks(section_text, chunk_size, chunk_overlap)):
                metadata = dict(document.metadata)
                metadata.update(
                    {
                        "section": section_title or metadata.get("title", ""),
                        "chunk_id": (
                            f"{metadata.get('title', 'doc')}_{section_index}_{chunk_index}"
                            .replace(" ", "_")
                            .lower()
                        ),
                    }
                )
                chunks.append(Document(content=text, metadata=metadata))
    return chunks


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


def _recursive_chunks(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    normalized = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(normalized) <= chunk_size:
        return [normalized] if normalized else []

    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(start + chunk_size, len(normalized))
        window = normalized[start:end]
        split_at = max(window.rfind("\n\n"), window.rfind("。"), window.rfind(". "))
        if split_at > chunk_size // 2 and end < len(normalized):
            end = start + split_at + 1
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(normalized):
            break
        start = max(0, end - chunk_overlap)
    return chunks

