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
    strategy: str = "recursive",
) -> list[Document]:
    normalized_strategy = strategy.lower()
    if normalized_strategy not in {"recursive", "semantic"}:
        raise ValueError(f"Unsupported chunking strategy: {strategy}")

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
            section_chunks = _split_section(
                section_document,
                text_splitter,
                chunk_size,
                normalized_strategy,
            )
            for chunk_index, chunk_document in enumerate(section_chunks):
                metadata = dict(document.metadata)
                normalized_section = _section_title(metadata, section_title, section_text)
                metadata.update(
                    {
                        "section": normalized_section,
                        "chunking_strategy": normalized_strategy,
                        "chunk_id": _chunk_id(
                            metadata,
                            section_index,
                            chunk_index,
                            normalized_strategy,
                        ),
                    }
                )
                chunks.append(
                    Document(
                        page_content=chunk_document.page_content.strip(),
                        metadata=metadata,
                    )
                )
    return chunks


def _split_section(
    document: Document,
    text_splitter: RecursiveCharacterTextSplitter,
    chunk_size: int,
    strategy: str,
) -> list[Document]:
    if strategy == "recursive":
        return text_splitter.split_documents([document])

    semantic_chunks: list[Document] = []
    for text in _semantic_units(document.page_content, chunk_size):
        if len(text) > chunk_size:
            semantic_chunks.extend(
                text_splitter.split_documents(
                    [Document(page_content=text, metadata=document.metadata)]
                )
            )
        else:
            semantic_chunks.append(Document(page_content=text, metadata=document.metadata))
    return semantic_chunks


def _semantic_units(text: str, chunk_size: int) -> list[str]:
    units = [unit.strip() for unit in re.split(r"\n\s*\n", text) if unit.strip()]
    if not units:
        return []

    chunks: list[str] = []
    current: list[str] = []
    for unit in units:
        if not current:
            current.append(unit)
            continue

        current_text = "\n\n".join(current)
        would_exceed_size = len(current_text) + len(unit) + 2 > chunk_size
        topic_shift = len(current_text) >= 40 and _token_overlap(current_text, unit) < 0.12
        if would_exceed_size or topic_shift:
            chunks.append(current_text)
            current = [unit]
        else:
            current.append(unit)

    if current:
        chunks.append("\n\n".join(current))
    return chunks


def _token_overlap(left: str, right: str) -> float:
    left_tokens = _tokens(left)
    right_tokens = _tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(right_tokens)


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z0-9_]{2,}|[\u4e00-\u9fff]", text.lower()))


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


def _chunk_id(
    metadata: dict[str, object],
    section_index: int,
    chunk_index: int,
    strategy: str = "recursive",
) -> str:
    title = str(metadata.get("title", "doc")).replace(" ", "_").lower()
    strategy_suffix = "" if strategy == "recursive" else f"_{strategy}"
    if metadata.get("file_type") == ".pdf" and "page" in metadata:
        return f"{title}_{metadata['page']}_{section_index}_{chunk_index}{strategy_suffix}"
    return f"{title}_{section_index}_{chunk_index}{strategy_suffix}"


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
