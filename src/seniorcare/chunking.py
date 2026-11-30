"""Heading-aware chunking of the Markdown corpus."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    title: str
    source_url: str
    section: str
    text: str

    @property
    def embedding_text(self) -> str:
        """Prefix the title and section so a chunk keeps its context when embedded."""
        return f"{self.title} | {self.section}\n{self.text}"


def parse_document(path: Path) -> tuple[dict[str, str], str]:
    raw = path.read_text(encoding="utf-8")
    match = re.match(r"\A---\n(.*?)\n---\n(.*)\Z", raw, re.DOTALL)
    if not match:
        raise ValueError(f"{path.name}: missing front matter")
    meta = {}
    for line in match.group(1).splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    missing = {"title", "source_url"} - meta.keys()
    if missing:
        raise ValueError(f"{path.name}: front matter lacks {sorted(missing)}")
    return meta, match.group(2)


def _sections(body: str) -> Iterator[tuple[str, list[str]]]:
    """Yield ``(heading, paragraphs)`` for each non-empty section."""
    heading = "Overview"
    paragraphs: list[str] = []
    for block in re.split(r"\n\s*\n|\n(?=#{2,4} )|\n(?=- )", body):
        block = block.strip()
        if not block:
            continue
        if block.startswith("#"):
            if paragraphs:
                yield heading, paragraphs
            first, _, rest = block.partition("\n")
            heading, paragraphs = first.lstrip("# ").strip(), []
            block = rest.strip()
            if not block:
                continue
        paragraphs.append(block)
    if paragraphs:
        yield heading, paragraphs


def _split_long(paragraph: str, limit: int) -> list[str]:
    if len(paragraph.split()) <= limit:
        return [paragraph]
    pieces: list[str] = []
    current: list[str] = []
    for sentence in re.split(r"(?<=[.!?।])\s+", paragraph):
        words = sentence.split()
        if current and len(current) + len(words) > limit:
            pieces.append(" ".join(current))
            current = []
        while len(words) > limit:
            pieces.append(" ".join(words[:limit]))
            words = words[limit:]
        current.extend(words)
    if current:
        pieces.append(" ".join(current))
    return pieces


def chunk_document(path: Path, max_words: int = 220, overlap_words: int = 40) -> list[Chunk]:
    """Pack whole paragraphs into chunks of about ``max_words``, never crossing a heading.

    Consecutive chunks in a section share trailing paragraphs of up to ``overlap_words``.
    """
    meta, body = parse_document(path)
    chunks: list[Chunk] = []

    def emit(section: str, parts: list[str]) -> None:
        chunks.append(Chunk(path.stem, meta["title"], meta["source_url"], section, "\n".join(parts)))

    for section, paragraphs in _sections(body):
        current: list[str] = []
        size = 0
        for paragraph in (p for raw in paragraphs for p in _split_long(raw, max_words)):
            words = len(paragraph.split())
            if current and size + words > max_words:
                emit(section, current)
                carried: list[str] = []
                carried_size = 0
                for previous in reversed(current):
                    n = len(previous.split())
                    if carried_size + n > overlap_words:
                        break
                    carried.insert(0, previous)
                    carried_size += n
                current, size = carried, carried_size
            current.append(paragraph)
            size += words
        if current:
            emit(section, current)
    return chunks


def chunk_corpus(directory: Path, max_words: int = 220, overlap_words: int = 40) -> list[Chunk]:
    return [
        chunk
        for path in sorted(directory.glob("*.md"))
        for chunk in chunk_document(path, max_words, overlap_words)
    ]
