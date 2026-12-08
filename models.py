"""Shared data structures passed between pipeline stages."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Segment:
    """A logical unit of extracted text (a page, slide, sheet block, section...)."""
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExtractedDocument:
    file_name: str
    file_type: str
    segments: list[Segment]
    metadata: dict[str, Any] = field(default_factory=dict)
    ocr_used: bool = False
    is_code: bool = False

    @property
    def total_chars(self) -> int:
        return sum(len(s.text) for s in self.segments)


@dataclass
class Chunk:
    index: int
    text: str
    text_hash: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def char_count(self) -> int:
        return len(self.text)


@dataclass
class SearchResult:
    score: float
    chunk_id: int
    doc_id: int
    chunk_index: int
    text: str
    file_name: str
    file_path: str | None
    file_type: str
    metadata: dict[str, Any] = field(default_factory=dict)
    document_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class IngestionResult:
    source: str
    status: str            # COMPLETED | SKIPPED_DUPLICATE | UPDATED | FAILED | UNSUPPORTED
    doc_id: int | None = None
    chunk_count: int = 0
    message: str = ""
    seconds: float = 0.0
