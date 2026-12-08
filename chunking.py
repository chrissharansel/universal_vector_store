"""
Boundary-aware chunking.

Each extracted Segment is split recursively on the strongest available boundary
(section/paragraph -> line -> sentence -> word -> hard cut) and the resulting
units are packed into chunks of at most `chunk_size` characters. Consecutive
chunks share up to `chunk_overlap` characters, taken from whole trailing units
so the overlap starts on a sentence/line boundary where possible.

Chunks never cross Segment boundaries, so page/slide/sheet metadata stays exact.
Empty and duplicate chunks (by normalised text hash) are dropped.
"""
from __future__ import annotations

import hashlib
import re
from typing import Iterator

from config import ChunkingConfig
from models import Chunk, ExtractedDocument
from text_cleaning import normalize_for_hash

# Sentence end: . ! ? (optionally followed by quotes/brackets) then whitespace + capital/digit/quote
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])")
_ABBREVIATIONS = re.compile(r"\b(?:e\.g|i\.e|etc|vs|Mr|Mrs|Ms|Dr|Prof|Inc|Ltd|No|Fig|approx)\.$", re.I)


def _split_sentences(text: str) -> list[str]:
    parts = _SENTENCE_SPLIT.split(text)
    merged: list[str] = []
    for p in parts:
        if merged and _ABBREVIATIONS.search(merged[-1]):
            merged[-1] = f"{merged[-1]} {p}"
        else:
            merged.append(p)
    return merged


class TextChunker:
    def __init__(self, config: ChunkingConfig | None = None,
                 chunk_size: int | None = None, chunk_overlap: int | None = None,
                 min_chunk_chars: int | None = None):
        cfg = config or ChunkingConfig()
        self.chunk_size = chunk_size or cfg.chunk_size
        self.chunk_overlap = cfg.chunk_overlap if chunk_overlap is None else chunk_overlap
        self.min_chunk_chars = cfg.min_chunk_chars if min_chunk_chars is None else min_chunk_chars
        if self.chunk_size < 50:
            raise ValueError("chunk_size must be at least 50 characters")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")

    # ------------------------------------------------------------------ #
    def _split_units(self, text: str, is_code: bool) -> list[tuple[str, str]]:
        """
        Return (unit_text, joiner) pairs, each unit <= chunk_size.
        joiner is the separator that should precede the unit when re-joined.
        """
        levels = (["\n\n", "\n", "word"] if is_code else ["\n\n", "\n", "sentence", "word"])
        return list(self._recursive(text, levels, "\n\n"))

    def _recursive(self, text: str, levels: list[str], joiner: str) -> Iterator[tuple[str, str]]:
        text = text.strip("\n") if levels and levels[0] != "word" else text
        if not text.strip():
            return
        if len(text) <= self.chunk_size:
            yield text, joiner
            return
        if not levels:  # hard cut
            for i in range(0, len(text), self.chunk_size):
                yield text[i:i + self.chunk_size], ("" if i else joiner)
            return

        level, rest = levels[0], levels[1:]
        if level == "sentence":
            pieces, sep = _split_sentences(text), " "
        elif level == "word":
            pieces, sep = text.split(" "), " "
        else:
            pieces, sep = text.split(level), level
        if len(pieces) == 1:
            yield from self._recursive(text, rest, joiner)
            return
        first = True
        for piece in pieces:
            if not piece.strip():
                continue
            if len(piece) > self.chunk_size:
                yield from self._recursive(piece, rest, joiner if first else sep)
            else:
                yield piece, (joiner if first else sep)
            first = False

    def _pack(self, units: list[tuple[str, str]]) -> Iterator[str]:
        current: list[tuple[str, str]] = []
        length = 0

        def render(items):
            return "".join((j if k else "") + t for k, (t, j) in enumerate(items))

        for text, joiner in units:
            add = len(text) + (len(joiner) if current else 0)
            if current and length + add > self.chunk_size:
                yield render(current)
                # build overlap from trailing units of the chunk just emitted
                overlap: list[tuple[str, str]] = []
                olen = 0
                for t, j in reversed(current):
                    if olen + len(t) + len(j) > self.chunk_overlap:
                        break
                    overlap.insert(0, (t, j))
                    olen += len(t) + len(j)
                if not overlap and self.chunk_overlap > 0:
                    # last unit is too big for full overlap: take a word-aligned tail
                    tail = current[-1][0][-self.chunk_overlap:]
                    space = tail.find(" ")
                    tail = tail[space + 1:] if 0 <= space < len(tail) - 1 else tail
                    overlap = [(tail, " ")]
                    olen = len(tail)
                # don't let overlap + new unit exceed chunk_size
                while overlap and olen + len(text) + len(joiner) > self.chunk_size:
                    t, j = overlap.pop(0)
                    olen -= len(t) + len(j)
                current = overlap
                length = olen
                add = len(text) + (len(joiner) if current else 0)
            current.append((text, joiner))
            length += add
        if current:
            yield render(current)

    # ------------------------------------------------------------------ #
    def chunk_document(self, doc: ExtractedDocument) -> Iterator[Chunk]:
        """Yield chunks lazily so very large documents never sit fully in memory twice."""
        seen: set[str] = set()
        index = 0
        for seg_no, segment in enumerate(doc.segments):
            units = self._split_units(segment.text, doc.is_code)
            for text in self._pack(units):
                text = text.strip() if not doc.is_code else text.strip("\n")
                if len(text.strip()) < self.min_chunk_chars:
                    # tiny fragments (e.g. a lone header cell) are kept only if the segment itself is tiny
                    if not (len(units) == 1 and text.strip()):
                        continue
                digest = hashlib.sha256(normalize_for_hash(text).encode("utf-8")).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                meta = {k: v for k, v in segment.metadata.items() if v is not None}
                meta["segment_index"] = seg_no
                yield Chunk(index=index, text=text, text_hash=digest, metadata=meta)
                index += 1

    def chunk_text(self, text: str, metadata: dict | None = None, is_code: bool = False) -> list[Chunk]:
        """Convenience helper for chunking a raw string."""
        from models import Segment
        doc = ExtractedDocument(file_name="", file_type="txt",
                                segments=[Segment(text, metadata or {})], is_code=is_code)
        return list(self.chunk_document(doc))
