"""Chunk sizes, overlap, boundaries, metadata, duplicates and large inputs."""
import pytest

from chunking import TextChunker
from models import ExtractedDocument, Segment

SENTENCES = [f"Sentence number {i} talks about warehouse topic {i % 7}." for i in range(400)]
LONG_TEXT = " ".join(SENTENCES)


def test_chunks_respect_size():
    ch = TextChunker(chunk_size=300, chunk_overlap=50, min_chunk_chars=1)
    chunks = ch.chunk_text(LONG_TEXT)
    assert len(chunks) > 10
    assert all(len(c.text) <= 300 for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_overlap_present_and_sentence_aligned():
    ch = TextChunker(chunk_size=300, chunk_overlap=80, min_chunk_chars=1)
    chunks = ch.chunk_text(LONG_TEXT)
    for a, b in zip(chunks, chunks[1:]):
        # b starts with a whole sentence that also ends a
        first_sentence = b.text.split(". ")[0]
        assert first_sentence in a.text
        assert b.text.startswith("Sentence number")


def test_zero_overlap_covers_text_without_repeats():
    ch = TextChunker(chunk_size=250, chunk_overlap=0, min_chunk_chars=1)
    chunks = ch.chunk_text(LONG_TEXT)
    rebuilt = " ".join(c.text for c in chunks)
    assert rebuilt == LONG_TEXT


def test_paragraph_boundaries_preferred():
    paras = ["Alpha paragraph. " * 5, "Beta paragraph. " * 5, "Gamma paragraph. " * 5]
    ch = TextChunker(chunk_size=200, chunk_overlap=0, min_chunk_chars=1)
    chunks = ch.chunk_text("\n\n".join(p.strip() for p in paras))
    # two whole paragraphs fit in 200 chars; the third starts a new chunk instead of being cut mid-way
    assert chunks[0].text.endswith("Beta paragraph.")
    assert chunks[1].text.startswith("Gamma") and len(chunks) == 2


def test_no_empty_or_duplicate_chunks():
    doc = ExtractedDocument("x", "txt", [Segment("Repeated block of text here.\n\n" * 50, {}),
                                         Segment("   \n\n  ", {}),
                                         Segment("Repeated block of text here.", {})])
    chunks = list(TextChunker(chunk_size=100, chunk_overlap=0, min_chunk_chars=1).chunk_document(doc))
    texts = [c.text for c in chunks]
    assert all(t.strip() for t in texts)
    assert len({c.text_hash for c in chunks}) == len(chunks)


def test_metadata_preserved_per_segment():
    doc = ExtractedDocument("r.pdf", "pdf", [
        Segment("Page one text. " * 40, {"page_number": 1, "section_heading": "Intro"}),
        Segment("Page two text. " * 40, {"page_number": 2})])
    chunks = list(TextChunker(chunk_size=200, chunk_overlap=20).chunk_document(doc))
    pages = {c.metadata["page_number"] for c in chunks}
    assert pages == {1, 2}
    assert all(c.metadata.get("section_heading") == "Intro" for c in chunks if c.metadata["page_number"] == 1)
    # chunks never span two pages
    assert not any("Page one" in c.text and "Page two" in c.text for c in chunks)


def test_very_long_word_is_hard_split():
    word = "".join(chr(97 + (i * 7) % 26) for i in range(1050))  # no spaces, no repeats per 100 chars
    chunks = TextChunker(chunk_size=100, chunk_overlap=0, min_chunk_chars=1).chunk_text(word)
    assert all(len(c.text) <= 100 for c in chunks)
    assert "".join(c.text for c in chunks) == word


def test_code_keeps_indentation():
    code = "def f():\n" + "".join(f"    value_{i} = compute({i})\n" for i in range(80))
    chunks = TextChunker(chunk_size=300, chunk_overlap=40, min_chunk_chars=1).chunk_text(code, is_code=True)
    assert all(len(c.text) <= 300 for c in chunks)
    assert chunks[1].text.startswith("    value_")


def test_large_document_streams():
    big = ExtractedDocument("big.txt", "txt", [Segment(LONG_TEXT.replace("Sentence", f"Page {p} sentence"),
                                                       {"page_number": p}) for p in range(1, 301)])
    gen = TextChunker(chunk_size=1000, chunk_overlap=100).chunk_document(big)
    first = next(gen)  # generator: works lazily
    assert first.index == 0
    rest = list(gen)
    assert len(rest) > 1000


def test_invalid_settings():
    with pytest.raises(ValueError):
        TextChunker(chunk_size=200, chunk_overlap=200)
    with pytest.raises(ValueError):
        TextChunker(chunk_size=10)
