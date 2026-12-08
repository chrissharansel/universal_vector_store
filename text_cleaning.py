"""Text normalisation applied after extraction and before chunking."""
from __future__ import annotations

import re
import unicodedata

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_MULTI_SPACE = re.compile(r"[ \t ]+")
_MULTI_NEWLINE = re.compile(r"\n{3,}")
_TRAILING_WS = re.compile(r"[ \t]+\n")


def clean_text(text: str, preserve_layout: bool = False) -> str:
    """
    Normalise extracted text.

    preserve_layout=True keeps indentation and spacing (used for source code),
    only removing control characters and normalising line endings.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS.sub("", text)
    text = text.replace("﻿", "").replace("​", "")

    if preserve_layout:
        text = _TRAILING_WS.sub("\n", text)
        text = _MULTI_NEWLINE.sub("\n\n", text)
        return text.strip("\n")

    text = _HYPHEN_BREAK.sub(r"\1\2", text)          # re-join words split across lines
    text = _MULTI_SPACE.sub(" ", text)
    text = _TRAILING_WS.sub("\n", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _MULTI_NEWLINE.sub("\n\n", text)
    return text.strip()


def normalize_for_hash(text: str) -> str:
    """Aggressive normalisation used only for duplicate-chunk detection."""
    return re.sub(r"\s+", " ", text).strip().lower()
