"""
End-to-end ingestion pipeline:

  file path / bytes -> type detection -> extraction (+OCR) -> cleaning
  -> chunking -> embedding (batched) -> Oracle 19c storage

Duplicate handling
  * Same content hash already COMPLETED with the current embedding model -> skipped.
  * Same source (path) with changed content -> re-processed in place (UPDATED).
  * Previously FAILED / interrupted, or indexed with another model -> re-processed.
  * force=True re-processes regardless.
"""
from __future__ import annotations

import hashlib
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Callable, Iterable, Iterator

from chunking import TextChunker
from config import AppConfig, get_config
from document_processor import (SUPPORTED_EXTENSIONS, DocumentProcessor, MIME_TO_EXT,
                                UnsupportedFileTypeError, detect_file_type)
from embedding_service import EmbeddingService
from models import Chunk, ExtractedDocument, IngestionResult
from oracle_vector_store import DuplicateDocumentError

log = logging.getLogger(__name__)


def sha256_file(path: Path, salt: bytes = b"") -> str:
    h = hashlib.sha256(salt)
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class DocumentIngestor:
    def __init__(self, store, embedder: EmbeddingService | None = None, config: AppConfig | None = None,
                 processor: DocumentProcessor | None = None, chunker: TextChunker | None = None):
        self.cfg = config or get_config()
        self.store = store
        self.embedder = embedder or EmbeddingService(self.cfg.embedding)
        self.processor = processor or DocumentProcessor(self.cfg.processing)
        self.chunker = chunker or TextChunker(self.cfg.chunking)
        # chunks embedded + inserted per round trip
        self.window = max(self.cfg.embedding.batch_size * 4, 64)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def ingest_file(self, path: str | Path, force: bool = False) -> IngestionResult:
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            return IngestionResult(str(path), "FAILED", message="File not found")
        try:
            file_type = detect_file_type(path)
        except UnsupportedFileTypeError as exc:
            return IngestionResult(str(path), "UNSUPPORTED", message=str(exc))
        return self._ingest(
            source_key=str(path), source_type="FILE", file_name=path.name, file_path=str(path),
            file_type=file_type, content_hash=sha256_file(path), file_size=path.stat().st_size,
            extract=lambda: self.processor.process(path, file_type), force=force)

    def ingest_bytes(self, data: bytes, file_name: str, *, source_key: str, source_type: str,
                     mime_type: str | None = None, component_id: int | None = None,
                     component_detail_id: int | None = None, metadata: dict | None = None,
                     hash_salt: bytes = b"", force: bool = False) -> IngestionResult:
        """Ingest in-memory content (e.g. a BLOB from another table)."""
        suffix = Path(file_name or "").suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS and mime_type:
            suffix = MIME_TO_EXT.get(mime_type.split(";")[0].strip().lower(), suffix)
        tmpdir = Path(tempfile.mkdtemp(prefix="uvs_blob_"))
        safe_name = (Path(file_name).stem if file_name else "document")[:100] or "document"
        tmp = tmpdir / f"{safe_name}{suffix}"
        try:
            tmp.write_bytes(data)
            try:
                file_type = detect_file_type(tmp)
            except UnsupportedFileTypeError as exc:
                return IngestionResult(source_key, "UNSUPPORTED", message=str(exc))
            content_hash = hashlib.sha256(hash_salt + data).hexdigest()
            return self._ingest(
                source_key=source_key, source_type=source_type, file_name=file_name or tmp.name,
                file_path=None, file_type=file_type, content_hash=content_hash, file_size=len(data),
                mime_type=mime_type, component_id=component_id, component_detail_id=component_detail_id,
                metadata=metadata, extract=lambda: self.processor.process(tmp, file_type), force=force)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def ingest_extracted(self, doc: ExtractedDocument, *, source_key: str, source_type: str,
                         content_hash: str, component_id: int | None = None,
                         component_detail_id: int | None = None, metadata: dict | None = None,
                         force: bool = False) -> IngestionResult:
        """Ingest text that was already extracted (e.g. component description records)."""
        return self._ingest(
            source_key=source_key, source_type=source_type, file_name=doc.file_name, file_path=None,
            file_type=doc.file_type, content_hash=content_hash, file_size=doc.total_chars,
            component_id=component_id, component_detail_id=component_detail_id,
            metadata=metadata, extract=lambda: doc, force=force)

    def iter_supported_files(self, directory: str | Path, recursive: bool = True) -> Iterator[Path]:
        directory = Path(directory).expanduser().resolve()
        if not directory.is_dir():
            raise NotADirectoryError(directory)
        walker = os.walk(directory) if recursive else [(str(directory), [], os.listdir(directory))]
        for root, dirs, files in walker:
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            for name in sorted(files):
                p = Path(root) / name
                if name.startswith((".", "~$")) or not p.is_file():
                    continue
                if p.suffix.lower() in SUPPORTED_EXTENSIONS:
                    yield p

    def ingest_paths(self, paths: Iterable[str | Path], recursive: bool = True, force: bool = False,
                     progress: Callable[[IngestionResult, int], None] | None = None) -> list[IngestionResult]:
        """Ingest any mix of files and directories."""
        results: list[IngestionResult] = []
        n = 0
        for p in paths:
            p = Path(p).expanduser()
            targets = self.iter_supported_files(p, recursive) if p.is_dir() else [p]
            for f in targets:
                n += 1
                res = self.ingest_file(f, force=force)
                results.append(res)
                if progress:
                    progress(res, n)
        return results

    def ingest_directory(self, directory: str | Path, recursive: bool = True, force: bool = False,
                         progress=None) -> list[IngestionResult]:
        return self.ingest_paths([directory], recursive=recursive, force=force, progress=progress)

    # ------------------------------------------------------------------ #
    # Core
    # ------------------------------------------------------------------ #
    def _resolve_target(self, source_key: str, content_hash: str, model: str, force: bool):
        """Decide what to do. Returns (action, doc_id, message); action in skip|reuse|create."""
        by_hash = self.store.get_document_by_hash(content_hash)
        by_key = self.store.get_document_by_source_key(source_key)

        if by_hash is not None:
            same_source = by_hash.source_key == source_key
            if (by_hash.status == "COMPLETED" and by_hash.embedding_model == model and not force):
                if by_key is not None and by_key.doc_id != by_hash.doc_id:
                    # this path's old content is obsolete and its new content is already indexed elsewhere
                    self.store.delete_document(by_key.doc_id)
                msg = "Already indexed" if same_source else f"Duplicate of doc {by_hash.doc_id} ({by_hash.file_name})"
                return "skip", by_hash.doc_id, msg
            if by_key is not None and by_key.doc_id != by_hash.doc_id:
                self.store.delete_document(by_key.doc_id)
            reason = ("forced re-index" if force else
                      f"re-embedding ({by_hash.embedding_model} -> {model})" if by_hash.status == "COMPLETED" else
                      f"retrying previous {by_hash.status} run")
            return "reuse", by_hash.doc_id, reason

        if by_key is not None:
            return "reuse", by_key.doc_id, "content changed"
        return "create", None, ""

    def _ingest(self, *, source_key: str, source_type: str, file_name: str, file_path: str | None,
                file_type: str, content_hash: str, file_size: int | None,
                extract: Callable[[], ExtractedDocument], mime_type: str | None = None,
                component_id: int | None = None, component_detail_id: int | None = None,
                metadata: dict | None = None, force: bool = False) -> IngestionResult:
        t0 = time.time()
        model = self.embedder.model_name
        try:
            action, doc_id, reason = self._resolve_target(source_key, content_hash, model, force)
        except Exception as exc:  # noqa: BLE001
            log.exception("Lookup failed for %s", source_key)
            return IngestionResult(source_key, "FAILED", message=f"Database lookup failed: {exc}")

        if action == "skip":
            log.info("SKIP %s: %s", file_name, reason)
            return IngestionResult(source_key, "SKIPPED_DUPLICATE", doc_id=doc_id, message=reason,
                                   seconds=time.time() - t0)

        try:
            if action == "create":
                doc_id = self.store.create_document(
                    source_key=source_key, source_type=source_type, file_name=file_name, file_path=file_path,
                    file_type=file_type, content_hash=content_hash, file_size=file_size, mime_type=mime_type,
                    component_id=component_id, component_detail_id=component_detail_id, metadata=metadata)
            else:
                self.store.update_document(
                    doc_id, source_key=source_key, file_name=file_name, file_path=file_path, file_type=file_type,
                    content_hash=content_hash, file_size=file_size, mime_type=mime_type, status="PROCESSING",
                    error_message=None, component_id=component_id, component_detail_id=component_detail_id)
                log.info("Re-processing %s (doc %s): %s", file_name, doc_id, reason)
        except DuplicateDocumentError as exc:
            # lost a race with a concurrent ingest of the same content
            return IngestionResult(source_key, "SKIPPED_DUPLICATE", message=f"Duplicate: {exc}")
        except Exception as exc:  # noqa: BLE001
            log.exception("Could not register %s", source_key)
            return IngestionResult(source_key, "FAILED", message=f"Database error: {exc}")

        try:
            doc = extract()
            if not doc.segments:
                hint = "" if self.cfg.processing.ocr_enabled else " (OCR is disabled)"
                raise ValueError(f"No extractable text found{hint}")

            doc_meta = dict(metadata or {})
            doc_meta.update({k: v for k, v in doc.metadata.items() if k not in doc_meta})
            doc_meta["chunk_size"] = self.chunker.chunk_size
            doc_meta["chunk_overlap"] = self.chunker.chunk_overlap

            count = self.store.write_document_content(
                doc_id, self._embedded_batches(self.chunker.chunk_document(doc), doc.file_name), model,
                total_chars=doc.total_chars, ocr_used=doc.ocr_used, extra_metadata=doc_meta)
            if count == 0:
                raise ValueError("Text was extracted but produced no usable chunks")
        except Exception as exc:  # noqa: BLE001
            log.error("FAILED %s: %s", file_name, exc, exc_info=log.isEnabledFor(logging.DEBUG))
            self.store.mark_failed(doc_id, f"{type(exc).__name__}: {exc}")
            return IngestionResult(source_key, "FAILED", doc_id=doc_id, message=str(exc),
                                   seconds=time.time() - t0)

        status = "COMPLETED" if action == "create" else "UPDATED"
        secs = time.time() - t0
        log.info("%s %s -> doc %s, %d chunks in %.1fs", status, file_name, doc_id, count, secs)
        return IngestionResult(source_key, status, doc_id=doc_id, chunk_count=count,
                               message=reason, seconds=secs)

    def _embedding_input(self, chunk: Chunk, file_name: str) -> str:
        """
        Text sent to the embedding model. A short context header (file + section) is
        prepended so chunks that only make sense in context still retrieve well.
        The stored chunk_text stays the raw chunk.
        """
        if not self.cfg.chunking.embed_with_context:
            return chunk.text
        m = chunk.metadata
        parts = [file_name] if file_name else []
        for key, label in (("sheet_name", "Sheet"), ("slide_number", "Slide"), ("page_number", "Page")):
            if m.get(key) is not None:
                parts.append(f"{label} {m[key]}")
        if m.get("section_path") or m.get("section_heading"):
            parts.append(str(m.get("section_path") or m.get("section_heading")))
        return (" | ".join(parts) + "\n" + chunk.text) if parts else chunk.text

    def _embedded_batches(self, chunks: Iterable[Chunk], file_name: str = ""):
        window: list[Chunk] = []
        for ch in chunks:
            window.append(ch)
            if len(window) >= self.window:
                yield window, self.embedder.embed_texts([self._embedding_input(c, file_name) for c in window])
                window = []
        if window:
            yield window, self.embedder.embed_texts([self._embedding_input(c, file_name) for c in window])
