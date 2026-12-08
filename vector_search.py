"""
Semantic search over embeddings stored in Oracle 19c.

Cosine similarity is computed in Python with numpy. Stored vectors are already
L2-normalised, so similarity = matrix @ query_unit_vector.

Scaling strategy
  * Only (chunk_id, doc_id, embedding BLOB) are streamed; chunk text is fetched
    afterwards for the top hits only.
  * Vectors are read in large array fetches and scored batch by batch, keeping a
    running top-K, so memory stays bounded whatever the collection size.
  * Unfiltered searches reuse an in-process matrix cache, invalidated by a cheap
    COUNT/MAX/SUM fingerprint, so repeated searches (interactive mode, a service)
    don't re-read Oracle unless the data changed.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np

from config import SearchConfig
from embedding_service import EmbeddingService, normalize
from models import SearchResult

log = logging.getLogger(__name__)


class SearchError(Exception):
    pass


@dataclass
class _Cache:
    model: str
    stamp: tuple
    chunk_ids: np.ndarray
    doc_ids: np.ndarray
    matrix: np.ndarray


def cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity between one query vector and each row of matrix (any norms)."""
    q = normalize(np.asarray(query, dtype=np.float32))
    m = normalize(np.asarray(matrix, dtype=np.float32))
    return m @ q


def _top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest scores, sorted descending."""
    if k >= scores.shape[0]:
        return np.argsort(-scores, kind="stable")
    part = np.argpartition(-scores, k)[:k]
    return part[np.argsort(-scores[part], kind="stable")]


class VectorSearch:
    def __init__(self, store, embedder: EmbeddingService, config: SearchConfig | None = None):
        self.store = store
        self.embedder = embedder
        self.cfg = config or SearchConfig()
        self._cache: _Cache | None = None

    # ------------------------------------------------------------------ #
    def _no_vectors_error(self) -> SearchError:
        models = self.store.models_in_store()
        model = self.embedder.model_name
        if not models:
            return SearchError("The vector store is empty. Ingest documents first.")
        available = ", ".join(f"{m[0]} (dim {m[1]}, {m[2]} vectors)" for m in models)
        return SearchError(f"No embeddings for the configured model '{model}'. Stored models: {available}. "
                           f"Set EMBEDDING_PROVIDER/EMBEDDING_MODEL to the model used at ingestion, "
                           f"or re-ingest with --force.")

    def _load_cache(self, model: str, stamp: tuple) -> _Cache | None:
        if self._cache and self._cache.model == model and self._cache.stamp == stamp:
            return self._cache
        if stamp[0] > self.cfg.cache_max_vectors:
            self._cache = None
            return None
        t0 = time.time()
        ids, docs, mats = [], [], []
        for c, d, m in self.store.iter_embeddings(model, None, self.cfg.fetch_batch_size):
            ids.append(c), docs.append(d), mats.append(m)
        if not mats:
            return None
        self._cache = _Cache(model, stamp, np.concatenate(ids), np.concatenate(docs),
                             np.ascontiguousarray(np.vstack(mats)))
        log.info("Loaded %d vectors into search cache in %.2fs", len(self._cache.chunk_ids), time.time() - t0)
        return self._cache

    def invalidate_cache(self) -> None:
        self._cache = None

    def _score(self, q: np.ndarray, model: str, filters: dict | None, k_pool: int, stamp: tuple):
        """Return (chunk_ids, doc_ids, scores) for the best k_pool candidates."""
        if self.cfg.cache_enabled and not filters:
            cache = self._load_cache(model, stamp)
            if cache is not None:
                if cache.matrix.shape[1] != q.shape[0]:
                    raise SearchError(f"Query dim {q.shape[0]} != stored dim {cache.matrix.shape[1]} for {model}")
                scores = cache.matrix @ q
                idx = _top_k(scores, k_pool)
                return cache.chunk_ids[idx], cache.doc_ids[idx], scores[idx]

        best_ids = np.empty(0, dtype=np.int64)
        best_docs = np.empty(0, dtype=np.int64)
        best_scores = np.empty(0, dtype=np.float32)
        for c, d, m in self.store.iter_embeddings(model, filters, self.cfg.fetch_batch_size):
            if m.shape[1] != q.shape[0]:
                raise SearchError(f"Query dim {q.shape[0]} != stored dim {m.shape[1]} for {model}")
            s = m @ q
            ids = np.concatenate([best_ids, c])
            docs = np.concatenate([best_docs, d])
            scores = np.concatenate([best_scores, s])
            idx = _top_k(scores, k_pool)
            best_ids, best_docs, best_scores = ids[idx], docs[idx], scores[idx]
        return best_ids, best_docs, best_scores

    # ------------------------------------------------------------------ #
    def search(self, query: str, top_k: int | None = None, threshold: float | None = None,
               filters: dict | None = None, max_per_document: int | None = None) -> list[SearchResult]:
        """
        filters: file_type, source_type, component_id, doc_ids (list), file_name_like
        """
        query = (query or "").strip()
        if not query:
            raise SearchError("Query is empty")
        top_k = top_k or self.cfg.top_k
        threshold = self.cfg.similarity_threshold if threshold is None else threshold
        per_doc = self.cfg.max_per_document if max_per_document is None else max_per_document

        t0 = time.time()
        q = normalize(self.embedder.embed_query(query))
        model = self.embedder.model_name
        stamp = self.store.embedding_stamp(model)
        if stamp[0] == 0:
            raise self._no_vectors_error()

        k_pool = top_k * 5 if per_doc else top_k  # extra candidates when diversifying by document
        ids, docs, scores = self._score(q, model, filters, k_pool, stamp)

        keep: list[int] = []
        per_doc_count: dict[int, int] = {}
        for i in range(len(ids)):
            if scores[i] < threshold:
                break  # sorted descending
            d = int(docs[i])
            if per_doc and per_doc_count.get(d, 0) >= per_doc:
                continue
            per_doc_count[d] = per_doc_count.get(d, 0) + 1
            keep.append(i)
            if len(keep) >= top_k:
                break

        rows = self.store.fetch_chunks_with_documents([int(ids[i]) for i in keep])
        results = []
        for i in keep:
            row = rows.get(int(ids[i]))
            if row is None:  # deleted between scoring and fetch
                continue
            doc_meta = dict(row["document_metadata"])
            for k in ("source_type", "component_id", "component_detail_id"):
                if row.get(k) is not None:
                    doc_meta[k] = row[k]
            results.append(SearchResult(
                score=float(scores[i]), chunk_id=row["chunk_id"], doc_id=row["doc_id"],
                chunk_index=row["chunk_index"], text=row["text"], file_name=row["file_name"],
                file_path=row["file_path"], file_type=row["file_type"], metadata=row["metadata"],
                document_metadata=doc_meta))
        log.info("Search '%s' -> %d results in %.2fs", query[:60], len(results), time.time() - t0)
        return results


def format_reference(r: SearchResult) -> str:
    """Human-readable location, e.g. 'report.pdf, page 4, section "Scope"'."""
    m = r.metadata
    parts = [r.file_name]
    if m.get("page_number") is not None:
        parts.append(f"page {m['page_number']}")
    if m.get("slide_number") is not None:
        parts.append(f"slide {m['slide_number']}")
    if m.get("sheet_name"):
        rows = f" rows {m['row_start']}-{m['row_end']}" if m.get("row_start") else ""
        parts.append(f"sheet '{m['sheet_name']}'{rows}")
    if m.get("line_start"):
        parts.append(f"lines {m['line_start']}-{m.get('line_end', '?')}")
    if m.get("section_heading"):
        parts.append(f'section "{m["section_heading"]}"')
    comp = r.document_metadata.get("component_id")
    if comp is not None:
        name = r.document_metadata.get("component_name")
        parts.append(f"component {comp}{' - ' + name if name else ''}")
    return ", ".join(parts)
