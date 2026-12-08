"""
In-memory stand-in for OracleVectorStore with the same method contract.
Lets the ingestion / duplicate / delete / search logic be tested without a database.
The real Oracle behaviour is covered by test_oracle_integration.py.
"""
from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np

from oracle_vector_store import DocumentRecord, DuplicateDocumentError


class FakeVectorStore:
    def __init__(self):
        self.docs: dict[int, DocumentRecord] = {}
        self.chunks: dict[int, dict] = {}
        self.emb: dict[tuple[int, str], dict] = {}
        self._doc_seq = itertools.count(1)
        self._chunk_seq = itertools.count(1)

    def connection(self):  # not used by fake-backed code paths
        raise NotImplementedError

    def close(self):
        pass

    # documents
    def get_document(self, doc_id):
        d = self.docs.get(doc_id)
        return replace(d) if d else None

    def get_document_by_hash(self, h):
        return next((replace(d) for d in self.docs.values() if d.content_hash == h), None)

    def get_document_by_source_key(self, k):
        return next((replace(d) for d in self.docs.values() if d.source_key == k), None)

    def list_documents(self, status=None, source_type=None, name_like=None, limit=200):
        out = [d for d in self.docs.values()
               if (not status or d.status == status) and (not source_type or d.source_type == source_type)
               and (not name_like or name_like.lower() in d.file_name.lower())]
        return sorted(out, key=lambda d: -d.doc_id)[:limit]

    def create_document(self, *, source_key, source_type, file_name, file_path, file_type, content_hash,
                        file_size=None, mime_type=None, component_id=None, component_detail_id=None,
                        metadata=None):
        if self.get_document_by_hash(content_hash) or self.get_document_by_source_key(source_key):
            raise DuplicateDocumentError("unique constraint violated")
        doc_id = next(self._doc_seq)
        self.docs[doc_id] = DocumentRecord(
            doc_id=doc_id, source_key=source_key, source_type=source_type, file_name=file_name,
            file_path=file_path, file_type=file_type, content_hash=content_hash, status="PROCESSING",
            chunk_count=0, embedding_model=None, embedding_dim=None, component_id=component_id,
            component_detail_id=component_detail_id, file_size=file_size, metadata=metadata)
        return doc_id

    def update_document(self, doc_id, **fields):
        d = self.docs[doc_id]
        if "content_hash" in fields:
            other = self.get_document_by_hash(fields["content_hash"])
            if other and other.doc_id != doc_id:
                raise DuplicateDocumentError("unique constraint violated")
        for k, v in fields.items():
            if k != "mime_type":
                setattr(d, k, v)

    def mark_failed(self, doc_id, error):
        self.update_document(doc_id, status="FAILED", error_message=error)

    def delete_document(self, doc_id):
        if doc_id not in self.docs:
            return False
        del self.docs[doc_id]
        for cid in [c for c, v in self.chunks.items() if v["doc_id"] == doc_id]:
            del self.chunks[cid]
        for key in [k for k, v in self.emb.items() if v["doc_id"] == doc_id]:
            del self.emb[key]
        return True

    def write_document_content(self, doc_id, batches, model_name, *, total_chars=None, ocr_used=False,
                               extra_metadata=None):
        # transactional semantics: build new content first, swap only on success
        new_chunks, new_emb, total, dim = {}, {}, 0, None
        for chunks, vectors in batches:
            vectors = np.asarray(vectors, dtype=np.float32)
            dim = vectors.shape[1]
            for ch, v in zip(chunks, vectors):
                cid = next(self._chunk_seq)
                new_chunks[cid] = {"chunk_id": cid, "doc_id": doc_id, "chunk_index": ch.index, "text": ch.text,
                                   "metadata": dict(ch.metadata)}
                n = np.linalg.norm(v) or 1.0
                new_emb[(cid, model_name)] = {"doc_id": doc_id, "vec": (v / n).astype(np.float32), "dim": dim}
                total += 1
        for cid in [c for c, v in self.chunks.items() if v["doc_id"] == doc_id]:
            del self.chunks[cid]
        for key in [k for k, v in self.emb.items() if v["doc_id"] == doc_id]:
            del self.emb[key]
        self.chunks.update(new_chunks)
        self.emb.update(new_emb)
        d = self.docs[doc_id]
        d.status, d.chunk_count, d.embedding_model, d.embedding_dim = "COMPLETED", total, model_name, dim
        d.error_message = None
        d.ocr_used = "Y" if ocr_used else "N"
        if extra_metadata is not None:
            d.metadata = extra_metadata
        return total

    def get_chunks(self, doc_id, include_embeddings=False, model_name=None):
        rows = sorted((c for c in self.chunks.values() if c["doc_id"] == doc_id), key=lambda c: c["chunk_index"])
        out = []
        for c in rows:
            r = dict(c)
            if include_embeddings:
                for (cid, m), e in self.emb.items():
                    if cid == c["chunk_id"] and (model_name is None or m == model_name):
                        r["embedding"], r["model_name"] = e["vec"], m
            out.append(r)
        return out

    # search support
    def models_in_store(self):
        agg = {}
        for (_, m), e in self.emb.items():
            agg.setdefault((m, e["dim"]), 0)
            agg[(m, e["dim"])] += 1
        return [(m, d, n) for (m, d), n in agg.items()]

    def embedding_stamp(self, model_name):
        ids = [cid for (cid, m) in self.emb if m == model_name]
        return (len(ids), max(ids, default=0), sum(ids))

    def iter_embeddings(self, model_name, filters=None, batch_size=5000):
        items = []
        for (cid, m), e in sorted(self.emb.items()):
            d = self.docs.get(e["doc_id"])
            if m != model_name or d is None or d.status != "COMPLETED":
                continue
            if filters:
                if filters.get("file_type") and d.file_type != filters["file_type"]:
                    continue
                if filters.get("doc_ids") and d.doc_id not in filters["doc_ids"]:
                    continue
                if filters.get("component_id") is not None and d.component_id != filters["component_id"]:
                    continue
            items.append((cid, e["doc_id"], e["vec"]))
        for i in range(0, len(items), batch_size):
            part = items[i:i + batch_size]
            yield (np.array([p[0] for p in part], dtype=np.int64), np.array([p[1] for p in part], dtype=np.int64),
                   np.vstack([p[2] for p in part]))

    def fetch_chunks_with_documents(self, chunk_ids):
        out = {}
        for cid in chunk_ids:
            c = self.chunks.get(cid)
            if not c:
                continue
            d = self.docs[c["doc_id"]]
            out[cid] = {**c, "file_name": d.file_name, "file_path": d.file_path, "file_type": d.file_type,
                        "source_type": d.source_type, "component_id": d.component_id,
                        "component_detail_id": d.component_detail_id, "document_metadata": d.metadata or {}}
        return out
