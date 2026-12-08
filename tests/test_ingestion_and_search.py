"""
Pipeline logic against the in-memory store: ingestion, duplicates, updates,
failures, deletion, cosine search, thresholds, filters and caching.
"""
import shutil

import numpy as np
import pytest

from config import get_config
from document_ingestion import DocumentIngestor
from embedding_service import EmbeddingService
from fake_store import FakeVectorStore
from models import ExtractedDocument, Segment
from vector_search import SearchError, VectorSearch, _top_k, cosine_similarity


@pytest.fixture
def env(tmp_path):
    cfg = get_config()
    store = FakeVectorStore()
    emb = EmbeddingService(cfg.embedding)
    ing = DocumentIngestor(store, emb, cfg)
    search = VectorSearch(store, emb, cfg.search)
    return store, ing, search, tmp_path


def test_ingest_single_file(env, samples):
    store, ing, _, tmp = env
    res = ing.ingest_file(samples / "sample.pdf")
    assert res.status == "COMPLETED" and res.chunk_count > 0
    doc = store.get_document(res.doc_id)
    assert doc.status == "COMPLETED" and doc.embedding_dim == 256
    chunks = store.get_chunks(res.doc_id, include_embeddings=True)
    assert {c["metadata"]["page_number"] for c in chunks} == {1, 2}
    assert np.isclose(np.linalg.norm(chunks[0]["embedding"]), 1.0)


def test_duplicate_file_is_skipped(env, samples):
    store, ing, _, tmp = env
    first = ing.ingest_file(samples / "sample.docx")
    again = ing.ingest_file(samples / "sample.docx")
    assert again.status == "SKIPPED_DUPLICATE" and again.doc_id == first.doc_id
    copy = tmp / "copy_of_sample.docx"
    shutil.copy(samples / "sample.docx", copy)
    dup = ing.ingest_file(copy)
    assert dup.status == "SKIPPED_DUPLICATE" and "Duplicate of doc" in dup.message
    assert len(store.docs) == 1


def test_changed_file_is_updated_in_place(env):
    store, ing, _, tmp = env
    f = tmp / "notes.txt"
    f.write_text("First version about purchase orders. " * 10)
    r1 = ing.ingest_file(f)
    f.write_text("Second version about sales orders and shipping. " * 10)
    r2 = ing.ingest_file(f)
    assert r2.status == "UPDATED" and r2.doc_id == r1.doc_id
    texts = " ".join(c["text"] for c in store.get_chunks(r1.doc_id))
    assert "Second version" in texts and "First version" not in texts


def test_force_reprocess(env, samples):
    _, ing, _, _ = env
    r1 = ing.ingest_file(samples / "sample.md")
    r2 = ing.ingest_file(samples / "sample.md", force=True)
    assert r2.status == "UPDATED" and r2.doc_id == r1.doc_id


def test_failed_extraction_marks_document(env):
    store, ing, _, tmp = env
    bad = tmp / "broken.docx"
    bad.write_bytes(b"PK\x03\x04 definitely not a real docx")
    res = ing.ingest_file(bad)
    assert res.status == "FAILED"
    assert store.get_document(res.doc_id).status == "FAILED"
    assert store.get_document(res.doc_id).error_message


def test_failed_document_retried(env):
    store, ing, _, tmp = env
    f = tmp / "empty.txt"
    f.write_text("   ")
    assert ing.ingest_file(f).status == "FAILED"
    f.write_text("Now it has real content about lockbox processing. " * 5)
    res = ing.ingest_file(f)
    assert res.status == "UPDATED"
    assert store.get_document(res.doc_id).status == "COMPLETED"


def test_unsupported_and_missing(env, tmp_path):
    _, ing, _, _ = env
    p = tmp_path / "a.exe"
    p.write_bytes(bytes(range(256)))
    assert ing.ingest_file(p).status == "UNSUPPORTED"
    assert ing.ingest_file(tmp_path / "missing.pdf").status == "FAILED"


def test_ingest_directory(env, samples):
    store, ing, _, _ = env
    results = ing.ingest_directory(samples)
    ok = [r for r in results if r.status == "COMPLETED"]
    assert len(ok) >= 15
    types = {store.get_document(r.doc_id).file_type for r in ok}
    assert {"pdf", "docx", "xlsx", "pptx", "csv", "json", "html", "sql", "python"} <= types


def test_ingest_bytes_for_blob_sources(env, samples):
    store, ing, _, _ = env
    data = (samples / "sample.xlsx").read_bytes()
    res = ing.ingest_bytes(data, "items_upload", source_key="COMPONENT_DET:77", source_type="COMPONENT_ATTACHMENT",
                           mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           component_id=5, component_detail_id=77, metadata={"component_name": "Item loader"},
                           hash_salt=b"COMP:5:")
    assert res.status == "COMPLETED"
    d = store.get_document(res.doc_id)
    assert d.file_type == "xlsx" and d.component_id == 5 and d.metadata["component_name"] == "Item loader"
    # same bytes attached to another component are kept (different salt)
    res2 = ing.ingest_bytes(data, "items_upload.xlsx", source_key="COMPONENT_DET:78",
                            source_type="COMPONENT_ATTACHMENT", component_id=6, hash_salt=b"COMP:6:")
    assert res2.status == "COMPLETED"


def test_delete_document_removes_chunks_and_embeddings(env, samples):
    store, ing, search, _ = env
    r = ing.ingest_file(samples / "sample.pptx")
    assert store.delete_document(r.doc_id)
    assert store.get_document(r.doc_id) is None
    assert not store.get_chunks(r.doc_id)
    assert not any(e["doc_id"] == r.doc_id for e in store.emb.values())
    assert ing.ingest_file(samples / "sample.pptx").status == "COMPLETED"  # can be re-ingested


# ---------------------------------------------------------------- search
def test_cosine_similarity_math():
    m = np.array([[1, 0], [0, 1], [1, 1], [-1, 0]], dtype=np.float32)
    s = cosine_similarity(np.array([2, 0], dtype=np.float32), m)
    assert np.allclose(s, [1.0, 0.0, 1 / np.sqrt(2), -1.0], atol=1e-6)
    assert list(_top_k(s, 2)) == [0, 2]


def test_search_ranks_relevant_chunk_first(env, samples):
    _, ing, search, _ = env
    ing.ingest_directory(samples)
    results = search.search("subinventory transfers lot serial controlled items", top_k=3)
    assert results
    assert results[0].file_name == "sample.pdf" and results[0].metadata["page_number"] == 2
    assert results == sorted(results, key=lambda r: -r.score)


def test_search_threshold_and_top_k(env, samples):
    _, ing, search, _ = env
    ing.ingest_directory(samples)
    assert len(search.search("orders", top_k=2)) == 2
    assert search.search("zzqx unrelated gibberish token", threshold=0.99) == []


def test_search_filters_and_cache(env, samples):
    store, ing, search, _ = env
    ing.ingest_directory(samples)
    r = search.search("credit limit hold", filters={"file_type": "docx"})
    assert r and all(x.file_type == "docx" for x in r)
    search.search("credit")           # builds cache
    assert search._cache is not None
    stamp = search._cache.stamp
    ing.ingest_file  # noqa: B018
    doc = ExtractedDocument("new.txt", "txt", [Segment("Brand new content about returns. " * 3, {})])
    ing.ingest_extracted(doc, source_key="X:1", source_type="FILE", content_hash="h-new")
    search.search("returns")          # cache must refresh after new data
    assert search._cache.stamp != stamp


def test_search_max_per_document(env, samples):
    _, ing, search, _ = env
    ing.ingest_directory(samples)
    res = search.search("order", top_k=5, max_per_document=1)
    assert len({r.doc_id for r in res}) == len(res)


def test_search_model_mismatch(env, samples):
    store, ing, search, _ = env
    ing.ingest_file(samples / "sample.txt")
    for key in list(store.emb):
        store.emb[(key[0], "other/model")] = store.emb.pop(key)
    with pytest.raises(SearchError, match="No embeddings for the configured model"):
        search.search("anything")


def test_search_empty_store(env):
    _, _, search, _ = env
    with pytest.raises(SearchError, match="empty"):
        search.search("anything")
