"""
Live Oracle 19c tests. Skipped unless UVS_RUN_ORACLE_TESTS=1 and ORACLE_* are set.

    UVS_RUN_ORACLE_TESTS=1 pytest tests/test_oracle_integration.py -v

They create the UVS_* tables if missing and clean up every document they insert.
Embeddings use the offline hash provider, so no API key is needed.
"""
import os
import uuid

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.environ.get("UVS_RUN_ORACLE_TESTS") != "1",
                                reason="set UVS_RUN_ORACLE_TESTS=1 to run live Oracle tests")


@pytest.fixture(scope="module")
def ctx():
    from config import BASE_DIR, get_config
    from document_ingestion import DocumentIngestor
    from embedding_service import EmbeddingService
    from oracle_vector_store import OracleVectorStore
    from vector_search import VectorSearch

    cfg = get_config()
    store = OracleVectorStore(cfg.oracle)
    store.init_schema(BASE_DIR / "create_tables.sql")
    emb = EmbeddingService(cfg.embedding)
    ing = DocumentIngestor(store, emb, cfg)
    created: list[int] = []
    yield store, ing, VectorSearch(store, emb, cfg.search), created
    for doc_id in created:
        store.delete_document(doc_id)
    store.close()


def _unique_file(tmp_path, body):
    p = tmp_path / f"uvs_test_{uuid.uuid4().hex[:8]}.txt"
    p.write_text(f"{body}\nmarker {uuid.uuid4().hex}")
    return p


def test_connectivity(ctx):
    store, *_ = ctx
    info = store.test_connection()
    assert info["tables_present"]
    assert int(str(info["version"]).split(".")[0]) >= 19


def test_insert_and_retrieve_embeddings(ctx, tmp_path):
    store, ing, _, created = ctx
    f = _unique_file(tmp_path, "Oracle integration test about AP invoice holds. " * 30)
    res = ing.ingest_file(f)
    created.append(res.doc_id)
    assert res.status == "COMPLETED" and res.chunk_count > 0
    doc = store.get_document(res.doc_id)
    assert doc.embedding_dim == ing.embedder.dimension
    chunks = store.get_chunks(res.doc_id, include_embeddings=True, model_name=ing.embedder.model_name)
    assert len(chunks) == res.chunk_count
    v = chunks[0]["embedding"]
    assert v.shape == (doc.embedding_dim,) and np.isclose(np.linalg.norm(v), 1.0, atol=1e-5)
    # BLOB round-trip is bit exact
    fresh = ing.embedder.embed_texts([ing._embedding_input(
        type("C", (), {"text": chunks[0]["text"], "metadata": chunks[0]["metadata"]})(), f.name)])[0]
    assert np.allclose(v, fresh / np.linalg.norm(fresh), atol=1e-6)


def test_update_chunk(ctx, tmp_path):
    store, ing, _, created = ctx
    res = ing.ingest_file(_unique_file(tmp_path, "Chunk update test. " * 10))
    created.append(res.doc_id)
    c = store.get_chunks(res.doc_id)[0]
    vec = ing.embedder.embed_query("replacement text")
    store.update_chunk(c["chunk_id"], "replacement text", vec, ing.embedder.model_name)
    assert store.get_chunks(res.doc_id)[0]["text"] == "replacement text"


def test_cosine_search(ctx, tmp_path):
    store, ing, search, created = ctx
    res = ing.ingest_file(_unique_file(tmp_path, "Zebra crossing pedestrian signal timing study. " * 5))
    created.append(res.doc_id)
    hits = search.search("zebra crossing pedestrian signal", top_k=3)
    assert hits and hits[0].doc_id == res.doc_id
    filtered = search.search("zebra crossing", filters={"doc_ids": [res.doc_id]})
    assert all(h.doc_id == res.doc_id for h in filtered)


def test_duplicate_handling(ctx, tmp_path):
    store, ing, _, created = ctx
    f = _unique_file(tmp_path, "Duplicate detection test content. " * 5)
    r1 = ing.ingest_file(f)
    created.append(r1.doc_id)
    r2 = ing.ingest_file(f)
    assert r2.status == "SKIPPED_DUPLICATE" and r2.doc_id == r1.doc_id
    copy = tmp_path / ("copy_" + f.name)
    copy.write_bytes(f.read_bytes())
    assert ing.ingest_file(copy).status == "SKIPPED_DUPLICATE"


def test_delete_cascades(ctx, tmp_path):
    store, ing, _, _ = ctx
    res = ing.ingest_file(_unique_file(tmp_path, "Deletion test. " * 20))
    assert store.delete_document(res.doc_id)
    assert store.get_document(res.doc_id) is None
    assert store.get_chunks(res.doc_id) == []
    with store.connection() as conn, conn.cursor() as cur:
        cur.execute(f"SELECT COUNT(*) FROM {store.emb} WHERE doc_id = :d", d=res.doc_id)
        assert cur.fetchone()[0] == 0
