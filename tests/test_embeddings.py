"""Embedding dimensions, batching, retries and error handling."""
import numpy as np
import pytest

import embedding_service as es
from config import EmbeddingConfig


def cfg(**kw):
    base = dict(provider="hash", model="test-hash", dimensions=256, batch_size=8, max_retries=3)
    base.update(kw)
    return EmbeddingConfig(**base)


def test_dimensions_and_shape():
    svc = es.EmbeddingService(cfg())
    vecs = svc.embed_texts([f"text {i}" for i in range(20)])
    assert vecs.shape == (20, 256)
    assert vecs.dtype == np.float32
    assert svc.dimension == 256
    assert svc.model_name == "hash/test-hash:256"


def test_same_model_for_query_and_documents_is_deterministic():
    svc = es.EmbeddingService(cfg())
    a = svc.embed_texts(["invoice approval workflow"])[0]
    b = svc.embed_query("invoice approval workflow")
    assert np.allclose(a, b)


def test_batching(monkeypatch):
    svc = es.EmbeddingService(cfg(batch_size=4))
    calls = []
    orig = svc.provider.embed
    monkeypatch.setattr(svc.provider, "embed", lambda texts: calls.append(len(texts)) or orig(texts))
    svc.embed_texts(["t"] * 10)
    assert calls == [4, 4, 2]


def test_retry_then_success(monkeypatch):
    monkeypatch.setattr(es.time, "sleep", lambda s: None)
    svc = es.EmbeddingService(cfg())
    attempts = {"n": 0}
    orig = svc.provider.embed

    def flaky(texts):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise es._RetryableError("HTTP 429")
        return orig(texts)

    monkeypatch.setattr(svc.provider, "embed", flaky)
    assert svc.embed_texts(["x"]).shape == (1, 256)
    assert attempts["n"] == 3


def test_retry_exhausted(monkeypatch):
    monkeypatch.setattr(es.time, "sleep", lambda s: None)
    svc = es.EmbeddingService(cfg(max_retries=2))
    monkeypatch.setattr(svc.provider, "embed", lambda t: (_ for _ in ()).throw(es._RetryableError("HTTP 503")))
    with pytest.raises(es.EmbeddingError, match="after 2 attempts"):
        svc.embed_texts(["x"])


def test_wrong_vector_count_rejected(monkeypatch):
    svc = es.EmbeddingService(cfg())
    monkeypatch.setattr(svc.provider, "embed", lambda t: [[0.1] * 256])
    with pytest.raises(es.EmbeddingError):
        svc.embed_texts(["a", "b"])


def test_unknown_provider():
    with pytest.raises(es.EmbeddingError):
        es.EmbeddingService(cfg(provider="nope"))


def test_openai_requires_key():
    with pytest.raises(es.EmbeddingError):
        es.EmbeddingService(cfg(provider="openai", api_key=None, base_url=None))


def test_openai_payload(monkeypatch):
    svc = es.EmbeddingService(cfg(provider="openai", model="text-embedding-3-small", api_key="sk-test",
                                  dimensions=None))
    captured = {}

    class Resp:
        status_code = 200
        headers = {}

        def json(self):
            return {"data": [{"index": 1, "embedding": [0.0, 1.0]}, {"index": 0, "embedding": [1.0, 0.0]}]}

    def post(url, json, headers, timeout):
        captured.update(url=url, json=json, headers=headers)
        return Resp()

    monkeypatch.setattr(svc.provider._session, "post", post)
    out = svc.embed_texts(["a", "b"])
    assert captured["url"].endswith("/v1/embeddings")
    assert captured["headers"]["Authorization"] == "Bearer sk-test"
    assert captured["json"]["model"] == "text-embedding-3-small"
    assert out.tolist() == [[1.0, 0.0], [0.0, 1.0]]  # re-ordered by index


def test_normalize():
    v = es.normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(v[0], [0.6, 0.8]) and np.allclose(v[1], [0, 0])
