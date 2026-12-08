"""
Embedding generation with pluggable providers, batching and retries.

Providers (EMBEDDING_PROVIDER):
  openai                 OpenAI or OpenAI-compatible embeddings API
  azure_openai           Azure OpenAI embeddings
  ollama                 Local Ollama server
  sentence_transformers  Local Hugging Face model, no API key required
  hash                   Deterministic hashing embedder for tests only

The same EmbeddingService configuration must be used for document
embeddings and query embeddings.

The model name and vector dimension are recorded with stored embeddings
and checked during search.
"""

from __future__ import annotations

import hashlib
import logging
import random
import re
import time

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np

from config import EmbeddingConfig

log = logging.getLogger(__name__)


class EmbeddingError(Exception):
    """Raised when embedding generation fails."""


class _RetryableError(Exception):
    """Internal exception for retryable API failures."""

    def __init__(
        self,
        msg: str,
        retry_after: float | None = None
    ):
        super().__init__(msg)
        self.retry_after = retry_after


# ---------------------------------------------------------------------------
# Base provider
# ---------------------------------------------------------------------------

class BaseProvider(ABC):

    def __init__(self, cfg: EmbeddingConfig):
        self.cfg = cfg

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a list of texts."""
        ...


# ---------------------------------------------------------------------------
# HTTP provider base
# ---------------------------------------------------------------------------

class _HttpProvider(BaseProvider):

    def __init__(self, cfg: EmbeddingConfig):
        super().__init__(cfg)

        import requests

        self._requests = requests
        self._session = requests.Session()

    def _post(
        self,
        url: str,
        payload: dict,
        headers: dict
    ) -> dict:

        try:
            response = self._session.post(
                url,
                json=payload,
                headers=headers,
                timeout=self.cfg.timeout_seconds
            )

        except (
            self._requests.ConnectionError,
            self._requests.Timeout
        ) as exc:

            raise _RetryableError(
                f"Network error: {exc}"
            ) from exc

        if response.status_code == 429 or response.status_code >= 500:

            retry_after = response.headers.get("Retry-After")

            raise _RetryableError(
                f"HTTP {response.status_code}: "
                f"{response.text[:300]}",
                (
                    float(retry_after)
                    if retry_after
                    and retry_after.replace(".", "", 1).isdigit()
                    else None
                )
            )

        if response.status_code >= 400:

            raise EmbeddingError(
                f"HTTP {response.status_code} from embedding API: "
                f"{response.text[:500]}"
            )

        return response.json()


# ---------------------------------------------------------------------------
# OpenAI provider
# ---------------------------------------------------------------------------

class OpenAIProvider(_HttpProvider):

    def __init__(self, cfg: EmbeddingConfig):
        super().__init__(cfg)

        if not cfg.api_key and not cfg.base_url:
            raise EmbeddingError(
                "EMBEDDING_API_KEY is required for the openai provider"
            )

        self.url = (
            cfg.base_url or "https://api.openai.com/v1"
        ).rstrip("/") + "/embeddings"

    def embed(self, texts):

        payload = {
            "model": self.cfg.model,
            "input": texts
        }

        if self.cfg.dimensions:
            payload["dimensions"] = self.cfg.dimensions

        headers = {
            "Content-Type": "application/json"
        }

        if self.cfg.api_key:
            headers["Authorization"] = (
                f"Bearer {self.cfg.api_key}"
            )

        data = self._post(
            self.url,
            payload,
            headers
        )

        items = sorted(
            data["data"],
            key=lambda item: item["index"]
        )

        return [
            item["embedding"]
            for item in items
        ]


# ---------------------------------------------------------------------------
# Azure OpenAI provider
# ---------------------------------------------------------------------------

class AzureOpenAIProvider(_HttpProvider):

    def __init__(self, cfg: EmbeddingConfig):
        super().__init__(cfg)

        if not (cfg.api_key and cfg.base_url):
            raise EmbeddingError(
                "azure_openai needs EMBEDDING_API_KEY "
                "and EMBEDDING_BASE_URL"
            )

        self.url = (
            f"{cfg.base_url.rstrip('/')}"
            f"/openai/deployments/{cfg.model}/embeddings"
            f"?api-version={cfg.azure_api_version}"
        )

    def embed(self, texts):

        payload = {
            "input": texts
        }

        if self.cfg.dimensions:
            payload["dimensions"] = self.cfg.dimensions

        data = self._post(
            self.url,
            payload,
            {
                "api-key": self.cfg.api_key,
                "Content-Type": "application/json"
            }
        )

        return [
            item["embedding"]
            for item in sorted(
                data["data"],
                key=lambda item: item["index"]
            )
        ]


# ---------------------------------------------------------------------------
# Ollama provider
# ---------------------------------------------------------------------------

class OllamaProvider(_HttpProvider):

    def __init__(self, cfg: EmbeddingConfig):
        super().__init__(cfg)

        self.base = (
            cfg.base_url or "http://localhost:11434"
        ).rstrip("/")

        self._legacy = False

    def embed(self, texts):

        if not self._legacy:

            try:

                data = self._post(
                    f"{self.base}/api/embed",
                    {
                        "model": self.cfg.model,
                        "input": texts
                    },
                    {}
                )

                return data["embeddings"]

            except EmbeddingError as exc:

                if "404" not in str(exc):
                    raise

                # Older Ollama versions use one prompt per request.
                self._legacy = True

        return [
            self._post(
                f"{self.base}/api/embeddings",
                {
                    "model": self.cfg.model,
                    "prompt": text
                },
                {}
            )["embedding"]
            for text in texts
        ]


# ---------------------------------------------------------------------------
# Local Sentence Transformers provider
# ---------------------------------------------------------------------------

class SentenceTransformersProvider(BaseProvider):

    def __init__(self, cfg: EmbeddingConfig):
        super().__init__(cfg)

        try:
            from sentence_transformers import SentenceTransformer

        except ImportError as exc:

            raise EmbeddingError(
                "Sentence Transformers is not installed. "
                "Run: pip install sentence-transformers"
            ) from exc

        log.info(
            "Loading local embedding model: %s",
            cfg.model
        )

        # CPU execution is intentional for machines without a GPU.
        # The model is downloaded on first use and cached locally.
        self.model = SentenceTransformer(
            cfg.model,
            device="cpu"
        )

        log.info(
            "Local Sentence Transformers model loaded successfully"
        )

    def embed(self, texts):

        if not texts:
            return []

        vectors = self.model.encode(
            texts,
            batch_size=max(1, self.cfg.batch_size),
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=False
        )

        return vectors.tolist()


# ---------------------------------------------------------------------------
# Hash provider
# ---------------------------------------------------------------------------

class HashProvider(BaseProvider):
    """
    Deterministic bag-of-words hashing embedder.

    Useful for offline tests and pipeline checks.

    Similarity reflects word overlap, not semantic meaning.
    Do not use this provider for production semantic search.
    """

    def __init__(self, cfg: EmbeddingConfig):
        super().__init__(cfg)

        self.dim = cfg.dimensions or 384

    def embed(self, texts):

        output = []

        for text in texts:

            vector = np.zeros(
                self.dim,
                dtype=np.float32
            )

            for token in re.findall(
                r"\w+",
                text.lower()
            ):

                hashed = int.from_bytes(
                    hashlib.md5(
                        token.encode()
                    ).digest()[:8],
                    "little"
                )

                vector[hashed % self.dim] += (
                    1.0
                    if (hashed >> 63) & 1
                    else -1.0
                )

            output.append(vector.tolist())

        return output


# ---------------------------------------------------------------------------
# Provider registry
# ---------------------------------------------------------------------------

PROVIDERS = {
    "openai": OpenAIProvider,
    "azure_openai": AzureOpenAIProvider,
    "azure": AzureOpenAIProvider,
    "ollama": OllamaProvider,
    "sentence_transformers": SentenceTransformersProvider,
    "huggingface": SentenceTransformersProvider,
    "hash": HashProvider,
}


# ---------------------------------------------------------------------------
# Embedding service
# ---------------------------------------------------------------------------

class EmbeddingService:

    def __init__(
        self,
        config: EmbeddingConfig | None = None
    ):

        self.cfg = config or EmbeddingConfig()

        provider_class = PROVIDERS.get(
            self.cfg.provider
        )

        if provider_class is None:

            raise EmbeddingError(
                f"Unknown EMBEDDING_PROVIDER "
                f"'{self.cfg.provider}'. "
                f"Options: {sorted(PROVIDERS)}"
            )

        self.provider = provider_class(
            self.cfg
        )

        self._dimension: int | None = None

    @property
    def model_name(self) -> str:
        """
        Identifier stored with every embedding.
        """

        name = (
            f"{self.cfg.provider}/{self.cfg.model}"
        )

        if self.cfg.dimensions:
            name += f":{self.cfg.dimensions}"

        return name

    @property
    def dimension(self) -> int:
        """
        Return the embedding dimension.

        If not known, generate a small probe embedding.
        """

        if self._dimension is None:

            self._dimension = int(
                self.embed_query(
                    "dimension probe"
                ).shape[0]
            )

        return self._dimension

    # ------------------------------------------------------------------
    # Retry handling
    # ------------------------------------------------------------------

    def _call_with_retry(
        self,
        texts: list[str]
    ) -> list[list[float]]:

        delay = 1.0

        for attempt in range(
            1,
            self.cfg.max_retries + 1
        ):

            try:

                return self.provider.embed(
                    texts
                )

            except _RetryableError as exc:

                if attempt == self.cfg.max_retries:

                    raise EmbeddingError(
                        f"Embedding failed after "
                        f"{attempt} attempts: {exc}"
                    ) from exc

                wait = (
                    exc.retry_after
                    or delay * (1 + random.random() * 0.25)
                )

                log.warning(
                    "Embedding attempt %d/%d failed (%s); "
                    "retrying in %.1fs",
                    attempt,
                    self.cfg.max_retries,
                    exc,
                    wait
                )

                time.sleep(wait)

                delay = min(
                    delay * 2,
                    60
                )

        raise EmbeddingError("Embedding retry loop ended unexpectedly")

    # ------------------------------------------------------------------
    # Input preparation
    # ------------------------------------------------------------------

    def _prepare(self, text: str) -> str:

        text = (
            (text or "")
            .replace("\x00", " ")
            .strip()
        ) or " "

        return text[:self.cfg.max_input_chars]

    # ------------------------------------------------------------------
    # Batch embedding
    # ------------------------------------------------------------------

    def embed_texts(
        self,
        texts: Sequence[str]
    ) -> np.ndarray:
        """
        Generate embeddings for multiple texts.

        Returns:
            NumPy float32 array of shape (number_of_texts, dimension).
        """

        if not texts:

            return np.zeros(
                (0, self._dimension or 0),
                dtype=np.float32
            )

        prepared = [
            self._prepare(text)
            for text in texts
        ]

        output: list[list[float]] = []

        batch_size = max(
            1,
            self.cfg.batch_size
        )

        for start in range(
            0,
            len(prepared),
            batch_size
        ):

            batch = prepared[
                start:start + batch_size
            ]

            vectors = self._call_with_retry(
                batch
            )

            if len(vectors) != len(batch):

                raise EmbeddingError(
                    f"Provider returned {len(vectors)} "
                    f"vectors for {len(batch)} inputs"
                )

            output.extend(vectors)

            log.debug(
                "Embedded %d/%d texts",
                min(start + batch_size, len(prepared)),
                len(prepared)
            )

        array = np.asarray(
            output,
            dtype=np.float32
        )

        if array.ndim != 2:

            raise EmbeddingError(
                "Provider returned vectors of inconsistent length"
            )

        if self._dimension is None:

            self._dimension = array.shape[1]

        elif array.shape[1] != self._dimension:

            raise EmbeddingError(
                f"Embedding dimension changed from "
                f"{self._dimension} to {array.shape[1]}"
            )

        if not np.all(np.isfinite(array)):

            raise EmbeddingError(
                "Provider returned non-finite embedding values"
            )

        return array

    # ------------------------------------------------------------------
    # Single query embedding
    # ------------------------------------------------------------------

    def embed_query(
        self,
        text: str
    ) -> np.ndarray:
        """
        Generate an embedding for one search query.
        """

        return self.embed_texts(
            [text]
        )[0]


# ---------------------------------------------------------------------------
# Vector normalization
# ---------------------------------------------------------------------------

def normalize(
    vectors: np.ndarray
) -> np.ndarray:
    """
    L2-normalize vectors.

    After normalization, cosine similarity can be calculated
    using a dot product.
    """

    vectors = np.asarray(
        vectors,
        dtype=np.float32
    )

    if vectors.ndim == 1:

        norm = np.linalg.norm(
            vectors
        )

        return (
            vectors / norm
            if norm > 0
            else vectors
        )

    norms = np.linalg.norm(
        vectors,
        axis=1,
        keepdims=True
    )

    norms[norms == 0] = 1.0

    return vectors / norms