"""
Central configuration for the Universal Vector Store.

All values come from environment variables (optionally loaded from a .env file).
Credentials are never hardcoded.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

BASE_DIR = Path(__file__).resolve().parent

if load_dotenv is not None:
    load_dotenv(BASE_DIR / ".env", override=False)


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    try:
        return int(raw) if raw is not None else default
    except ValueError:
        raise ValueError(
            f"Environment variable {name} must be an integer, got {raw!r}"
        )


def _env_float(name: str, default: float) -> float:
    raw = _env(name)
    try:
        return float(raw) if raw is not None else default
    except ValueError:
        raise ValueError(
            f"Environment variable {name} must be a number, got {raw!r}"
        )


def _env_bool(name: str, default: bool) -> bool:
    raw = _env(name)
    if raw is None:
        return default
    return raw.lower() in ("1", "true", "yes", "y", "on")


@dataclass(frozen=True)
class OracleConfig:
    user: str | None = field(
        default_factory=lambda: _env("ORACLE_USER")
    )

    password: str | None = field(
        default_factory=lambda: _env("ORACLE_PASSWORD")
    )

    host: str | None = field(
        default_factory=lambda: _env("ORACLE_HOST")
    )

    port: int = field(
        default_factory=lambda: _env_int("ORACLE_PORT", 1521)
    )

    service_name: str | None = field(
        default_factory=lambda: _env("ORACLE_SERVICE_NAME")
    )

    dsn_override: str | None = field(
        default_factory=lambda: _env("ORACLE_DSN")
    )

    schema: str | None = field(
        default_factory=lambda: _env("ORACLE_SCHEMA")
    )

    client_lib_dir: str | None = field(
        default_factory=lambda: _env("ORACLE_CLIENT_LIB_DIR")
    )

    pool_min: int = field(
        default_factory=lambda: _env_int("ORACLE_POOL_MIN", 1)
    )

    pool_max: int = field(
        default_factory=lambda: _env_int("ORACLE_POOL_MAX", 4)
    )

    @property
    def dsn(self) -> str:
        if self.dsn_override:
            return self.dsn_override

        if not (self.host and self.service_name):
            raise ValueError(
                "ORACLE_HOST and ORACLE_SERVICE_NAME "
                "(or ORACLE_DSN) must be set"
            )

        return f"{self.host}:{self.port}/{self.service_name}"

    def validate(self) -> None:
        missing = [
            name
            for name, value in (
                ("ORACLE_USER", self.user),
                ("ORACLE_PASSWORD", self.password),
            )
            if not value
        ]

        if missing:
            raise ValueError(
                f"Missing Oracle settings: {', '.join(missing)}"
            )

        _ = self.dsn


@dataclass(frozen=True)
class EmbeddingConfig:
    # openai | azure_openai | ollama | sentence_transformers | hash

    provider: str = field(
        default_factory=lambda: (
            _env("EMBEDDING_PROVIDER", "sentence_transformers")
            or "sentence_transformers"
        ).lower()
    )

    model: str = field(
        default_factory=lambda: _env(
            "EMBEDDING_MODEL",
            "sentence-transformers/all-MiniLM-L6-v2"
        )
    )

    api_key: str | None = field(
        default_factory=lambda: (
            _env("EMBEDDING_API_KEY")
            or _env("OPENAI_API_KEY")
        )
    )

    base_url: str | None = field(
        default_factory=lambda: _env("EMBEDDING_BASE_URL")
    )

    azure_api_version: str = field(
        default_factory=lambda: _env(
            "AZURE_OPENAI_API_VERSION",
            "2024-02-01"
        )
    )

    dimensions: int | None = field(
        default_factory=lambda: (
            _env_int("EMBEDDING_DIMENSIONS", 0) or None
        )
    )

    batch_size: int = field(
        default_factory=lambda: _env_int(
            "EMBEDDING_BATCH_SIZE", 32
        )
    )

    max_retries: int = field(
        default_factory=lambda: _env_int(
            "EMBEDDING_MAX_RETRIES", 3
        )
    )

    timeout_seconds: int = field(
        default_factory=lambda: _env_int(
            "EMBEDDING_TIMEOUT", 60
        )
    )

    max_input_chars: int = field(
        default_factory=lambda: _env_int(
            "EMBEDDING_MAX_INPUT_CHARS", 24000
        )
    )


@dataclass(frozen=True)
class ChunkingConfig:
    chunk_size: int = field(
        default_factory=lambda: _env_int("CHUNK_SIZE", 1000)
    )

    chunk_overlap: int = field(
        default_factory=lambda: _env_int("CHUNK_OVERLAP", 150)
    )

    min_chunk_chars: int = field(
        default_factory=lambda: _env_int("MIN_CHUNK_CHARS", 30)
    )

    embed_with_context: bool = field(
        default_factory=lambda: _env_bool(
            "EMBED_WITH_CONTEXT", True
        )
    )


@dataclass(frozen=True)
class SearchConfig:
    top_k: int = field(
        default_factory=lambda: _env_int("SEARCH_TOP_K", 5)
    )

    similarity_threshold: float = field(
        default_factory=lambda: _env_float(
            "SEARCH_SIMILARITY_THRESHOLD", 0.0
        )
    )

    fetch_batch_size: int = field(
        default_factory=lambda: _env_int(
            "SEARCH_FETCH_BATCH_SIZE", 5000
        )
    )

    cache_enabled: bool = field(
        default_factory=lambda: _env_bool(
            "SEARCH_CACHE_ENABLED", True
        )
    )

    cache_max_vectors: int = field(
        default_factory=lambda: _env_int(
            "SEARCH_CACHE_MAX_VECTORS", 500000
        )
    )

    max_per_document: int = field(
        default_factory=lambda: _env_int(
            "SEARCH_MAX_PER_DOCUMENT", 0
        )
    )


@dataclass(frozen=True)
class ProcessingConfig:
    max_file_size_mb: int = field(
        default_factory=lambda: _env_int(
            "MAX_FILE_SIZE_MB", 200
        )
    )

    ocr_enabled: bool = field(
        default_factory=lambda: _env_bool(
            "OCR_ENABLED", True
        )
    )

    ocr_language: str = field(
        default_factory=lambda: _env("OCR_LANGUAGE", "eng")
    )

    ocr_dpi: int = field(
        default_factory=lambda: _env_int("OCR_DPI", 300)
    )

    ocr_min_page_chars: int = field(
        default_factory=lambda: _env_int(
            "OCR_MIN_PAGE_CHARS", 25
        )
    )

    tesseract_cmd: str | None = field(
        default_factory=lambda: _env("TESSERACT_CMD")
    )

    libreoffice_cmd: str = field(
        default_factory=lambda: _env(
            "LIBREOFFICE_CMD", "soffice"
        )
    )

    rows_per_segment: int = field(
        default_factory=lambda: _env_int(
            "ROWS_PER_SEGMENT", 50
        )
    )


@dataclass(frozen=True)
class ComponentSourceConfig:
    """Settings for the PMS reusable-component source tables."""

    schema: str = field(
        default_factory=lambda: _env(
            "COMPONENT_SCHEMA", "PMS_LIVE"
        )
    )

    header_table: str = field(
        default_factory=lambda: _env(
            "COMPONENT_HEADER_TABLE",
            "DOY_PMS_REUSABLE_COMPONENTS"
        )
    )

    detail_table: str = field(
        default_factory=lambda: _env(
            "COMPONENT_DETAIL_TABLE",
            "DOY_PMS_REUSABLE_COMP_DET"
        )
    )


@dataclass(frozen=True)
class AppConfig:
    # Destination database: vector records are written here.
    oracle: OracleConfig = field(
        default_factory=OracleConfig
    )

    embedding: EmbeddingConfig = field(
        default_factory=EmbeddingConfig
    )

    chunking: ChunkingConfig = field(
        default_factory=ChunkingConfig
    )

    search: SearchConfig = field(
        default_factory=SearchConfig
    )

    processing: ProcessingConfig = field(
        default_factory=ProcessingConfig
    )

    # Source database: component metadata and BLOBs are read here.
    # Falls back to destination settings for single-DB deployments.
    read_oracle: OracleConfig = field(
        default_factory=lambda: OracleConfig(
            user=_env(
                "SOURCE_ORACLE_USER",
                _env("ORACLE_USER")
            ),

            password=_env(
                "SOURCE_ORACLE_PASSWORD",
                _env("ORACLE_PASSWORD")
            ),

            host=_env(
                "SOURCE_ORACLE_HOST",
                _env("ORACLE_HOST")
            ),

            port=_env_int(
                "SOURCE_ORACLE_PORT",
                _env_int("ORACLE_PORT", 1521)
            ),

            service_name=_env(
                "SOURCE_ORACLE_SERVICE_NAME",
                _env("ORACLE_SERVICE_NAME")
            ),

            dsn_override=_env(
                "SOURCE_ORACLE_DSN",
                (
                    _env("ORACLE_DSN")
                    if not _env("SOURCE_ORACLE_HOST")
                    else None
                )
            ),

            schema=_env("SOURCE_ORACLE_SCHEMA"),

            client_lib_dir=_env(
                "SOURCE_ORACLE_CLIENT_LIB_DIR",
                _env("ORACLE_CLIENT_LIB_DIR")
            ),

            pool_min=_env_int(
                "SOURCE_ORACLE_POOL_MIN",
                _env_int("ORACLE_POOL_MIN", 1)
            ),

            pool_max=_env_int(
                "SOURCE_ORACLE_POOL_MAX",
                _env_int("ORACLE_POOL_MAX", 4)
            ),
        )
    )

    components: ComponentSourceConfig = field(
        default_factory=ComponentSourceConfig
    )

    log_level: str = field(
        default_factory=lambda: _env("LOG_LEVEL", "INFO")
    )

    log_dir: Path = field(
        default_factory=lambda: Path(
            _env("LOG_DIR", str(BASE_DIR / "logs"))
        )
    )

    upload_dir: Path = field(
        default_factory=lambda: Path(
            _env("UPLOAD_DIR", str(BASE_DIR / "uploads"))
        )
    )


def get_config() -> AppConfig:
    """Build a fresh configuration snapshot from the environment."""
    return AppConfig()