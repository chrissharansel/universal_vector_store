import os
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Offline, deterministic embeddings for every test unless a test overrides it.
# Tests must not pick up the developer's .env provider/API key.
os.environ["EMBEDDING_PROVIDER"] = os.environ.get("UVS_TEST_EMBEDDING_PROVIDER", "hash")
os.environ["EMBEDDING_MODEL"] = os.environ.get("UVS_TEST_EMBEDDING_MODEL", "test-hash")
os.environ.setdefault("EMBEDDING_DIMENSIONS", "256")

SAMPLES = Path(__file__).resolve().parent / "sample_docs"


@pytest.fixture(scope="session")
def samples() -> Path:
    import make_samples
    if not (SAMPLES / "sample.pdf").exists():
        make_samples.main(SAMPLES)
    return SAMPLES


def has_tesseract() -> bool:
    return shutil.which(os.environ.get("TESSERACT_CMD", "tesseract")) is not None


def has_libreoffice() -> bool:
    return bool(shutil.which("soffice") or shutil.which("libreoffice"))
