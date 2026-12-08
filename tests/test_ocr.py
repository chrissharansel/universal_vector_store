"""OCR for scanned PDFs and images (needs the Tesseract binary)."""
import pytest

from config import ProcessingConfig
from conftest import has_tesseract
from document_processor import DocumentProcessor

pytestmark = pytest.mark.skipif(not has_tesseract(), reason="Tesseract OCR binary not installed")


def test_scanned_pdf_is_ocrd(samples):
    doc = DocumentProcessor().process(samples / "scanned.pdf")
    assert doc.ocr_used
    text = " ".join(s.text for s in doc.segments).lower()
    assert "warranty" in text and "receipt" in text
    assert doc.segments[0].metadata.get("ocr") is True
    assert doc.segments[0].metadata["page_number"] == 1


def test_image_ocr(samples):
    doc = DocumentProcessor().process(samples / "label.png")
    assert doc.ocr_used
    assert "warehouse" in " ".join(s.text for s in doc.segments).lower()


def test_ocr_can_be_disabled(samples):
    doc = DocumentProcessor(ProcessingConfig(ocr_enabled=False)).process(samples / "scanned.pdf")
    assert not doc.ocr_used
    assert not doc.segments  # no text layer and no OCR -> nothing extracted
