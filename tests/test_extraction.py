"""Extraction for every supported format (PDF, Office, text, markup, code)."""
import pytest

from conftest import has_libreoffice
from document_processor import DocumentProcessor, UnsupportedFileTypeError, detect_file_type


@pytest.fixture(scope="module")
def proc():
    return DocumentProcessor()


def text_of(doc):
    return "\n".join(s.text for s in doc.segments)


def test_pdf_pages_and_text(proc, samples):
    doc = proc.process(samples / "sample.pdf")
    assert doc.file_type == "pdf"
    assert [s.metadata["page_number"] for s in doc.segments] == [1, 2]
    assert "Three-way matching" in doc.segments[0].text
    assert "Subinventory transfers" in doc.segments[1].text
    assert not doc.ocr_used


def test_docx_headings_and_tables(proc, samples):
    doc = proc.process(samples / "sample.docx")
    headings = [s.metadata.get("section_heading") for s in doc.segments]
    assert "Sales Order Holds" in headings and "Shipping" in headings
    full = text_of(doc)
    assert "credit limit" in full
    assert "Status: BOOKED | Meaning: Order entered and booked" in full


def test_xlsx_sheets_and_header_rows(proc, samples):
    doc = proc.process(samples / "sample.xlsx")
    sheets = {s.metadata["sheet_name"] for s in doc.segments}
    assert sheets == {"Items", "Suppliers"}
    items = next(s for s in doc.segments if s.metadata["sheet_name"] == "Items")
    assert "Item: PM-100 | Description: Large dog crate with steel door | Price: 89.5" in items.text
    assert items.metadata["columns"] == ["Item", "Description", "Price"]


def test_pptx_slides_titles_notes(proc, samples):
    doc = proc.process(samples / "sample.pptx")
    assert [s.metadata["slide_number"] for s in doc.segments] == [1, 2]
    assert doc.segments[1].metadata["section_heading"] == "Warehouse Plan"
    assert "Speaker notes: Notes for Quarterly Review" in doc.segments[0].text


@pytest.mark.parametrize("name,ftype,needle", [
    ("sample.txt", "txt", "EDI 850"),
    ("sample.csv", "csv", "customer: Chewy"),
    ("sample.json", "json", "integration.objects: PO, Supplier"),
    ("sample.xml", "xml", "Petco"),
    ("sample.html", "html", "Returns are accepted within thirty days"),
    ("sample.md", "markdown", "adcmctl.sh"),
    ("sample.rtf", "rtf", "lockbox receipts"),
])
def test_text_formats(proc, samples, name, ftype, needle):
    doc = proc.process(samples / name)
    assert doc.file_type == ftype
    assert needle in text_of(doc)


def test_html_drops_scripts_and_keeps_sections(proc, samples):
    doc = proc.process(samples / "sample.html")
    assert "var x" not in text_of(doc)
    assert {"Returns Policy", "Refunds"} <= {s.metadata.get("section_heading") for s in doc.segments}
    assert doc.segments[0].metadata.get("document_title") == "Help Page"


def test_markdown_section_path(proc, samples):
    doc = proc.process(samples / "sample.md")
    paths = [s.metadata.get("section_path") for s in doc.segments]
    assert "Runbook > Restart concurrent managers" in paths


@pytest.mark.parametrize("name,ftype,units", [
    ("sample.sql", "sql", {"xdmc_demo_pkg", "xdmc_open_orders_v"}),
    ("sample.py", "python", {"area", "Shape"}),
    ("Sample.java", "java", {"Sample"}),
    ("sample.js", "javascript", {"greet", "square"}),
    ("sample.ts", "typescript", {"User", "describe"}),
])
def test_code_split_by_definitions(proc, samples, name, ftype, units):
    doc = proc.process(samples / name)
    assert doc.file_type == ftype and doc.is_code
    found = {s.metadata.get("section_heading") for s in doc.segments}
    assert units <= found, found
    # indentation preserved for code
    if ftype == "python":
        assert "    return math.pi" in text_of(doc)


@pytest.mark.skipif(not has_libreoffice(), reason="LibreOffice needed for legacy Office formats")
@pytest.mark.parametrize("name,needle", [("sample.doc", "credit limit"), ("sample.xls", "Large dog crate"),
                                         ("sample.ppt", "Warehouse Plan")])
def test_legacy_office(proc, samples, name, needle):
    if not (samples / name).exists():
        pytest.skip(f"{name} was not generated")
    assert needle in text_of(proc.process(samples / name))


def test_detect_by_magic_bytes(tmp_path, samples):
    no_ext = tmp_path / "blob_without_extension"
    no_ext.write_bytes((samples / "sample.docx").read_bytes())
    assert detect_file_type(no_ext) == "docx"
    pdf = tmp_path / "pdfdata"
    pdf.write_bytes((samples / "sample.pdf").read_bytes())
    assert detect_file_type(pdf) == "pdf"


def test_unsupported(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(bytes(range(256)) * 4)
    with pytest.raises(UnsupportedFileTypeError):
        detect_file_type(p)
