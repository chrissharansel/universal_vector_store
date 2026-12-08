"""
Universal document text extraction.

Detects the file type and extracts text as a list of Segments, each carrying
structural metadata (page_number, sheet_name, slide_number, section_heading...).
Scanned PDFs and images are OCR'd with Tesseract.
"""
from __future__ import annotations

import csv
import io
import json
import logging
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Iterable

from config import ProcessingConfig
from models import ExtractedDocument, Segment
from text_cleaning import clean_text

log = logging.getLogger(__name__)


class UnsupportedFileTypeError(Exception):
    pass


class ExtractionError(Exception):
    pass


# --------------------------------------------------------------------------- #
# File type detection
# --------------------------------------------------------------------------- #
EXTENSION_MAP: dict[str, str] = {
    ".pdf": "pdf",
    ".doc": "doc", ".docx": "docx",
    ".xls": "xls", ".xlsx": "xlsx", ".xlsm": "xlsx",
    ".ppt": "ppt", ".pptx": "pptx",
    ".txt": "txt", ".log": "txt",
    ".csv": "csv", ".tsv": "csv",
    ".json": "json",
    ".xml": "xml",
    ".html": "html", ".htm": "html",
    ".md": "markdown", ".markdown": "markdown",
    ".rtf": "rtf",
    ".sql": "sql", ".pls": "sql", ".pks": "sql", ".pkb": "sql", ".plsql": "sql",
    ".py": "python",
    ".java": "java",
    ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript", ".jsx": "javascript",
    ".ts": "typescript", ".tsx": "typescript",
    ".png": "image", ".jpg": "image", ".jpeg": "image", ".tif": "image",
    ".tiff": "image", ".bmp": "image", ".gif": "image", ".webp": "image",
}

CODE_TYPES = {"sql", "python", "java", "javascript", "typescript"}

MIME_TO_EXT: dict[str, str] = {
    "application/pdf": ".pdf",
    "application/msword": ".doc",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.ms-excel": ".xls",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    "application/vnd.ms-powerpoint": ".ppt",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
    "text/plain": ".txt", "text/csv": ".csv", "application/json": ".json",
    "application/xml": ".xml", "text/xml": ".xml", "text/html": ".html",
    "text/markdown": ".md", "application/rtf": ".rtf", "text/rtf": ".rtf",
    "application/sql": ".sql", "text/x-python": ".py", "text/x-java-source": ".java",
    "application/javascript": ".js", "text/javascript": ".js",
    "image/png": ".png", "image/jpeg": ".jpg", "image/tiff": ".tiff", "image/bmp": ".bmp",
}

SUPPORTED_EXTENSIONS = frozenset(EXTENSION_MAP)


def _sniff_magic(path: Path) -> str | None:
    """Fallback detection from leading bytes when the extension is missing/unknown."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(4096)
    except OSError:
        return None
    if head.startswith(b"%PDF"):
        return "pdf"
    if head.startswith(b"{\\rtf"):
        return "rtf"
    if head[:8] == b"\x89PNG\r\n\x1a\n" or head[:3] == b"\xff\xd8\xff" or head[:4] in (b"II*\x00", b"MM\x00*"):
        return "image"
    if head.startswith(b"PK\x03\x04"):
        # OOXML container: look for the main part name
        import zipfile
        try:
            with zipfile.ZipFile(path) as zf:
                names = set(zf.namelist())
            if "word/document.xml" in names:
                return "docx"
            if "xl/workbook.xml" in names:
                return "xlsx"
            if "ppt/presentation.xml" in names:
                return "pptx"
        except zipfile.BadZipFile:
            return None
    if head.startswith(b"\xd0\xcf\x11\xe0"):  # OLE2: legacy Office; type ambiguous
        return "doc"
    stripped = head.lstrip()
    if stripped[:1] in (b"{", b"["):
        return "json"
    if stripped[:5].lower() == b"<?xml":
        return "xml"
    if stripped[:15].lower().startswith((b"<!doctype html", b"<html")):
        return "html"
    try:
        head.decode("utf-8")
        return "txt"
    except UnicodeDecodeError:
        return None


def detect_file_type(path: str | Path) -> str:
    path = Path(path)
    ftype = EXTENSION_MAP.get(path.suffix.lower())
    if ftype:
        return ftype
    sniffed = _sniff_magic(path)
    if sniffed:
        return sniffed
    raise UnsupportedFileTypeError(f"Unsupported or unrecognised file type: {path.name}")


def is_supported(path: str | Path) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_EXTENSIONS


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def read_text_file(path: Path) -> str:
    """Read text trying common encodings (UTF-8 first, then Windows-1252, Latin-1)."""
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    try:
        from charset_normalizer import from_bytes  # optional
        best = from_bytes(raw).best()
        if best is not None:
            return str(best)
    except ImportError:
        pass
    return raw.decode("latin-1", errors="replace")


def _fmt_cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _rows_to_text(header: list[str] | None, rows: Iterable[list[str]]) -> str:
    """Render tabular rows. With a header, each row becomes 'col: value | col: value'."""
    lines = []
    for row in rows:
        if not any(c for c in row):
            continue
        if header:
            parts = [f"{h}: {v}" if h else v for h, v in zip(header, row) if v]
            parts += [v for v in row[len(header):] if v]
        else:
            parts = [v for v in row if v]
        lines.append(" | ".join(parts))
    return "\n".join(lines)


def _looks_like_header(row: list[str]) -> bool:
    filled = [c for c in row if c]
    if len(filled) < max(1, len(row) // 2):
        return False
    numeric = sum(1 for c in filled if re.fullmatch(r"[-+]?\d+(\.\d+)?", c))
    return numeric == 0 and len(set(filled)) == len(filled)


# --------------------------------------------------------------------------- #
# Processor
# --------------------------------------------------------------------------- #
class DocumentProcessor:
    def __init__(self, config: ProcessingConfig | None = None):
        self.cfg = config or ProcessingConfig()
        self._handlers: dict[str, Callable[[Path], list[Segment]]] = {
            "pdf": self._extract_pdf,
            "docx": self._extract_docx,
            "doc": self._extract_doc,
            "xlsx": self._extract_xlsx,
            "xls": self._extract_xls,
            "pptx": self._extract_pptx,
            "ppt": self._extract_ppt,
            "txt": self._extract_plain,
            "csv": self._extract_csv,
            "json": self._extract_json,
            "xml": self._extract_xml,
            "html": self._extract_html,
            "markdown": self._extract_markdown,
            "rtf": self._extract_rtf,
            "image": self._extract_image,
            **{t: self._extract_code for t in CODE_TYPES},
        }
        self._ocr_used = False
        if self.cfg.tesseract_cmd:
            try:
                import pytesseract
                pytesseract.pytesseract.tesseract_cmd = self.cfg.tesseract_cmd
            except ImportError:
                pass

    # ------------------------------------------------------------------ #
    def process(self, path: str | Path, file_type: str | None = None) -> ExtractedDocument:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        size_mb = path.stat().st_size / (1024 * 1024)
        if size_mb > self.cfg.max_file_size_mb:
            raise ExtractionError(
                f"{path.name} is {size_mb:.1f} MB, above MAX_FILE_SIZE_MB={self.cfg.max_file_size_mb}")

        ftype = file_type or detect_file_type(path)
        handler = self._handlers.get(ftype)
        if handler is None:
            raise UnsupportedFileTypeError(f"No extractor for type '{ftype}' ({path.name})")

        self._ocr_used = False
        is_code = ftype in CODE_TYPES
        try:
            raw_segments = handler(path)
        except (UnsupportedFileTypeError, ExtractionError):
            raise
        except Exception as exc:
            raise ExtractionError(f"Failed to extract {path.name} as {ftype}: {exc}") from exc

        segments = []
        for seg in raw_segments:
            text = clean_text(seg.text, preserve_layout=is_code or seg.metadata.get("preserve_layout", False))
            seg.metadata.pop("preserve_layout", None)
            if text:
                segments.append(Segment(text=text, metadata=seg.metadata))

        doc = ExtractedDocument(
            file_name=path.name,
            file_type=ftype,
            segments=segments,
            metadata={"file_size_bytes": path.stat().st_size, "segment_count": len(segments)},
            ocr_used=self._ocr_used,
            is_code=is_code,
        )
        doc.metadata["ocr_used"] = self._ocr_used
        log.info("Extracted %s (%s): %d segments, %d chars%s", path.name, ftype, len(segments),
                 doc.total_chars, " [OCR]" if self._ocr_used else "")
        return doc

    # ------------------------------------------------------------------ #
    # OCR
    # ------------------------------------------------------------------ #
    def _ocr_image(self, image) -> str:
        if not self.cfg.ocr_enabled:
            return ""
        try:
            import pytesseract
        except ImportError:
            log.warning("pytesseract not installed; OCR skipped")
            return ""
        try:
            text = pytesseract.image_to_string(image, lang=self.cfg.ocr_language)
            self._ocr_used = True
            return text
        except pytesseract.TesseractNotFoundError:
            log.warning("Tesseract binary not found; install it or set TESSERACT_CMD. OCR skipped")
            return ""

    def _extract_image(self, path: Path) -> list[Segment]:
        from PIL import Image, ImageSequence
        segments = []
        with Image.open(path) as img:
            for i, frame in enumerate(ImageSequence.Iterator(img), start=1):
                text = self._ocr_image(frame.convert("RGB"))
                if text.strip():
                    segments.append(Segment(text, {"page_number": i, "ocr": True}))
        return segments

    # ------------------------------------------------------------------ #
    # PDF
    # ------------------------------------------------------------------ #
    def _extract_pdf(self, path: Path) -> list[Segment]:
        segments: list[Segment] = []
        pages_needing_ocr: list[int] = []

        try:
            import pdfplumber
            with pdfplumber.open(path) as pdf:
                for i, page in enumerate(pdf.pages, start=1):
                    text = page.extract_text() or ""
                    if len(text.strip()) < self.cfg.ocr_min_page_chars:
                        pages_needing_ocr.append(i)
                        segments.append(Segment(text, {"page_number": i}))
                    else:
                        segments.append(Segment(text, {"page_number": i}))
                    page.flush_cache()  # keep memory flat on large PDFs
        except ImportError:
            from pypdf import PdfReader
            reader = PdfReader(str(path))
            for i, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                if len(text.strip()) < self.cfg.ocr_min_page_chars:
                    pages_needing_ocr.append(i)
                segments.append(Segment(text, {"page_number": i}))

        if pages_needing_ocr and self.cfg.ocr_enabled:
            log.info("%s: OCR on %d page(s) with little or no text layer", path.name, len(pages_needing_ocr))
            ocr_text = self._ocr_pdf_pages(path, pages_needing_ocr)
            for page_no, text in ocr_text.items():
                seg = segments[page_no - 1]
                if len(text.strip()) > len(seg.text.strip()):
                    seg.text = text
                    seg.metadata["ocr"] = True
        return segments

    def _ocr_pdf_pages(self, path: Path, page_numbers: list[int]) -> dict[int, str]:
        results: dict[int, str] = {}
        scale = self.cfg.ocr_dpi / 72.0
        try:
            import pypdfium2 as pdfium
            pdf = pdfium.PdfDocument(str(path))
            try:
                for page_no in page_numbers:
                    page = pdf[page_no - 1]
                    image = page.render(scale=scale).to_pil()
                    results[page_no] = self._ocr_image(image)
                    page.close()
            finally:
                pdf.close()
            return results
        except ImportError:
            pass
        try:
            from pdf2image import convert_from_path  # requires poppler
            for page_no in page_numbers:
                images = convert_from_path(str(path), dpi=self.cfg.ocr_dpi, first_page=page_no, last_page=page_no)
                if images:
                    results[page_no] = self._ocr_image(images[0])
        except ImportError:
            log.warning("Neither pypdfium2 nor pdf2image is installed; cannot OCR scanned PDF pages")
        return results

    # ------------------------------------------------------------------ #
    # Word
    # ------------------------------------------------------------------ #
    def _extract_docx(self, path: Path) -> list[Segment]:
        import docx
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        document = docx.Document(str(path))
        segments: list[Segment] = []
        heading_stack: list[str] = []
        buffer: list[str] = []
        current_heading = None

        def flush():
            if buffer:
                meta = {"section_heading": current_heading} if current_heading else {}
                if heading_stack:
                    meta["section_path"] = " > ".join(heading_stack)
                segments.append(Segment("\n\n".join(buffer), meta))
                buffer.clear()

        body = document.element.body
        for child in body.iterchildren():
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "p":
                para = Paragraph(child, document)
                text = para.text.strip()
                if not text:
                    continue
                style = (para.style.name or "") if para.style is not None else ""
                m = re.match(r"(?i)heading\s*(\d+)|title", style)
                if m:
                    flush()
                    level = int(m.group(1)) if m.group(1) else 1
                    heading_stack[:] = heading_stack[: level - 1] + [text]
                    current_heading = text
                    buffer.append(text)
                else:
                    buffer.append(text)
            elif tag == "tbl":
                table = Table(child, document)
                rows = [[_fmt_cell(c.text) for c in r.cells] for r in table.rows]
                if rows:
                    header = rows[0] if _looks_like_header(rows[0]) else None
                    body_rows = rows[1:] if header else rows
                    buffer.append(_rows_to_text(header, body_rows))
        flush()

        # Headers/footers rarely matter for search but core properties do
        props = document.core_properties
        if segments and props.title:
            segments[0].metadata.setdefault("document_title", props.title)
        return segments

    def _convert_with_libreoffice(self, path: Path, target_ext: str) -> Path:
        exe = shutil.which(self.cfg.libreoffice_cmd) or shutil.which("libreoffice")
        if not exe:
            raise ExtractionError(
                f"Converting legacy {path.suffix} files needs LibreOffice (set LIBREOFFICE_CMD)")
        outdir = Path(tempfile.mkdtemp(prefix="uvs_conv_"))
        cmd = [exe, "--headless", "--convert-to", target_ext, "--outdir", str(outdir), str(path)]
        proc = subprocess.run(cmd, capture_output=True, timeout=300)
        out = outdir / (path.stem + "." + target_ext)
        if proc.returncode != 0 or not out.exists():
            raise ExtractionError(f"LibreOffice conversion failed: {proc.stderr.decode(errors='replace')[:500]}")
        return out

    def _extract_doc(self, path: Path) -> list[Segment]:
        # OLE files with .doc extension may actually be xls/ppt; LibreOffice handles all.
        if shutil.which("antiword") and not (shutil.which(self.cfg.libreoffice_cmd) or shutil.which("libreoffice")):
            proc = subprocess.run(["antiword", str(path)], capture_output=True, timeout=120)
            if proc.returncode == 0:
                return [Segment(proc.stdout.decode("utf-8", errors="replace"), {})]
        converted = self._convert_with_libreoffice(path, "docx")
        try:
            return self._extract_docx(converted)
        finally:
            shutil.rmtree(converted.parent, ignore_errors=True)

    # ------------------------------------------------------------------ #
    # Excel
    # ------------------------------------------------------------------ #
    def _sheet_segments(self, sheet_name: str, rows: Iterable[list[str]]) -> list[Segment]:
        segments: list[Segment] = []
        header: list[str] | None = None
        block: list[list[str]] = []
        start_row = 1
        row_no = 0
        for row in rows:
            row_no += 1
            if header is None and not block and any(row):
                if _looks_like_header(row):
                    header = row
                    start_row = row_no + 1
                    continue
            if not any(row):
                continue
            block.append(row)
            if len(block) >= self.cfg.rows_per_segment:
                segments.append(Segment(_rows_to_text(header, block),
                                        {"sheet_name": sheet_name, "row_start": start_row, "row_end": row_no}))
                block = []
                start_row = row_no + 1
        if block:
            segments.append(Segment(_rows_to_text(header, block),
                                    {"sheet_name": sheet_name, "row_start": start_row, "row_end": row_no}))
        if header and segments:
            for s in segments:
                s.metadata["columns"] = [h for h in header if h][:50]
        return segments

    def _extract_xlsx(self, path: Path) -> list[Segment]:
        import openpyxl
        wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
        segments: list[Segment] = []
        try:
            for ws in wb.worksheets:
                rows = ([_fmt_cell(c) for c in r] for r in ws.iter_rows(values_only=True))
                segments.extend(self._sheet_segments(ws.title, rows))
        finally:
            wb.close()
        return segments

    def _extract_xls(self, path: Path) -> list[Segment]:
        try:
            import xlrd
        except ImportError:
            converted = self._convert_with_libreoffice(path, "xlsx")
            try:
                return self._extract_xlsx(converted)
            finally:
                shutil.rmtree(converted.parent, ignore_errors=True)
        book = xlrd.open_workbook(str(path), on_demand=True)
        segments: list[Segment] = []
        try:
            for sheet in book.sheets():
                rows = ([_fmt_cell(v) for v in sheet.row_values(r)] for r in range(sheet.nrows))
                segments.extend(self._sheet_segments(sheet.name, rows))
        finally:
            book.release_resources()
        return segments

    # ------------------------------------------------------------------ #
    # PowerPoint
    # ------------------------------------------------------------------ #
    def _extract_pptx(self, path: Path) -> list[Segment]:
        from pptx import Presentation
        from pptx.util import Emu  # noqa: F401  (import check)

        prs = Presentation(str(path))
        segments: list[Segment] = []

        def shape_text(shape) -> list[str]:
            out = []
            if getattr(shape, "has_text_frame", False) and shape.has_text_frame:
                t = shape.text_frame.text.strip()
                if t:
                    out.append(t)
            if getattr(shape, "has_table", False) and shape.has_table:
                rows = [[_fmt_cell(c.text) for c in r.cells] for r in shape.table.rows]
                if rows:
                    header = rows[0] if _looks_like_header(rows[0]) else None
                    out.append(_rows_to_text(header, rows[1:] if header else rows))
            if shape.shape_type == 6 and hasattr(shape, "shapes"):  # group
                for s in shape.shapes:
                    out.extend(shape_text(s))
            return out

        for i, slide in enumerate(prs.slides, start=1):
            title = None
            if slide.shapes.title is not None and slide.shapes.title.has_text_frame:
                title = slide.shapes.title.text_frame.text.strip() or None
            parts: list[str] = []
            for shape in slide.shapes:
                parts.extend(shape_text(shape))
            if slide.has_notes_slide:
                notes = slide.notes_slide.notes_text_frame.text.strip() if slide.notes_slide.notes_text_frame else ""
                if notes:
                    parts.append(f"Speaker notes: {notes}")
            meta = {"slide_number": i}
            if title:
                meta["section_heading"] = title
            if parts:
                segments.append(Segment("\n\n".join(parts), meta))
        return segments

    def _extract_ppt(self, path: Path) -> list[Segment]:
        converted = self._convert_with_libreoffice(path, "pptx")
        try:
            return self._extract_pptx(converted)
        finally:
            shutil.rmtree(converted.parent, ignore_errors=True)

    # ------------------------------------------------------------------ #
    # Text-like formats
    # ------------------------------------------------------------------ #
    def _extract_plain(self, path: Path) -> list[Segment]:
        return [Segment(read_text_file(path), {})]

    def _extract_csv(self, path: Path) -> list[Segment]:
        text = read_text_file(path)
        sample = text[:8192]
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        except csv.Error:
            dialect = csv.excel_tab if path.suffix.lower() == ".tsv" else csv.excel
        reader = csv.reader(io.StringIO(text), dialect)
        rows = ([_fmt_cell(c) for c in r] for r in reader)
        return self._sheet_segments(path.stem, rows)

    def _extract_json(self, path: Path) -> list[Segment]:
        text = read_text_file(path)
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            # JSON Lines fallback
            data = []
            for line in text.splitlines():
                line = line.strip()
                if line:
                    try:
                        data.append(json.loads(line))
                    except json.JSONDecodeError:
                        return [Segment(text, {})]

        segments: list[Segment] = []

        def flatten(obj, prefix="") -> list[str]:
            lines = []
            if isinstance(obj, dict):
                for k, v in obj.items():
                    lines.extend(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
            elif isinstance(obj, list):
                if all(not isinstance(x, (dict, list)) for x in obj):
                    vals = ", ".join(str(x) for x in obj if x is not None)
                    if vals:
                        lines.append(f"{prefix}: {vals}")
                else:
                    for i, v in enumerate(obj):
                        lines.extend(flatten(v, f"{prefix}[{i}]"))
            elif obj is not None and str(obj).strip():
                lines.append(f"{prefix}: {obj}" if prefix else str(obj))
            return lines

        # Top-level arrays / objects become one segment per record for better chunks
        if isinstance(data, list):
            for i, item in enumerate(data):
                lines = flatten(item)
                if lines:
                    segments.append(Segment("\n".join(lines), {"json_path": f"[{i}]"}))
        elif isinstance(data, dict):
            for k, v in data.items():
                lines = flatten(v, str(k))
                if lines:
                    segments.append(Segment("\n".join(lines), {"json_path": str(k), "section_heading": str(k)}))
        else:
            segments.append(Segment(str(data), {}))
        return segments

    def _extract_xml(self, path: Path) -> list[Segment]:
        try:
            from defusedxml.ElementTree import iterparse
        except ImportError:
            from xml.etree.ElementTree import iterparse  # noqa: S405
        lines: list[str] = []
        stack: list[str] = []
        for event, elem in iterparse(str(path), events=("start", "end")):
            tag = elem.tag.rsplit("}", 1)[-1] if isinstance(elem.tag, str) else str(elem.tag)
            if event == "start":
                stack.append(tag)
            else:
                text = (elem.text or "").strip()
                attrs = " ".join(f"{k.rsplit('}', 1)[-1]}={v}" for k, v in elem.attrib.items())
                if text or attrs:
                    path_str = "/".join(stack[-3:])
                    lines.append(f"{path_str}{' [' + attrs + ']' if attrs else ''}: {text}".rstrip(": "))
                stack.pop()
                elem.clear()  # free memory for large XML
        # group lines into segments of manageable size
        segments, block = [], []
        for line in lines:
            block.append(line)
            if len(block) >= 200:
                segments.append(Segment("\n".join(block), {}))
                block = []
        if block:
            segments.append(Segment("\n".join(block), {}))
        return segments

    def _extract_html(self, path: Path) -> list[Segment]:
        from bs4 import BeautifulSoup
        html = read_text_file(path)
        soup = BeautifulSoup(html, "html.parser")
        title = soup.title.get_text(strip=True) if soup.title else None
        for tag in soup(["script", "style", "noscript", "svg", "head", "nav", "footer"]):
            tag.decompose()

        segments: list[Segment] = []
        current_heading = None
        buffer: list[str] = []

        def flush():
            if buffer:
                meta = {"section_heading": current_heading} if current_heading else {}
                segments.append(Segment("\n\n".join(buffer), meta))
                buffer.clear()

        block_tags = ["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "pre", "td", "th", "blockquote", "dt", "dd"]
        for el in soup.find_all(block_tags):
            if el.find_parent(block_tags):  # avoid double counting nested blocks
                continue
            text = el.get_text(" ", strip=True)
            if not text:
                continue
            if el.name.startswith("h"):
                flush()
                current_heading = text
            buffer.append(text)
        flush()
        if not segments:  # unstructured HTML
            segments = [Segment(soup.get_text("\n", strip=True), {})]
        if title and segments:
            segments[0].metadata.setdefault("document_title", title)
        return segments

    def _extract_markdown(self, path: Path) -> list[Segment]:
        text = read_text_file(path)
        segments: list[Segment] = []
        heading_stack: list[str] = []
        buffer: list[str] = []
        in_fence = False

        def flush():
            body = "\n".join(buffer).strip()
            if body:
                meta = {}
                if heading_stack:
                    meta["section_heading"] = heading_stack[-1]
                    meta["section_path"] = " > ".join(heading_stack)
                segments.append(Segment(body, meta))
            buffer.clear()

        for line in text.splitlines():
            if line.strip().startswith(("```", "~~~")):
                in_fence = not in_fence
            m = None if in_fence else re.match(r"^(#{1,6})\s+(.*?)\s*#*\s*$", line)
            if m:
                flush()
                level = len(m.group(1))
                heading_stack[:] = heading_stack[: level - 1] + [m.group(2)]
                buffer.append(m.group(2))
            else:
                buffer.append(line)
        flush()
        return segments

    def _extract_rtf(self, path: Path) -> list[Segment]:
        raw = read_text_file(path)
        try:
            from striprtf.striprtf import rtf_to_text
            return [Segment(rtf_to_text(raw, errors="ignore"), {})]
        except ImportError:
            converted = self._convert_with_libreoffice(path, "docx")
            try:
                return self._extract_docx(converted)
            finally:
                shutil.rmtree(converted.parent, ignore_errors=True)

    # ------------------------------------------------------------------ #
    # Source code: split on top-level definitions so chunks follow code units
    # ------------------------------------------------------------------ #
    _CODE_BOUNDARIES = {
        "python": re.compile(r"^(?:async\s+def|def|class)\s+(\w+)", re.M),
        "java": re.compile(
            r"^\s{0,4}(?:public|private|protected|static|final|abstract|\s)*"
            r"(?:class|interface|enum|record|[\w<>\[\],\s]+?)\s+(\w+)\s*(?:\(|\{|extends|implements)", re.M),
        "javascript": re.compile(
            r"^(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function\s*\*?\s*(\w+)|class\s+(\w+)|"
            r"(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s*)?(?:\([^)]*\)|\w+)\s*=>)", re.M),
        "typescript": re.compile(
            r"^(?:export\s+)?(?:default\s+)?(?:abstract\s+)?(?:async\s+)?(?:function\s*\*?\s*(\w+)|"
            r"class\s+(\w+)|interface\s+(\w+)|type\s+(\w+)\s*=|enum\s+(\w+)|"
            r"(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s*)?(?:\([^)]*\)|\w+)\s*=>)", re.M),
        "sql": re.compile(
            r"^\s*(?:CREATE\s+(?:OR\s+REPLACE\s+)?(?:EDITIONABLE\s+|NONEDITIONABLE\s+)?"
            r"(?:PACKAGE\s+BODY|PACKAGE|PROCEDURE|FUNCTION|TRIGGER|VIEW|TABLE|TYPE\s+BODY|TYPE|"
            r"MATERIALIZED\s+VIEW|INDEX|SEQUENCE)\s+(?:[\w$#\"]+\.)?([\w$#\"]+)|"
            r"(?:PROCEDURE|FUNCTION)\s+([\w$#]+))", re.I | re.M),
    }

    def _extract_code(self, path: Path) -> list[Segment]:
        text = read_text_file(path)
        ftype = EXTENSION_MAP.get(path.suffix.lower(), "txt")
        pattern = self._CODE_BOUNDARIES.get(ftype)
        if not pattern:
            return [Segment(text, {"language": ftype})]
        matches = list(pattern.finditer(text))
        if not matches:
            return [Segment(text, {"language": ftype})]

        segments: list[Segment] = []
        line_of = lambda pos: text.count("\n", 0, pos) + 1  # noqa: E731
        if matches[0].start() > 0 and text[: matches[0].start()].strip():
            segments.append(Segment(text[: matches[0].start()],
                                    {"language": ftype, "section_heading": "(file header)", "line_start": 1}))
        for i, m in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            name = next((g for g in m.groups() if g), None)
            segments.append(Segment(text[m.start():end], {
                "language": ftype,
                "section_heading": name.strip('"') if name else None,
                "line_start": line_of(m.start()),
                "line_end": line_of(end),
            }))
        for s in segments:
            if s.metadata.get("section_heading") is None:
                s.metadata.pop("section_heading", None)
        return segments
