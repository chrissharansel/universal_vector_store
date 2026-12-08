"""
Generate sample documents for the test-suite (and for trying the app).

    python tests/make_samples.py [output_dir]      # default: tests/sample_docs

Creates PDF (text + scanned), DOCX, XLSX, PPTX, CSV, JSON, XML, HTML, MD, RTF, TXT,
SQL, PY, JAVA, JS, TS, PNG, and - when LibreOffice is installed - legacy DOC/XLS/PPT.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

LOREM = ("Oracle Database 19c stores the embeddings as BLOB columns. Each chunk keeps its page number. "
         "Semantic search ranks chunks with cosine similarity computed in Python. ")


def make_pdf(path: Path):
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    c = canvas.Canvas(str(path), pagesize=A4)
    pages = [
        ("Invoice Processing Guide", "Supplier invoices are validated against purchase orders before payment. "
         "Three-way matching compares the PO, the receipt and the invoice."),
        ("Inventory Transfers", "Subinventory transfers move on-hand quantity between locations. "
         "Lot and serial controlled items require the lot number at transfer time."),
    ]
    for title, body in pages:
        c.setFont("Helvetica-Bold", 16)
        c.drawString(72, 770, title)
        c.setFont("Helvetica", 11)
        y = 740
        for sentence in (body + " " + LOREM).split(". "):
            c.drawString(72, y, sentence.strip()[:95] + ".")
            y -= 18
        c.showPage()
    c.save()


def _text_image(lines, size=(1700, 900)):
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(img)
    font = None
    for candidate in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "arial.ttf"):
        try:
            font = ImageFont.truetype(candidate, 42)
            break
        except OSError:
            continue
    font = font or ImageFont.load_default()
    y = 60
    for line in lines:
        draw.text((60, y), line, fill="black", font=font)
        y += 70
    return img


SCANNED_LINES = ["Scanned warranty certificate", "The pump assembly is covered",
                 "for twenty four months from delivery.", "Claims require the original receipt."]


def make_scanned_pdf(path: Path):
    _text_image(SCANNED_LINES).save(str(path), "PDF", resolution=150)


def make_png(path: Path):
    _text_image(["Shipping label", "Deliver to warehouse dock seven", "Fragile handle with care"]).save(path)


def make_docx(path: Path):
    import docx
    d = docx.Document()
    d.core_properties.title = "Order Management Notes"
    d.add_heading("Order Management Notes", 0)
    d.add_heading("Sales Order Holds", level=1)
    d.add_paragraph("Credit check holds are applied when the customer exceeds the credit limit. "
                    "A credit manager releases the hold after review.")
    d.add_heading("Shipping", level=1)
    d.add_paragraph("Pick release allocates inventory and creates move orders for the warehouse.")
    t = d.add_table(rows=3, cols=2)
    for r, (a, b) in enumerate([("Status", "Meaning"), ("BOOKED", "Order entered and booked"),
                                ("CLOSED", "Order fully invoiced")]):
        t.cell(r, 0).text, t.cell(r, 1).text = a, b
    d.save(path)


def make_xlsx(path: Path):
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Items"
    ws.append(["Item", "Description", "Price"])
    ws.append(["PM-100", "Large dog crate with steel door", 89.5])
    ws.append(["PM-200", "Cat litter box with hood", 24])
    ws2 = wb.create_sheet("Suppliers")
    ws2.append(["Supplier", "Country"])
    ws2.append(["Acme Plastics", "Mexico"])
    wb.save(path)


def make_pptx(path: Path):
    from pptx import Presentation
    prs = Presentation()
    for title, body in [("Quarterly Review", "Revenue grew in the pet products segment."),
                        ("Warehouse Plan", "Consolidate two distribution centres into one hub.")]:
        s = prs.slides.add_slide(prs.slide_layouts[1])
        s.shapes.title.text = title
        s.placeholders[1].text = body
        s.notes_slide.notes_text_frame.text = f"Notes for {title}"
    prs.save(path)


def make_text_files(out: Path):
    (out / "sample.txt").write_text("Plain text file about EDI 850 inbound purchase orders.\n\n" + LOREM * 3)
    (out / "sample.csv").write_text("order_no,customer,amount\n1001,Petco,250.00\n1002,Chewy,975.10\n")
    (out / "sample.json").write_text(json.dumps({
        "integration": {"name": "Exlify", "direction": "inbound", "objects": ["PO", "Supplier"]},
        "schedule": {"frequency": "hourly"}}, indent=2))
    (out / "sample.xml").write_text(
        "<?xml version='1.0'?><orders><order id='1'><customer>Petco</customer><total>250</total></order>"
        "<order id='2'><customer>Chewy</customer><total>975</total></order></orders>")
    (out / "sample.html").write_text(
        "<html><head><title>Help Page</title><script>var x=1;</script></head><body>"
        "<h1>Returns Policy</h1><p>Returns are accepted within thirty days.</p>"
        "<h2>Refunds</h2><p>Refunds are issued to the original payment method.</p></body></html>")
    (out / "sample.md").write_text("# Runbook\n\nIntro text.\n\n## Restart concurrent managers\n\n"
                                   "Stop the managers with adcmctl.sh, then start them again.\n\n"
                                   "## Clear cache\n\nUse Functional Administrator to clear the cache.\n")
    (out / "sample.rtf").write_text(r"{\rtf1\ansi{\fonttbl\f0\fswiss Helvetica;}\f0\pard "
                                    r"Rich text memo about lockbox receipts and cash application.\par}")
    (out / "sample.sql").write_text(
        "-- utility package\nCREATE OR REPLACE PACKAGE BODY xdmc_demo_pkg AS\n"
        "  PROCEDURE log_msg(p_msg VARCHAR2) IS\n  BEGIN\n    dbms_output.put_line(p_msg);\n  END;\n"
        "END xdmc_demo_pkg;\n/\nCREATE OR REPLACE VIEW xdmc_open_orders_v AS\n"
        "SELECT header_id, order_number FROM oe_order_headers_all WHERE open_flag = 'Y';\n")
    (out / "sample.py").write_text(
        "import math\n\n\ndef area(r):\n    \"\"\"Circle area.\"\"\"\n    return math.pi * r * r\n\n\n"
        "class Shape:\n    def __init__(self, name):\n        self.name = name\n")
    (out / "Sample.java").write_text(
        "package demo;\n\npublic class Sample {\n    public int add(int a, int b) {\n        return a + b;\n    }\n}\n")
    (out / "sample.js").write_text(
        "export function greet(name) {\n  return `Hello ${name}`;\n}\n\nconst square = (x) => x * x;\n")
    (out / "sample.ts").write_text(
        "export interface User {\n  id: number;\n  name: string;\n}\n\n"
        "export function describe(u: User): string {\n  return `${u.id}: ${u.name}`;\n}\n")


def make_legacy(out: Path):
    exe = shutil.which("soffice") or shutil.which("libreoffice")
    if not exe:
        print("LibreOffice not found: skipping .doc/.xls/.ppt samples")
        return
    for src, fmt in (("sample.docx", "doc"), ("sample.xlsx", "xls"), ("sample.pptx", "ppt")):
        subprocess.run([exe, "--headless", "--convert-to", fmt, "--outdir", str(out), str(out / src)],
                       capture_output=True, timeout=180)


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    make_pdf(out / "sample.pdf")
    make_scanned_pdf(out / "scanned.pdf")
    make_png(out / "label.png")
    make_docx(out / "sample.docx")
    make_xlsx(out / "sample.xlsx")
    make_pptx(out / "sample.pptx")
    make_text_files(out)
    make_legacy(out)
    print(f"Sample documents written to {out}")
    for p in sorted(out.iterdir()):
        print(f"  {p.name}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "sample_docs")
