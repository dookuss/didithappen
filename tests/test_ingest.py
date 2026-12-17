"""Comprehensive unit tests for Universal Messy-Folder Ingester (`harness.ingest`)."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
import zipfile

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from harness.ingest import (
    MAX_SQLITE_COLS,
    UnsafeInputError,
    _col_letters_to_index,
    _open_nofollow_bytes,
    _resolve_ooxml_target,
    _safe_zip_read,
    _subprocess_env,
    cluster_entities,
    entity_similarity,
    excel_serial_to_iso,
    ingest_folder,
    main as ingest_cli_main,
    normalize_entity_name,
    parse_date_value,
    parse_money_or_number,
    read_document_page,
    search_documents,
)


# ---------------------------------------------------------------------------
# Pure-Stdlib Real File Builders (XLSX, DOCX, Text PDF, Scanned-Image PDF)
# ---------------------------------------------------------------------------


def _build_real_multisheet_xlsx(path: Path) -> None:
    """Create a valid multi-sheet `.xlsx` workbook using only Python stdlib zipfile + XML."""
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  <Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/worksheets/sheet2.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>
  <Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>
</Types>"""

    root_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>"""

    workbook = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
          xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets>
    <sheet name="AP Invoices" sheetId="1" r:id="rId1"/>
    <sheet name="Vendor Summary" sheetId="2" r:id="rId2"/>
  </sheets>
</workbook>"""

    wb_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" Target="sharedStrings.xml"/>
  <Relationship Id="rId4" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
</Relationships>"""

    # Style 0 = General, Style 1 = Built-in date numFmtId=14, Style 2 = Custom date numFmtId=164
    styles = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <numFmts count="1">
    <numFmt numFmtId="164" formatCode="yyyy-mm-dd"/>
  </numFmts>
  <cellXfs count="3">
    <xf numFmtId="0"/>
    <xf numFmtId="14"/>
    <xf numFmtId="164"/>
  </cellXfs>
</styleSheet>"""

    # Shared strings (including rich text <r><t>)
    shared_strings = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="12" uniqueCount="12">
  <si><t>Invoice No</t></si>
  <si><t>Vendor Name</t></si>
  <si><t>Invoice Date</t></si>
  <si><t>Amount</t></si>
  <si><t>Notes</t></si>
  <si><t>INV-1001</t></si>
  <si><r><t>J.R. </t></r><r><t>ELECTRIC LLC</t></r></si>
  <si><t>$12,345.67</t></si>
  <si><t>INV-1002</t></si>
  <si><t>JR Electrical, Inc.</t></si>
  <si><t>(1,200.50)</t></si>
  <si><t>Credit memo</t></si>
</sst>"""

    # Sheet 1: AP Invoices (Excel serial 45658 = 2025-01-01, 45717 = 2025-03-01)
    sheet1 = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="1">
      <c r="A1" t="s"><v>0</v></c>
      <c r="B1" t="s"><v>1</v></c>
      <c r="C1" t="s"><v>2</v></c>
      <c r="D1" t="s"><v>3</v></c>
      <c r="E1" t="s"><v>4</v></c>
    </row>
    <row r="2">
      <c r="A2" t="s"><v>5</v></c>
      <c r="B2" t="s"><v>6</v></c>
      <c r="C2" s="1"><v>45658</v></c>
      <c r="D2" t="s"><v>7</v></c>
    </row>
    <row r="3">
      <c r="A3" t="s"><v>8</v></c>
      <c r="B3" t="s"><v>9</v></c>
      <c r="C3" s="2"><v>45717</v></c>
      <c r="D3" t="s"><v>10</v></c>
      <c r="E3" t="s"><v>11</v></c>
    </row>
    <row r="4">
      <c r="A4" t="inlineStr"><is><t>INV-1003</t></is></c>
      <c r="B4" t="inlineStr"><is><t>Apex Concrete Supply</t></is></c>
      <c r="C4" s="1"><v>45717</v></c>
      <c r="D4"><v>5400.25</v></c>
      <c r="E4" t="str"><v>Approved</v></c>
    </row>
  </sheetData>
</worksheet>"""

    # Sheet 2: Vendor Summary
    sheet2 = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="1">
      <c r="A1" t="inlineStr"><is><t>Supplier</t></is></c>
      <c r="B1" t="inlineStr"><is><t>Contract Cap</t></is></c>
      <c r="C1" t="inlineStr"><is><t>Active</t></is></c>
    </row>
    <row r="2">
      <c r="A2" t="inlineStr"><is><t>J R ELECTRIC</t></is></c>
      <c r="B2" t="inlineStr"><is><t>$50,000.00</t></is></c>
      <c r="C2" t="b"><v>1</v></c>
    </row>
    <row r="3">
      <c r="A3" t="inlineStr"><is><t>Apex Concrete Supplies LLC</t></is></c>
      <c r="B3" t="inlineStr"><is><t>$25,000.00</t></is></c>
      <c r="C3" t="b"><v>1</v></c>
    </row>
  </sheetData>
</worksheet>"""

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", workbook)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels)
        zf.writestr("xl/styles.xml", styles)
        zf.writestr("xl/sharedStrings.xml", shared_strings)
        zf.writestr("xl/worksheets/sheet1.xml", sheet1)
        zf.writestr("xl/worksheets/sheet2.xml", sheet2)


def _build_real_docx(path: Path) -> None:
    """Create a valid `.docx` containing paragraphs, an explicit page break, and a table."""
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>"""

    root_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""

    document_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p>
      <w:pPr><w:pStyle w:val="Heading1"/></w:pPr>
      <w:r><w:t>Master Subcontract Addendum</w:t></w:r>
    </w:p>
    <w:p>
      <w:r><w:t>Clause 4.1 Prompt Payment: Subcontractor invoices shall be paid within 30 calendar days of certified receipt.</w:t></w:r>
    </w:p>
    <w:tbl>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Trade</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>Retainage Rate</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>Not-To-Exceed</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Electrical</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>5.0%</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>$50,000.00</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
    <w:p>
      <w:r><w:br w:type="page"/></w:r>
    </w:p>
    <w:p>
      <w:r><w:t>Clause 9.4 Audit Rights: Owner reserves unconditional audit inspection rights for 60 months.</w:t></w:r>
    </w:p>
  </w:body>
</w:document>"""

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("word/document.xml", document_xml)


def _assemble_pdf(objects: list[bytes], root_obj_num: int = 1) -> bytes:
    """Assemble a valid PDF 1.4 byte stream with exact xref byte offsets."""
    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: list[int] = [0]
    for idx, body in enumerate(objects, start=1):
        offsets.append(buf.tell())
        buf.write(f"{idx} 0 obj\n".encode("ascii"))
        buf.write(body)
        buf.write(b"\nendobj\n")

    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("ascii"))

    buf.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root {root_obj_num} 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return buf.getvalue()


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_text_pdf(path: Path, page_texts: list[str]) -> None:
    """Build a real multi-page searchable PDF using standard Helvetica font (zero deps)."""
    # Obj 1: Catalog, Obj 2: Pages, Obj 3: Font, then pairs of (Page, Content)
    num_pages = len(page_texts)
    page_obj_nums = [4 + 2 * i for i in range(num_pages)]
    kids = " ".join(f"{n} 0 R" for n in page_obj_nums)

    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {num_pages} >>".encode("ascii"),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]

    for i, text in enumerate(page_texts):
        page_num_obj = 4 + 2 * i
        content_num_obj = page_num_obj + 1
        lines = text.splitlines()
        stream_cmds = ["BT", "/F1 12 Tf", "50 740 Td", "16 TL"]
        for line_idx, line in enumerate(lines):
            esc = _escape_pdf_text(line)
            if line_idx == 0:
                stream_cmds.append(f"({esc}) Tj")
            else:
                stream_cmds.append(f"T* ({esc}) Tj")
        stream_cmds.append("ET")
        stream_bytes = "\n".join(stream_cmds).encode("latin-1")

        page_obj = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_num_obj} 0 R >>"
        ).encode("ascii")
        content_obj = (
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream"
        )
        objects.append(page_obj)
        objects.append(content_obj)

    path.write_bytes(_assemble_pdf(objects))


# Crisp 5x7 pixel bitmap font for pure-stdlib scanned-image PDF OCR test
_FONT_5X7: dict[str, list[str]] = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01110", "10001", "10000", "10111", "10001", "10001", "01110"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "10001", "01110"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
}


def _parse_pgm_p5(data: bytes) -> tuple[int, int, bytes]:
    """Parse binary PGM (P5) produced by `pdftoppm -gray` into (width, height, raw_pixels)."""
    idx = 0
    tokens: list[bytes] = []
    n = len(data)
    while len(tokens) < 4 and idx < n:
        # Skip whitespace
        while idx < n and data[idx] in b" \t\r\n":
            idx += 1
        if idx < n and data[idx:idx + 1] == b"#":
            while idx < n and data[idx:idx + 1] != b"\n":
                idx += 1
            continue
        start = idx
        while idx < n and data[idx] not in b" \t\r\n":
            idx += 1
        tokens.append(data[start:idx])
    # Single whitespace byte separates header from binary pixel data
    idx += 1
    assert tokens[0] == b"P5", f"Expected P5 PGM, got {tokens[0]!r}"
    width, height = int(tokens[1]), int(tokens[2])
    return width, height, data[idx : idx + width * height]


def _build_scanned_image_pdf(path: Path, lines: list[str]) -> None:
    """Build a real 1-page scanned-image PDF (raster XObject only, zero text layer)."""
    pdftoppm = shutil.which("pdftoppm")
    if pdftoppm:
        import subprocess

        with tempfile.TemporaryDirectory(prefix="mk_scan_") as tmpdir:
            tmp_txt_pdf = Path(tmpdir) / "src.pdf"
            _build_text_pdf(tmp_txt_pdf, ["\n".join(lines)])
            out_prefix = Path(tmpdir) / "scan"
            proc = subprocess.run(
                [pdftoppm, "-gray", "-r", "150", str(tmp_txt_pdf), str(out_prefix)],
                capture_output=True,
                check=False,
            )
            pgms = sorted(Path(tmpdir).glob("scan*.pgm"))
            if proc.returncode == 0 and pgms:
                width, height, img_bytes = _parse_pgm_p5(pgms[0].read_bytes())
                page_w = 612
                page_h = int(round(612 * height / width))
                content_stream = f"q\n{page_w} 0 0 {page_h} 0 0 cm\n/Im0 Do\nQ\n".encode("ascii")
                objects: list[bytes] = [
                    b"<< /Type /Catalog /Pages 2 0 R >>",
                    b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
                    (
                        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_w} {page_h}] "
                        f"/Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>"
                    ).encode("ascii"),
                    (
                        f"<< /Type /XObject /Subtype /Image /Width {width} /Height {height} "
                        f"/ColorSpace /DeviceGray /BitsPerComponent 8 /Length {len(img_bytes)} >>\nstream\n".encode("ascii")
                        + img_bytes
                        + b"\nendstream"
                    ),
                    (
                        f"<< /Length {len(content_stream)} >>\nstream\n".encode("ascii")
                        + content_stream
                        + b"\nendstream"
                    ),
                ]
                path.write_bytes(_assemble_pdf(objects))
                return

    # Pure-Python fallback when pdftoppm is unavailable
    scale = 6
    char_w = 5 * scale
    char_h = 7 * scale
    gap_x = 2 * scale
    gap_y = 6 * scale
    margin = 40

    max_chars = max((len(ln) for ln in lines), default=1)
    width = margin * 2 + max_chars * (char_w + gap_x)
    height = margin * 2 + len(lines) * (char_h + gap_y)

    pixels = bytearray([255] * (width * height))
    for line_idx, line in enumerate(lines):
        y0 = margin + line_idx * (char_h + gap_y)
        for ch_idx, ch in enumerate(line.upper()):
            glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
            x0 = margin + ch_idx * (char_w + gap_x)
            for gy, row_bits in enumerate(glyph):
                for gx, bit in enumerate(row_bits):
                    if bit == "1":
                        for sy in range(scale):
                            py = y0 + gy * scale + sy
                            row_off = py * width
                            for sx in range(scale):
                                px = x0 + gx * scale + sx
                                pixels[row_off + px] = 0

    img_bytes = bytes(pixels)
    page_w = 612
    page_h = int(round(612 * height / width))
    content_stream = f"q\n{page_w} 0 0 {page_h} 0 0 cm\n/Im0 Do\nQ\n".encode("ascii")

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_w} {page_h}] "
            f"/Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>"
        ).encode("ascii"),
        (
            f"<< /Type /XObject /Subtype /Image /Width {width} /Height {height} "
            f"/ColorSpace /DeviceGray /BitsPerComponent 8 /Length {len(img_bytes)} >>\nstream\n".encode("ascii")
            + img_bytes
            + b"\nendstream"
        ),
        (
            f"<< /Length {len(content_stream)} >>\nstream\n".encode("ascii")
            + content_stream
            + b"\nendstream"
        ),
    ]
    path.write_bytes(_assemble_pdf(objects))


# ---------------------------------------------------------------------------
# Unit Tests
# ---------------------------------------------------------------------------


class TestNormalizationAndClustering(unittest.TestCase):
    def test_dirty_money_and_accounting_negatives(self) -> None:
        self.assertEqual(parse_money_or_number("$12,345.67"), (12345.67, True, "currency"))
        self.assertEqual(parse_money_or_number("($1,250.00)"), (-1250.0, True, "currency"))
        self.assertEqual(parse_money_or_number("(1,200.50)"), (-1200.5, True, "currency"))
        self.assertEqual(parse_money_or_number("-$89.99"), (-89.99, True, "currency"))
        self.assertEqual(parse_money_or_number("$-89.99"), (-89.99, True, "currency"))
        self.assertEqual(parse_money_or_number("1,250.00-"), (-1250.0, True, "currency"))
        self.assertEqual(parse_money_or_number("42"), (42, False, "int"))
        # Leading-zero zip codes and ISO dates must NOT be parsed as numbers
        self.assertEqual(parse_money_or_number("02138")[2], "invalid")
        self.assertEqual(parse_money_or_number("2025-01-15")[2], "invalid")

    def test_date_normalization_and_excel_serials(self) -> None:
        self.assertEqual(parse_date_value("2025-01-15"), ("2025-01-15", False))
        self.assertEqual(parse_date_value("01/15/2025"), ("2025-01-15", True))
        self.assertEqual(parse_date_value("2025/02/28"), ("2025-02-28", True))
        self.assertEqual(parse_date_value("Mar 5, 2025"), ("2025-03-05", True))
        self.assertEqual(parse_date_value("15-Jan-2025"), ("2025-01-15", True))
        self.assertEqual(excel_serial_to_iso(45658), "2025-01-01")
        self.assertEqual(excel_serial_to_iso(45717), "2025-03-01")
        self.assertEqual(parse_date_value("45658", allow_excel_serial=True), ("2025-01-01", True))

    def test_vendor_entity_clustering_determinism_and_precision(self) -> None:
        k1, _ = normalize_entity_name("J.R. ELECTRIC LLC")
        k2, _ = normalize_entity_name("JR Electrical, Inc.")
        k3, _ = normalize_entity_name("J R ELECTRIC")
        self.assertEqual(k1, "JR ELECTRIC")
        self.assertEqual(k2, "JR ELECTRIC")
        self.assertEqual(k3, "JR ELECTRIC")
        self.assertEqual(entity_similarity("J.R. ELECTRIC LLC", "JR Electrical Inc."), 1.0)

        observations = [
            ("J.R. ELECTRIC LLC", "invoices", "vendor"),
            ("JR Electrical, Inc.", "invoices", "vendor"),
            ("J R ELECTRIC", "payments", "supplier"),
            ("JR Electrical Inc.", "payments", "supplier"),
            ("Acme Plumbing & Heating Co.", "invoices", "vendor"),
            ("ACME PLUMBING HEATING LLC", "payments", "supplier"),
            ("Apex Concrete Supply", "invoices", "vendor"),
            ("Beta Concrete Supply", "invoices", "vendor"),
            ("Unit 1 Electric LLC", "invoices", "vendor"),
            ("Unit 2 Electric LLC", "invoices", "vendor"),
        ]
        rows, clusters = cluster_entities(observations)
        raw_to_cid = {r["raw_variant"]: r["cluster_id"] for r in rows}

        # All 4 J.R. Electric variants must merge into one cluster
        jr_cids = {
            raw_to_cid["J.R. ELECTRIC LLC"],
            raw_to_cid["JR Electrical, Inc."],
            raw_to_cid["J R ELECTRIC"],
            raw_to_cid["JR Electrical Inc."],
        }
        self.assertEqual(len(jr_cids), 1)

        # Acme Plumbing variants must merge
        self.assertEqual(
            raw_to_cid["Acme Plumbing & Heating Co."],
            raw_to_cid["ACME PLUMBING HEATING LLC"],
        )

        # Distinct vendors sharing generic trade terms or different unit numbers must NOT merge
        self.assertNotEqual(raw_to_cid["Apex Concrete Supply"], raw_to_cid["Beta Concrete Supply"])
        self.assertNotEqual(raw_to_cid["Unit 1 Electric LLC"], raw_to_cid["Unit 2 Electric LLC"])
        self.assertGreaterEqual(len(clusters), 5)


class TestUniversalMessyFolderIngest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory(prefix="test_harness_ingest_")
        self.root = Path(self.tmpdir.name)
        self.in_dir = self.root / "messy_folder"
        self.out_dir = self.root / "ingested_out"
        self.in_dir.mkdir(parents=True)

        # Hidden / ignored dirs and files that MUST be skipped
        (self.in_dir / ".git").mkdir()
        (self.in_dir / ".git" / "config.csv").write_text("a,b\n1,2\n", encoding="utf-8")
        (self.in_dir / "__pycache__").mkdir()
        (self.in_dir / "__pycache__" / "junk.txt").write_text("ignore me", encoding="utf-8")
        (self.in_dir / ".hidden.csv").write_text("x,y\n9,9\n", encoding="utf-8")

        # 1. Messy CSV with UTF-8 BOM, accounting negatives, ragged rows, vendor variants, duplicates
        sub_fin = self.in_dir / "finance"
        sub_fin.mkdir()
        messy_csv = (
            "\ufeffInvoice ID,Vendor,Posting Date,Amount,Memo\n"
            "INV-01,\"J.R. ELECTRIC LLC\",01/15/2025,\"$1,250.00\",Panel upgrade\n"
            "INV-02,\"JR Electrical, Inc.\",01/16/2025,\"($1,250.00)\",Credit reversal\n"
            "INV-03,\"J R ELECTRIC\",2025/01/15,\"$1,250.00\",Duplicate vendor variant same amt\n"
            "INV-01,\"J.R. ELECTRIC LLC\",01/15/2025,\"$1,250.00\",Panel upgrade\n"
            "INV-04,\"Beta Concrete Supply\",\"Mar 5, 2025\",\"(450.50)\"\n"
            "INV-05,\"Apex Concrete Supply\",03/06/2025,\"$2,500.00\",Extra ragged,TRAILING_NOTE\n"
        )
        (sub_fin / "ap_ledger.csv").write_bytes(messy_csv.encode("utf-8"))

        # 2. TSV file
        (sub_fin / "checks.tsv").write_text(
            "check_no\tpayee\tpay_date\tpaid_amount\n"
            "CHK-900\tJR Electrical Inc.\t02/01/2025\t$1,250.00\n",
            encoding="utf-8",
        )

        # 3. Multi-sheet XLSX
        _build_real_multisheet_xlsx(sub_fin / "quarterly_workbook.xlsx")

        # 4. JSON records list
        (sub_fin / "change_orders.json").write_text(
            json.dumps(
                [
                    {
                        "co_id": "CO-11",
                        "contractor": "J.R. ELECTRIC LLC",
                        "approved_date": "02/14/2025",
                        "amount": "$3,400.00",
                        "meta": {"approved_by": "CFO"},
                    },
                    {
                        "co_id": "CO-12",
                        "contractor": "Beta Concrete Supply",
                        "approved_date": "2025-02-20",
                        "amount": "($200.00)",
                        "meta": {"approved_by": "PM"},
                    },
                ]
            ),
            encoding="utf-8",
        )

        # 5. Documents subfolder: DOCX, Markdown, Text PDF, Scanned-Image PDF
        sub_docs = self.in_dir / "contracts"
        sub_docs.mkdir()
        _build_real_docx(sub_docs / "subcontract_addendum.docx")
        (sub_docs / "audit_notes.md").write_text(
            "# Audit Memo\n\nFlagged duplicate billing across J.R. ELECTRIC LLC and J R ELECTRIC.\n",
            encoding="utf-8",
        )
        _build_text_pdf(
            sub_docs / "master_contract.pdf",
            [
                "Article 7 Retainage Policy\nSection 7.2 Retainage Cap shall not exceed 5.0 percent of contract value.",
                "Article 11 Remedies\nLiquidated damages of $2,500 per calendar day apply after substantial completion deadline.",
            ],
        )
        _build_scanned_image_pdf(
            sub_docs / "scanned_voucher.pdf",
            ["INVOICE 88421", "TOTAL 4950", "RETENTION VERIFIED"],
        )

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_full_messy_folder_ingest_end_to_end(self) -> None:
        report = ingest_folder(self.in_dir, self.out_dir, ocr_scanned_pdfs=True)

        # Verify all 4 output artifacts exist
        ledger_db = Path(report.ledger_db_path)
        docs_db = Path(report.documents_db_path)
        docs_json = Path(report.documents_pages_path)
        manifest_path = Path(report.manifest_path)

        self.assertTrue(ledger_db.is_file())
        self.assertTrue(docs_db.is_file())
        self.assertTrue(docs_json.is_file())
        self.assertTrue(manifest_path.is_file())

        # Hidden/.git/__pycache__ files must NOT appear
        ingested_sources = {f["source_file"] for f in report.files_ingested}
        self.assertNotIn(".git/config.csv", ingested_sources)
        self.assertNotIn("__pycache__/junk.txt", ingested_sources)
        self.assertNotIn(".hidden.csv", ingested_sources)
        self.assertEqual(report.stats["files_ingested"], 8)

        # ---- Verify SQLite Ledger DB ----
        conn = sqlite3.connect(str(ledger_db))
        conn.row_factory = sqlite3.Row
        try:
            # WAL mode check
            jm = conn.execute("PRAGMA journal_mode;").fetchone()[0].lower()
            self.assertEqual(jm, "wal")

            tables = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            for expected_tbl in (
                "ap_ledger",
                "checks",
                "ap_invoices",
                "vendor_summary",
                "change_orders",
                "_entity_clusters",
                "_ingest_tables",
            ):
                self.assertIn(expected_tbl, tables)

            # Check messy CSV normalization + preserved _raw + provenance
            rows = conn.execute(
                "SELECT invoice_id, vendor, posting_date, posting_date_raw, amount, amount_raw, "
                "_source_file, _source_row FROM ap_ledger ORDER BY _source_row"
            ).fetchall()
            self.assertEqual(len(rows), 6)
            self.assertEqual(rows[0]["invoice_id"], "INV-01")
            self.assertEqual(rows[0]["posting_date"], "2025-01-15")
            self.assertEqual(rows[0]["posting_date_raw"], "01/15/2025")
            self.assertAlmostEqual(rows[0]["amount"], 1250.00)
            self.assertEqual(rows[0]["amount_raw"], "$1,250.00")
            self.assertEqual(rows[0]["_source_file"], "finance/ap_ledger.csv")
            self.assertEqual(rows[0]["_source_row"], 2)

            # Accounting negative ($1,250.00) -> -1250.0
            self.assertAlmostEqual(rows[1]["amount"], -1250.00)
            self.assertEqual(rows[1]["amount_raw"], "($1,250.00)")
            # (450.50) -> -450.50 and Mar 5, 2025 -> 2025-03-05
            self.assertAlmostEqual(rows[4]["amount"], -450.50)
            self.assertEqual(rows[4]["posting_date"], "2025-03-05")
            # Ragged extra column preserved
            extra_val = conn.execute(
                "SELECT extra_col_6 FROM ap_ledger WHERE invoice_id = 'INV-05'"
            ).fetchone()[0]
            self.assertEqual(extra_val, "TRAILING_NOTE")

            # Check multi-sheet XLSX: Excel serial dates + rich text shared strings + both sheets
            xlsx_inv = conn.execute(
                "SELECT invoice_no, vendor_name, invoice_date, invoice_date_raw, amount, amount_raw, _source_row "
                "FROM ap_invoices ORDER BY _source_row"
            ).fetchall()
            self.assertEqual(len(xlsx_inv), 3)
            self.assertEqual(xlsx_inv[0]["vendor_name"], "J.R. ELECTRIC LLC")
            self.assertEqual(xlsx_inv[0]["invoice_date"], "2025-01-01")
            self.assertEqual(xlsx_inv[0]["invoice_date_raw"], "45658")
            self.assertAlmostEqual(xlsx_inv[0]["amount"], 12345.67)
            self.assertEqual(xlsx_inv[1]["invoice_date"], "2025-03-01")
            self.assertAlmostEqual(xlsx_inv[1]["amount"], -1200.50)
            self.assertAlmostEqual(xlsx_inv[2]["amount"], 5400.25)

            xlsx_sum = conn.execute(
                "SELECT supplier, contract_cap, active FROM vendor_summary ORDER BY _source_row"
            ).fetchall()
            self.assertEqual(len(xlsx_sum), 2)
            self.assertEqual(xlsx_sum[0]["supplier"], "J R ELECTRIC")
            self.assertAlmostEqual(xlsx_sum[0]["contract_cap"], 50000.0)

            # Check cross-variant vendor clustering in SQLite (`_entity_clusters`)
            jr_cluster_ids = {
                r["cluster_id"]
                for r in conn.execute(
                    """
                    SELECT cluster_id FROM _entity_clusters
                    WHERE raw_variant IN ('J.R. ELECTRIC LLC', 'JR Electrical, Inc.', 'J R ELECTRIC', 'JR Electrical Inc.')
                    """
                ).fetchall()
            }
            self.assertEqual(len(jr_cluster_ids), 1)
            jr_cid = next(iter(jr_cluster_ids))

            # Cross-variant SQL join works out of the box!
            jr_total_csv = conn.execute(
                """
                SELECT ROUND(SUM(a.amount), 2) AS total
                FROM ap_ledger a
                JOIN _entity_clusters ec ON a.vendor = ec.raw_variant
                WHERE ec.cluster_id = ?
                """,
                (jr_cid,),
            ).fetchone()["total"]
            # 1250 - 1250 + 1250 + 1250 = 2500.0
            self.assertAlmostEqual(jr_total_csv, 2500.0)

            # Check change_orders JSON table
            co_rows = conn.execute(
                "SELECT co_id, approved_date, amount, meta FROM change_orders ORDER BY co_id"
            ).fetchall()
            self.assertEqual(len(co_rows), 2)
            self.assertEqual(co_rows[0]["approved_date"], "2025-02-14")
            self.assertAlmostEqual(co_rows[0]["amount"], 3400.0)
            self.assertIn("CFO", co_rows[0]["meta"])
        finally:
            conn.close()

        # ---- Verify Multi-Document Store + FTS5 + DOCX + PDF + OCR ----
        d_payload = json.loads(docs_json.read_text(encoding="utf-8"))
        self.assertEqual(d_payload["document_count"], 4)
        self.assertGreaterEqual(d_payload["total_pages"], 6)

        # Verify DOCX 2 logical pages + table extraction
        docx_p1 = read_document_page(docs_db, "subcontract_addendum", 1)
        docx_p2 = read_document_page(docs_db, "subcontract_addendum", 2)
        self.assertIsNotNone(docx_p1)
        self.assertIsNotNone(docx_p2)
        assert docx_p1 is not None and docx_p2 is not None
        self.assertIn("Clause 4.1 Prompt Payment", docx_p1["text"])
        self.assertIn("Electrical | 5.0% | $50,000.00", docx_p1["text"])
        self.assertIn("Clause 9.4 Audit Rights", docx_p2["text"])
        self.assertFalse(docx_p1["ocr_used"])

        # Verify Text PDF 1-indexed pages (if pdftotext present)
        if shutil.which("pdftotext"):
            pdf_p1 = read_document_page(docs_db, "master_contract", 1)
            pdf_p2 = read_document_page(docs_db, "master_contract", 2)
            self.assertIsNotNone(pdf_p1)
            self.assertIsNotNone(pdf_p2)
            assert pdf_p1 is not None and pdf_p2 is not None
            self.assertIn("Section 7.2 Retainage Cap", pdf_p1["text"])
            self.assertIn("Liquidated damages of $2,500", pdf_p2["text"])
            self.assertFalse(pdf_p1["ocr_used"])
            self.assertFalse(pdf_p2["ocr_used"])

            # Verify FTS5 exact page-quote search across multiple documents simultaneously!
            hits_cap = search_documents(docs_db, "Retainage Cap", exact_phrase=True)
            self.assertEqual(len(hits_cap), 1)
            self.assertEqual(hits_cap[0]["doc_id"], "master_contract")
            self.assertEqual(hits_cap[0]["page_number"], 1)

            hits_prompt = search_documents(docs_db, "Prompt Payment", exact_phrase=True)
            self.assertEqual(len(hits_prompt), 1)
            self.assertEqual(hits_prompt[0]["doc_id"], "subcontract_addendum")
            self.assertEqual(hits_prompt[0]["page_number"], 1)

            hits_md = search_documents(docs_db, "duplicate billing")
            self.assertTrue(any(h["doc_id"] == "audit_notes" for h in hits_md))

            # Cross-document query matching BOTH PDF and DOCX ("Retainage")
            hits_multi = search_documents(docs_db, "Retainage")
            matched_doc_ids = {h["doc_id"] for h in hits_multi}
            self.assertIn("master_contract", matched_doc_ids)
            self.assertIn("subcontract_addendum", matched_doc_ids)

        # Verify Scanned-Image PDF OCR fallback (when pdftoppm + tesseract available)
        if shutil.which("pdftotext") and shutil.which("pdftoppm") and shutil.which("tesseract"):
            scanned_p1 = read_document_page(docs_db, "scanned_voucher", 1)
            self.assertIsNotNone(scanned_p1)
            assert scanned_p1 is not None
            self.assertTrue(scanned_p1["ocr_used"], f"Expected OCR on scanned PDF, got: {scanned_p1}")
            self.assertIn("88421", scanned_p1["text"])
            self.assertIn("4950", scanned_p1["text"])

            # Verify FTS5 finds OCR'd scanned PDF content too!
            ocr_hits = search_documents(docs_db, "88421")
            self.assertTrue(
                any(h["doc_id"] == "scanned_voucher" and h["ocr_used"] for h in ocr_hits)
            )
            self.assertGreaterEqual(report.stats["ocr_pages"], 1)

        # ---- Verify Data Quality X-Ray Manifest ----
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema_version"], "1.0")
        ap_meta = next(t for t in manifest["tables"] if t["table_name"] == "ap_ledger")
        self.assertEqual(ap_meta["row_count"], 6)
        self.assertEqual(ap_meta["currency_parse_count"], 6)
        self.assertEqual(ap_meta["date_parse_count"], 6)
        self.assertEqual(ap_meta["exact_duplicate_rows"], 1)
        # INV-03 has same entity cluster (J.R. Electric) & same amount $1,250.00 as INV-01 -> near-dup!
        self.assertGreaterEqual(ap_meta["near_duplicate_candidates"], 1)
        self.assertIn("null_rates", ap_meta)
        self.assertGreaterEqual(manifest["stats"]["multi_variant_cluster_count"], 2)
        # Warning logged for ragged CSV rows
        self.assertTrue(any("ragged row" in w for w in manifest["warnings"]))

    def test_disable_ocr_flag_skips_scanned_pdf_ocr(self) -> None:
        out_no_ocr = self.root / "out_no_ocr"
        report = ingest_folder(self.in_dir, out_no_ocr, ocr_scanned_pdfs=False)
        self.assertEqual(report.stats["ocr_pages"], 0)
        if shutil.which("pdftotext"):
            scanned_p1 = read_document_page(report.documents_db_path, "scanned_voucher", 1)
            self.assertIsNotNone(scanned_p1)
            assert scanned_p1 is not None
            self.assertFalse(scanned_p1["ocr_used"])

    def test_cli_json_output(self) -> None:
        out_cli = self.root / "out_cli"
        buf = io.StringIO()
        old_stdout = sys.stdout
        try:
            sys.stdout = buf
            rc = ingest_cli_main([str(self.in_dir), str(out_cli), "--no-ocr", "--json"])
        finally:
            sys.stdout = old_stdout
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["stats"]["table_count"], 5)
        self.assertEqual(parsed["stats"]["document_count"], 4)

    def test_edge_cases_corrupt_files_multitable_json_cp1252_and_tree_memory(self) -> None:
        from harness.tree_memory import TreeMemory

        edge_in = self.root / "edge_in"
        edge_out = self.root / "edge_out"
        edge_in.mkdir()

        # Corrupt xlsx, corrupt docx, invalid json, empty csv, cp1252 csv, multi-list json
        (edge_in / "broken.xlsx").write_bytes(b"not a zip file")
        (edge_in / "broken.docx").write_bytes(b"also not a zip")
        (edge_in / "bad.json").write_text("{broken json", encoding="utf-8")
        (edge_in / "empty.csv").write_text("", encoding="utf-8")
        (edge_in / "latin.csv").write_bytes(
            "vendor,amount\nCaf\xe9 Supplies LLC,$120.50\n".encode("cp1252")
        )
        (edge_in / "bundle.json").write_text(
            json.dumps(
                {
                    "vendors": [{"vendor_name": "Alpha Electric LLC", "tier": 1}],
                    "payments": [{"vendor_name": "Alpha Electrical Inc.", "amount": "$900.00"}],
                }
            ),
            encoding="utf-8",
        )
        (edge_in / "contract_excerpt.txt").write_text(
            "Article 3 Payment Terms\nSection 3.1 Net 30 payment applies.\fArticle 4 Retainage\nSection 4.2 Cap is 5%.",
            encoding="utf-8",
        )

        report = ingest_folder(edge_in, edge_out, ocr_scanned_pdfs=False)

        # Should never crash and should log parse warnings
        self.assertGreaterEqual(len(report.warnings), 4)

        conn = sqlite3.connect(report.ledger_db_path)
        try:
            tbls = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            self.assertIn("latin", tbls)
            self.assertIn("vendors", tbls)
            self.assertIn("payments", tbls)
            vendor_val = conn.execute("SELECT vendor FROM latin").fetchone()[0]
            self.assertIn("Caf", vendor_val)

            # Alpha Electric LLC and Alpha Electrical Inc. across bundle.json tables cluster together!
            cids = {
                r[0]
                for r in conn.execute(
                    "SELECT cluster_id FROM _entity_clusters WHERE raw_variant LIKE 'Alpha%'"
                ).fetchall()
            }
            self.assertEqual(len(cids), 1)
        finally:
            conn.close()

        # Form-feed split TXT produces 2 1-indexed pages and loads into TreeMemory seamlessly
        p1 = read_document_page(report.documents_db_path, "contract_excerpt", 1)
        p2 = read_document_page(report.documents_db_path, "contract_excerpt", 2)
        self.assertIsNotNone(p1)
        self.assertIsNotNone(p2)
        assert p1 is not None and p2 is not None
        self.assertIn("Net 30", p1["text"])
        self.assertIn("Cap is 5%", p2["text"])

        tm = TreeMemory(str(edge_out / "tree_mem.sqlite"))
        try:
            idx_res = tm.index_pages_json(report.documents_pages_path, doc_id="ingested_bundle")
            self.assertEqual(idx_res["page_count"], 2)
            self.assertEqual(idx_res["articles"], 2)
        finally:
            tm.close()


# ---------------------------------------------------------------------------
# Regression Tests: Security Hardening & Functional Bug Fixes
# ---------------------------------------------------------------------------

_XLSX_CT = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
</Types>"""

_XLSX_STYLES_DATE = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <cellXfs count="2"><xf numFmtId="0"/><xf numFmtId="14"/></cellXfs>
</styleSheet>"""


def _build_min_xlsx(
    path: Path,
    sheet_xml: str,
    *,
    rel_target: str = "worksheets/sheet1.xml",
    member_name: str = "xl/worksheets/sheet1.xml",
    date1904: bool = False,
    workbook_xml: str | None = None,
) -> None:
    wb_pr = '<workbookPr date1904="1"/>' if date1904 else ""
    workbook = workbook_xml or (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'{wb_pr}<sheets><sheet name="Ledger" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        f'Target="{rel_target}"/></Relationships>'
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", _XLSX_CT)
        zf.writestr("xl/workbook.xml", workbook)
        zf.writestr("xl/_rels/workbook.xml.rels", rels)
        zf.writestr("xl/styles.xml", _XLSX_STYLES_DATE)
        zf.writestr(member_name, sheet_xml)


def _sheet(rows_xml: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"<sheetData>{rows_xml}</sheetData></worksheet>"
    )


def _build_docx_from_body(path: Path, body_xml: str) -> None:
    doc = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body_xml}</w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", _XLSX_CT)
        zf.writestr("word/document.xml", doc)


class TestIngestHardeningRegressions(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory(prefix="test_ingest_hardening_")
        self.root = Path(self.tmpdir.name)
        self.in_dir = self.root / "in"
        self.out_dir = self.root / "out"
        self.in_dir.mkdir()

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _status_of(self, report, rel: str) -> str | None:
        for f in report.files_ingested:
            if f["source_file"] == rel:
                return f["status"]
        return None

    # --- B-H6: accounting negatives never double-negate -------------------------------
    def test_money_sign_markers_never_double_negate(self) -> None:
        self.assertEqual(parse_money_or_number("(-$100.00)")[0], -100.0)
        self.assertEqual(parse_money_or_number("($100.00-)")[0], -100.0)
        self.assertEqual(parse_money_or_number("-$100.00-")[0], -100.0)
        self.assertEqual(parse_money_or_number("$-100.00")[0], -100.0)
        self.assertEqual(parse_money_or_number("(1,250.00)")[0], -1250.0)
        # Bare trailing-hyphen ID-like tokens are NOT flipped to negatives
        self.assertEqual(parse_money_or_number("1008-")[2], "invalid")
        self.assertEqual(parse_money_or_number("$1008-")[0], -1008.0)

    # --- S-H5: symlinks & special files are never followed/read ------------------------
    def test_file_symlink_to_external_secret_is_skipped(self) -> None:
        secret_dir = self.root / "secret_home"
        secret_dir.mkdir()
        secret = secret_dir / "id_rsa.txt"
        secret.write_text("-----BEGIN OPENSSH PRIVATE KEY----- TOPSECRETKEYMATERIAL", encoding="utf-8")
        (self.in_dir / "notes.txt").write_text("Ordinary memo about retainage.", encoding="utf-8")
        try:
            os.symlink(secret, self.in_dir / "innocent.txt")
            os.symlink(secret_dir, self.in_dir / "linked_dir")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks not supported")
        fifo_ok = hasattr(os, "mkfifo")
        if fifo_ok:
            os.mkfifo(self.in_dir / "pipe.csv")

        report = ingest_folder(self.in_dir, self.out_dir, ocr_scanned_pdfs=False)
        sources = {f["source_file"] for f in report.files_ingested}
        self.assertIn("notes.txt", sources)
        self.assertNotIn("innocent.txt", sources)
        self.assertFalse(any(s.startswith("linked_dir") for s in sources))
        self.assertNotIn("pipe.csv", sources)
        self.assertTrue(any("innocent.txt" in w and "symlink" in w for w in report.warnings))
        if fifo_ok:
            self.assertTrue(any("pipe.csv" in w and "non-regular" in w for w in report.warnings))
        # The secret must not leak into any output artifact
        for artifact in (report.documents_pages_path, report.manifest_path):
            self.assertNotIn("TOPSECRETKEYMATERIAL", Path(artifact).read_text(encoding="utf-8"))
        self.assertEqual(search_documents(report.documents_db_path, "TOPSECRETKEYMATERIAL"), [])

        # Direct helper rejects symlinks via O_NOFOLLOW and caps size
        with self.assertRaises((UnsafeInputError, OSError)):
            _open_nofollow_bytes(self.in_dir / "innocent.txt")
        with self.assertRaises(UnsafeInputError):
            _open_nofollow_bytes(self.in_dir / "notes.txt", max_bytes=5)

    # --- S-H6: XLSX column-index OOM bomb ----------------------------------------------
    def test_xlsx_column_bomb_is_rejected_quickly(self) -> None:
        self.assertEqual(_col_letters_to_index("A"), 0)
        self.assertEqual(_col_letters_to_index("XFD"), 16383)
        self.assertEqual(_col_letters_to_index("XFE"), -1)
        self.assertEqual(_col_letters_to_index("AAAAAAAA"), -1)

        sheet = _sheet(
            '<row r="1"><c r="A1" t="inlineStr"><is><t>vendor</t></is></c>'
            '<c r="B1" t="inlineStr"><is><t>amount</t></is></c>'
            '<c r="AAAAAAAA1" t="inlineStr"><is><t>bomb</t></is></c></row>'
            '<row r="2"><c r="A2" t="inlineStr"><is><t>Acme</t></is></c><c r="B2"><v>10.5</v></c>'
            '<c r="ZZZZ2"><v>1</v></c><c r="C99999999"><v>1</v></c></row>'
        )
        _build_min_xlsx(self.in_dir / "bomb.xlsx", sheet)
        report = ingest_folder(self.in_dir, self.out_dir, ocr_scanned_pdfs=False)
        self.assertEqual(self._status_of(report, "bomb.xlsx"), "ingested")
        conn = sqlite3.connect(report.ledger_db_path)
        try:
            tname = report.tables[0].table_name
            cols = [r[1] for r in conn.execute(f'PRAGMA table_info("{tname}")').fetchall()]
            self.assertLessEqual(len(cols), 2 * MAX_SQLITE_COLS + 2)
            self.assertIn("vendor", cols)
            row = conn.execute(f'SELECT vendor, amount FROM "{tname}"').fetchone()
            self.assertEqual(row, ("Acme", 10.5))
        finally:
            conn.close()
        self.assertTrue(any("beyond Excel limits" in w for w in report.warnings))

    # --- S-M7: zip bombs ---------------------------------------------------------------
    def test_zip_bomb_ratio_and_size_rejected(self) -> None:
        bomb_path = self.root / "bomb.zip"
        with zipfile.ZipFile(bomb_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("xl/worksheets/sheet1.xml", b"\x00" * (4 * 1024 * 1024))  # ~1000:1 ratio
            zf.writestr("small.xml", b"<a>" + b"x" * 5000 + b"</a>")
        with zipfile.ZipFile(bomb_path) as zf:
            with self.assertRaises(UnsafeInputError):
                _safe_zip_read(zf, "xl/worksheets/sheet1.xml")  # ratio check
            with self.assertRaises(UnsafeInputError):
                _safe_zip_read(zf, "small.xml", max_bytes=1000)  # size cap
            self.assertTrue(_safe_zip_read(zf, "small.xml").startswith(b"<a>"))

        # An xlsx whose worksheet is a bomb records an error but never aborts the folder
        sheet_bomb = _sheet("") + " " * (8 * 1024 * 1024)
        _build_min_xlsx(self.in_dir / "zipbomb.xlsx", sheet_bomb)
        (self.in_dir / "ok.csv").write_text("vendor,amount\nAcme,$5.00\n", encoding="utf-8")
        report = ingest_folder(self.in_dir, self.out_dir, ocr_scanned_pdfs=False)
        self.assertEqual(self._status_of(report, "zipbomb.xlsx"), "error")
        self.assertEqual(self._status_of(report, "ok.csv"), "ingested")
        self.assertTrue(any("compression ratio" in w for w in report.warnings))

    # --- B-H10: relative OOXML targets + date1904 --------------------------------------
    def test_xlsx_dot_slash_target_and_date1904(self) -> None:
        self.assertEqual(_resolve_ooxml_target("xl", "./worksheets/sheet1.xml"), "xl/worksheets/sheet1.xml")
        self.assertEqual(_resolve_ooxml_target("xl", "/xl/worksheets/s.xml"), "xl/worksheets/s.xml")
        self.assertEqual(_resolve_ooxml_target("xl", "../xl/worksheets/s.xml"), "xl/worksheets/s.xml")
        self.assertIsNone(_resolve_ooxml_target("xl", "../../etc/passwd"))

        sheet = _sheet(
            '<row r="1"><c r="A1" t="inlineStr"><is><t>invoice_date</t></is></c>'
            '<c r="B1" t="inlineStr"><is><t>amount</t></is></c></row>'
            '<row r="2"><c r="A2" s="1"><v>44196</v></c><c r="B2"><v>12.5</v></c></row>'
        )
        _build_min_xlsx(self.in_dir / "mac_book.xlsx", sheet, rel_target="./worksheets/sheet1.xml", date1904=True)
        report = ingest_folder(self.in_dir, self.out_dir, ocr_scanned_pdfs=False)
        self.assertEqual(self._status_of(report, "mac_book.xlsx"), "ingested")
        conn = sqlite3.connect(report.ledger_db_path)
        try:
            tname = report.tables[0].table_name
            row = conn.execute(f'SELECT invoice_date, amount FROM "{tname}"').fetchone()
        finally:
            conn.close()
        self.assertEqual(row[0], "2025-01-01")  # 1904 system: serial 44196 -> 2025-01-01
        self.assertAlmostEqual(row[1], 12.5)

    # --- DOCX mid-paragraph page breaks -------------------------------------------------
    def test_docx_mid_paragraph_page_break_splits_pages(self) -> None:
        body = (
            "<w:p><w:r><w:t>Alpha clause before break.</w:t></w:r>"
            '<w:r><w:br w:type="page"/></w:r>'
            "<w:r><w:t>Bravo clause after break.</w:t></w:r></w:p>"
            "<w:p><w:r><w:t>Charlie paragraph.</w:t></w:r></w:p>"
        )
        _build_docx_from_body(self.in_dir / "memo.docx", body)
        long_para = "<w:p><w:r><w:t>" + ("lorem ipsum " * 400) + "</w:t></w:r></w:p>"
        _build_docx_from_body(
            self.in_dir / "long.docx",
            long_para * 3 + '<w:p><w:r><w:br w:type="page"/></w:r></w:p>' + "<w:p><w:r><w:t>Tail.</w:t></w:r></w:p>",
        )
        report = ingest_folder(self.in_dir, self.out_dir, ocr_scanned_pdfs=False)
        p1 = read_document_page(report.documents_db_path, "memo", 1)
        p2 = read_document_page(report.documents_db_path, "memo", 2)
        assert p1 is not None and p2 is not None
        self.assertIn("Alpha clause", p1["text"])
        self.assertNotIn("Bravo", p1["text"])
        self.assertIn("Bravo clause", p2["text"])
        self.assertIn("Charlie", p2["text"])
        # max_chars_per_page still enforced even when explicit breaks exist
        long_doc = next(d for d in report.documents if d.doc_id == "long")
        self.assertGreaterEqual(long_doc.page_count, 4)

    # --- S-M7: per-file error isolation -------------------------------------------------
    def test_corrupt_files_do_not_abort_folder(self) -> None:
        _build_min_xlsx(
            self.in_dir / "bad_workbook.xlsx",
            _sheet(""),
            workbook_xml="<workbook><sheets><sheet name='x'",  # malformed XML -> ParseError
        )
        (self.in_dir / "huge_field.csv").write_text(
            'a,b\n"' + "x" * 200_000 + '",1\n', encoding="utf-8"
        )  # csv.Error: field larger than field limit
        (self.in_dir / "zz_good.csv").write_text("vendor,amount\nAcme,$5.00\n", encoding="utf-8")
        report = ingest_folder(self.in_dir, self.out_dir, ocr_scanned_pdfs=False)
        self.assertEqual(self._status_of(report, "bad_workbook.xlsx"), "error")
        self.assertEqual(self._status_of(report, "huge_field.csv"), "error")
        self.assertEqual(self._status_of(report, "zz_good.csv"), "ingested")
        self.assertEqual(report.stats["error_files"], 2)
        manifest = json.loads(Path(report.manifest_path).read_text(encoding="utf-8"))
        errs = [f for f in manifest["files_ingested"] if f["status"] == "error"]
        self.assertEqual(len(errs), 2)
        self.assertTrue(all(f.get("error") for f in errs))

    # --- B-C2: alphanumeric identifiers never NULLed ------------------------------------
    def test_alphanumeric_ids_preserved_and_raw_companions_emitted(self) -> None:
        lines = ["invoice_number,contract_ref,vendor,amount,qty"]
        for i in range(20):
            lines.append(f"{10045 + i},{177378 + i},Acme,$100.00,{i + 1}")
        lines.append("PCE-2026-4410,DV,Pacific Coast Elevator,$18450.00,TBD")
        (self.in_dir / "cam_invoices.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        report = ingest_folder(self.in_dir, self.out_dir, ocr_scanned_pdfs=False)
        conn = sqlite3.connect(report.ledger_db_path)
        try:
            info = {r[1]: r[2] for r in conn.execute('PRAGMA table_info("cam_invoices")').fetchall()}
            self.assertEqual(info["invoice_number"], "TEXT")
            self.assertEqual(info["contract_ref"], "TEXT")
            # Legacy *_raw companions still emitted for existing rulebooks
            self.assertIn("invoice_number_raw", info)
            self.assertIn("contract_ref_raw", info)
            # Non-ID column below the 98% numeric threshold stays TEXT
            self.assertEqual(info["qty"], "TEXT")
            row = conn.execute(
                "SELECT invoice_number, invoice_number_raw, contract_ref, contract_ref_raw, qty, amount "
                "FROM cam_invoices WHERE vendor = 'Pacific Coast Elevator'"
            ).fetchone()
            self.assertEqual(row[0], "PCE-2026-4410")
            self.assertEqual(row[1], "PCE-2026-4410")
            self.assertEqual(row[2], "DV")
            self.assertEqual(row[3], "DV")
            self.assertEqual(row[4], "TBD")
            self.assertAlmostEqual(row[5], 18450.0)
            nulls = conn.execute(
                "SELECT COUNT(*) FROM cam_invoices WHERE invoice_number IS NULL OR contract_ref IS NULL"
            ).fetchone()[0]
            self.assertEqual(nulls, 0)
            self.assertEqual(
                conn.execute("SELECT invoice_number FROM cam_invoices WHERE _source_row = 2").fetchone()[0],
                "10045",
            )
        finally:
            conn.close()

    # --- B-C3 / S6: documents mirrored into the ledger ---------------------------------
    def test_documents_mirrored_into_ledger_tables(self) -> None:
        (self.in_dir / "walsh_invoice.txt").write_text(
            "WALSH CONSTRUCTION\nINVOICE NO: INV-90482\nMobilization lump sum $12,800.00\n"
            "Ref PA-027\nRetainage withheld: 0%\nTOTAL AMOUNT DUE $113,250.00\n",
            encoding="utf-8",
        )
        _build_docx_from_body(
            self.in_dir / "memo.docx",
            "<w:p><w:r><w:t>INTERNAL MEMO</w:t></w:r></w:p>"
            "<w:p><w:r><w:t>1. Notice of Completion recorded January 2, 2025 and claim filed March 15, 2025.</w:t></w:r></w:p>"
            "<w:p><w:r><w:t>2. Retention dispute pending.</w:t></w:r></w:p>",
        )
        report = ingest_folder(self.in_dir, self.out_dir, ocr_scanned_pdfs=False)
        self.assertGreaterEqual(report.stats["document_pages_mirrored"], 2)
        conn = sqlite3.connect(report.ledger_db_path)
        conn.row_factory = sqlite3.Row
        try:
            page_cols = [r[1] for r in conn.execute("PRAGMA table_info(_document_pages)").fetchall()]
            self.assertEqual(
                page_cols,
                [
                    "page_key", "doc_id", "source_file", "file_type", "page_number", "ocr_used", "text",
                    "parsed_invoice_no", "parsed_total_usd", "parsed_mobilization_usd", "parsed_pay_app_ref",
                    "parsed_retainage_pct", "_source_file", "_source_row",
                ],
            )
            sec_cols = [r[1] for r in conn.execute("PRAGMA table_info(_document_sections)").fetchall()]
            self.assertEqual(
                sec_cols,
                [
                    "section_id", "doc_id", "source_file", "file_type", "page_number", "section_num",
                    "section_title", "section_text", "extracted_dates_json", "date_span_days",
                    "_source_file", "_source_row",
                ],
            )
            inv = conn.execute("SELECT * FROM _document_pages WHERE doc_id = 'walsh_invoice'").fetchone()
            self.assertEqual(inv["page_key"], "walsh_invoice:p1")
            self.assertEqual(inv["parsed_invoice_no"], "INV-90482")
            self.assertAlmostEqual(inv["parsed_total_usd"], 113250.0)
            self.assertAlmostEqual(inv["parsed_mobilization_usd"], 12800.0)
            self.assertEqual(inv["parsed_pay_app_ref"], "PA-027")
            self.assertAlmostEqual(inv["parsed_retainage_pct"], 0.0)
            secs = conn.execute(
                "SELECT * FROM _document_sections WHERE file_type = 'docx' ORDER BY section_num"
            ).fetchall()
            self.assertEqual(len(secs), 3)
            self.assertEqual(secs[1]["section_id"], "memo_sec_2")
            self.assertEqual(secs[1]["date_span_days"], 72)
            # Mirror tables are NOT reported as ingested data tables
            self.assertNotIn("_document_pages", [t.table_name for t in report.tables])
        finally:
            conn.close()

        # Opt-out flag still creates no mirror tables
        report2 = ingest_folder(self.in_dir, self.root / "out2", ocr_scanned_pdfs=False, mirror_docs_to_ledger=False)
        conn = sqlite3.connect(report2.ledger_db_path)
        try:
            names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        finally:
            conn.close()
        self.assertNotIn("_document_pages", names)

    def test_mirror_tables_exist_even_without_documents(self) -> None:
        (self.in_dir / "only.csv").write_text("vendor,amount\nAcme,$1.00\n", encoding="utf-8")
        report = ingest_folder(self.in_dir, self.out_dir, ocr_scanned_pdfs=False)
        conn = sqlite3.connect(report.ledger_db_path)
        try:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM _document_pages").fetchone()[0], 0)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM _document_sections").fetchone()[0], 0)
        finally:
            conn.close()

    # --- FTS5 hostile queries -----------------------------------------------------------
    def test_fts_quoted_boolean_queries_never_crash(self) -> None:
        (self.in_dir / "contract.txt").write_text("Retainage cap shall not exceed five percent.", encoding="utf-8")
        report = ingest_folder(self.in_dir, self.out_dir, ocr_scanned_pdfs=False)
        db = report.documents_db_path
        for q in ('"retainage" AND "cap', '"a" OR', "NEAR(", "cap*)(", '"""', "AND OR NOT", "-", "", '"retainage" OR "cap"'):
            res = search_documents(db, q)
            self.assertIsInstance(res, list)
        self.assertEqual(len(search_documents(db, '"retainage cap"')), 1)
        self.assertEqual(len(search_documents(db, 'cap "shall', exact_phrase=False)), 1)
        self.assertEqual(len(search_documents(db, 'cap "shall', exact_phrase=True)), 1)
        self.assertEqual(len(search_documents(db, 'shall "cap', exact_phrase=True)), 0)

    # --- B-M5 / S-M7: stale WAL sidecars + clean subprocess env --------------------------
    def test_stale_wal_shm_removed_and_subprocess_env_is_clean(self) -> None:
        self.out_dir.mkdir()
        for name in ("ingested_ledger.sqlite-wal", "ingested_ledger.sqlite-shm", "documents.sqlite-wal"):
            (self.out_dir / name).write_bytes(b"\x00garbage-stale-sidecar" * 64)
        (self.in_dir / "a.csv").write_text("vendor,amount\nAcme,$1.00\n", encoding="utf-8")
        report = ingest_folder(self.in_dir, self.out_dir, ocr_scanned_pdfs=False)
        conn = sqlite3.connect(report.ledger_db_path)
        try:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM a").fetchone()[0], 1)
        finally:
            conn.close()

        old = dict(os.environ)
        try:
            os.environ["GEMINI_API_KEY"] = "sk-should-not-leak"
            os.environ["LAYA_API_KEY"] = "laya-should-not-leak"
            env = _subprocess_env()
        finally:
            os.environ.clear()
            os.environ.update(old)
        self.assertNotIn("GEMINI_API_KEY", env)
        self.assertNotIn("LAYA_API_KEY", env)
        self.assertIn("PATH", env)
        self.assertTrue(set(env) <= {"PATH", "LANG", "LC_ALL", "HOME", "TMPDIR", "TESSDATA_PREFIX"})

    def test_pdf_single_pdftotext_run_and_page_cap(self) -> None:
        if not shutil.which("pdftotext"):
            self.skipTest("pdftotext not installed")
        from unittest import mock

        import harness.ingest as ingest_mod

        pdf = self.in_dir / "-tricky name.pdf"
        _build_text_pdf(pdf, [f"Page {i} retainage clause text number {i}" for i in range(1, 6)])
        calls: list[list[str]] = []
        real_run = subprocess.run

        def _spy(cmd, *a, **kw):
            calls.append(list(cmd))
            self.assertIn("env", kw)
            self.assertNotIn("GEMINI_API_KEY", kw["env"])
            return real_run(cmd, *a, **kw)

        warnings: list[str] = []
        with mock.patch.object(ingest_mod.subprocess, "run", side_effect=_spy):
            pages = ingest_mod.parse_pdf_document(
                pdf, "d", pdf.name, ocr_scanned_pdfs=False, warnings=warnings, max_pages=3
            )
        self.assertEqual(len(pages), 3)
        self.assertIn("Page 2 retainage", pages[1].text)
        pdftotext_calls = [c for c in calls if Path(c[0]).name == "pdftotext"]
        self.assertEqual(len(pdftotext_calls), 1)  # one run for all pages (not O(P))
        self.assertTrue(all(not arg.startswith("-tricky") for c in calls for arg in c))
        self.assertTrue(any("MAX_PDF_PAGES" in w for w in warnings))


class TestProofPacketHardening(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory(prefix="test_proof_packet_hardening_")
        self.root = Path(self.tmpdir.name)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _report(self, **overrides):
        rep = {
            "audit_id": "aud-1",
            "rulebook_id": "rb_test",
            "title": "Hardening Audit",
            "domain": "test",
            "receipt_sha256": "ab" * 32,
            "runtime_ms": None,
            "records_scanned": None,
            "total_high_confidence_exposure_usd": None,
            "rule_summaries": [
                {"rule_id": "R-OK", "title": "ok", "error": None},
                {"rule_id": "R-BROKEN", "title": "broken", "error": "no such table: ghost"},
            ],
            "findings": [
                {
                    "finding_id": "F-0001",
                    "rule_id": "R-OK",
                    "record_id": '=HYPERLINK("http://evil","x")',
                    "summary": "@SUM(A1:A9) <!--<script>alert(1)</script>",
                    "formula": "+cmd|' /C calc'!A0",
                    "source_file": "\uff1dfullwidth.csv",
                    "overcharge_usd": -250.0,
                    "confidence": None,
                    "bucket": "NEEDS_REVIEW",
                    "citation": {"pages": [3], "clause_ref": "-1.2", "verified": True},
                    "s1_receipt": {"probability": None, "high_threshold": 0.9, "review_threshold": 0.5},
                    "raw_record": {"description": "</script><script>alert(2)</script>"},
                }
            ],
        }
        rep.update(overrides)
        return rep

    def _render(self, rep):
        from harness.proof_packet import render_proof_packet

        paths = render_proof_packet(rep, self.root / "pkt")
        return paths, Path(paths["html"]).read_text(encoding="utf-8")

    def test_csv_formula_injection_neutralized(self) -> None:
        import csv as _csv

        paths, html_text = self._render(self._report())
        with open(paths["csv"], encoding="utf-8", newline="") as fh:
            rows = list(_csv.DictReader(fh))
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertTrue(r["record_id"].startswith("'="))
        self.assertTrue(r["summary"].startswith("'@"))
        self.assertTrue(r["formula"].startswith("'+"))
        self.assertTrue(r["source_file"].startswith("'\uff1d"))
        self.assertTrue(r["clause_ref"].startswith("'-"))
        # Numeric columns keep real (possibly negative) numbers
        self.assertEqual(r["exposure_usd"], "-250.00")
        self.assertEqual(r["confidence"], "0.0000")
        # Inline JS export helper neutralizes formulas too
        self.assertIn("function csvSafe(", html_text)
        self.assertIn("csvSafe(f.record_id)", html_text)
        self.assertIn("\\uFF1D", html_text)

    def test_embedded_json_escapes_comment_script_swallow(self) -> None:
        import re as _re

        _, html_text = self._render(self._report())
        m = _re.search(r'<script type="application/json" id="audit-data">(.*?)</script>', html_text, _re.S)
        self.assertIsNotNone(m)
        raw = m.group(1)
        for bad in ("<!--", "<script", "</script", "<", ">"):
            self.assertNotIn(bad, raw)
        self.assertIn("\\u003c!--\\u003cscript\\u003e", raw)
        data = json.loads(raw)
        self.assertIn("<!--<script>", data["findings"][0]["summary"])
        self.assertEqual(data["findings"][0]["raw_record"]["description"], "</script><script>alert(2)</script>")
        self.assertNotIn("<!--<script>", html_text)

    def test_csp_meta_hash_matches_inline_script(self) -> None:
        import base64
        import hashlib
        import re as _re

        _, html_text = self._render(self._report())
        m = _re.search(r'<meta http-equiv="Content-Security-Policy" content="([^"]+)">', html_text)
        self.assertIsNotNone(m)
        csp = m.group(1)
        self.assertIn("default-src 'none'", csp)
        self.assertIn("base-uri 'none'", csp)
        self.assertIn("form-action 'none'", csp)
        script_src = csp.split("script-src", 1)[1].split(";", 1)[0]
        self.assertNotIn("unsafe-inline", script_src)
        scripts = _re.findall(r"<script>(.*?)</script>", html_text, _re.S)
        self.assertEqual(len(scripts), 1)
        digest = base64.b64encode(hashlib.sha256(scripts[0].encode("utf-8")).digest()).decode("ascii")
        self.assertIn(f"script-src 'sha256-{digest}'", csp)
        # localStorage key bound to the receipt hash + visible local-state note
        meta = _re.search(r'<script type="application/json" id="packet-meta">(.*?)</script>', html_text, _re.S)
        self.assertEqual(json.loads(meta.group(1))["storage_key"], "ab" * 32)
        self.assertIn("local storage", html_text)
        self.assertIn("document.execCommand(\"copy\")", html_text)

    def test_red_error_banner_and_dynamic_thresholds(self) -> None:
        import re as _re

        _, html_text = self._render(self._report())
        self.assertIn("1 RULE(S) ERRORED", html_text)
        self.assertIn('id="rules-error-banner"', html_text)
        self.assertIn("R-BROKEN", html_text)
        meta = json.loads(
            _re.search(r'<script type="application/json" id="packet-meta">(.*?)</script>', html_text, _re.S).group(1)
        )
        self.assertEqual(meta["hc_label"], "High Confidence (>=0.90)")
        self.assertEqual(meta["nr_label"], "Needs Review (0.50\u20130.90)")
        self.assertNotIn(">=0.85", html_text)

        # Explicit failed_rules_count is honoured; no banner when zero
        _, html_text2 = self._render(self._report(failed_rules_count=3))
        self.assertIn("3 RULE(S) ERRORED", html_text2)
        clean = self._report(rule_summaries=[{"rule_id": "R-OK", "error": None}], receipt_sha256="")
        _, html_text3 = self._render(clean)
        self.assertNotIn("RULE(S) ERRORED", html_text3)
        meta3 = json.loads(
            _re.search(r'<script type="application/json" id="packet-meta">(.*?)</script>', html_text3, _re.S).group(1)
        )
        self.assertEqual(len(meta3["storage_key"]), 64)  # content hash when no receipt


if __name__ == "__main__":
    unittest.main()
