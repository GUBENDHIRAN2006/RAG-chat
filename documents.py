"""Extract text, tables, and images from PDF, Word (.docx/.doc), and text/web files."""
import csv
import io
import json
from pathlib import Path
import re

import pdfplumber
from PyPDF2 import PdfReader
from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

import scraper

SUPPORTED_EXTENSIONS = {
    ".pdf", ".docx", ".doc", ".txt", ".md", ".csv", ".tsv",
    ".json", ".html", ".htm", ".xhtml", ".php", ".xml",
}


def _decode_bytes(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "utf-16", "cp1252", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _extract_pdf(filename: str, data: bytes, image_dir=None):
    """Extract per-page text, tables, and embedded images from a PDF."""
    sections = []
    images = []
    seen_hashes = set()

    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for page_num, page in enumerate(pdf.pages, 1):
            parts = []
            text = (page.extract_text() or "").strip()
            if text:
                parts.append(text)
            for table in page.extract_tables() or []:
                rows = []
                for row in table:
                    cells = [" ".join((c or "").split()) for c in row]
                    cells = [c for c in cells if c]
                    if cells:
                        rows.append(" | ".join(cells))
                if rows:
                    parts.append("\n".join(rows))
            combined = "\n\n".join(parts).strip()
            if combined:
                sections.append({
                    "title": f"{filename} (Page {page_num})",
                    "url": f"file://{filename}#page={page_num}",
                    "text": combined,
                    "source_type": "pdf",
                })

    try:
        reader = PdfReader(io.BytesIO(data))
        for page_num, page in enumerate(reader.pages, 1):
            for idx, im_file in enumerate(getattr(page, "images", []) or [], 1):
                res = scraper.save_image_bytes(im_file.data, image_dir=image_dir)
                if not res:
                    continue
                path, digest = res
                if digest in seen_hashes:
                    continue
                seen_hashes.add(digest)
                images.append({
                    "path": path,
                    "hash": digest,
                    "url": f"file://{filename}#page={page_num}&img={idx}",
                    "caption": f"{filename} | Page {page_num}",
                    "page": f"file://{filename}#page={page_num}",
                    "page_title": f"{filename} (Page {page_num})",
                    "source_type": "pdf",
                })
    except Exception:
        pass

    return sections, images


def _iter_docx_blocks(doc):
    """Yield Paragraph and Table objects in document reading order."""
    body = doc.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, doc)
        elif isinstance(child, CT_Tbl):
            yield Table(child, doc)


def _extract_docx(filename: str, data: bytes, image_dir=None):
    """Extract paragraphs, tables, headers/footers, and embedded images from .docx."""
    doc = Document(io.BytesIO(data))
    blocks = []

    for section in doc.sections:
        for hdr_ftr in (section.header, section.footer):
            lines = [" ".join(p.text.split()) for p in hdr_ftr.paragraphs if p.text.strip()]
            if lines:
                blocks.extend(lines)

    for item in _iter_docx_blocks(doc):
        if isinstance(item, Paragraph):
            txt = " ".join(item.text.split())
            if txt:
                blocks.append(txt)
        elif isinstance(item, Table):
            for row in item.rows:
                cells = [" ".join(c.text.split()) for c in row.cells]
                cells = [c for c in cells if c]
                if cells:
                    blocks.append(" | ".join(cells))

    deduped = list(dict.fromkeys(blocks))
    sections = []
    if deduped:
        sections.append({
            "title": filename,
            "url": f"file://{filename}",
            "text": "\n".join(deduped),
            "source_type": "word",
        })

    images, seen_hashes = [], set()
    for idx, rel in enumerate(doc.part.related_parts.values(), 1):
        ct = getattr(rel, "content_type", "")
        if not ct.startswith("image/"):
            continue
        res = scraper.save_image_bytes(getattr(rel, "blob", b""), image_dir=image_dir)
        if not res:
            continue
        path, digest = res
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        images.append({
            "path": path,
            "hash": digest,
            "url": f"file://{filename}#img={idx}",
            "caption": f"{filename} | Embedded image {idx}",
            "page": f"file://{filename}",
            "page_title": filename,
            "source_type": "word",
        })
    return sections, images


def _extract_legacy_doc(filename: str, data: bytes):
    """Best-effort text extraction from legacy binary .doc (Word 97-2003)."""
    runs = []
    # Extract UTF-16LE runs (common in Word binary files) and clean ASCII runs
    for match in re.findall(rb"(?:[ -~\r\n\t]\x00){6,}", data):
        txt = match.decode("utf-16-le", errors="ignore").strip()
        if txt and not re.fullmatch(r"[\W_]+", txt):
            runs.append(" ".join(txt.split()))
    if not runs:
        for match in re.findall(rb"[ -~\r\n\t]{12,}", data):
            txt = match.decode("cp1252", errors="ignore").strip()
            if txt and sum(c.isalpha() for c in txt) >= 6:
                runs.append(" ".join(txt.split()))
    cleaned = "\n".join(dict.fromkeys(runs))
    if not cleaned:
        raise ValueError(f"Could not extract readable text from legacy .doc '{filename}'. Try saving as .docx or .pdf.")
    return [{
        "title": filename,
        "url": f"file://{filename}",
        "text": cleaned,
        "source_type": "word",
    }], []


def _extract_csv(filename: str, data: bytes, delimiter=","):
    text = _decode_bytes(data)
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    rows = []
    for row in reader:
        cells = [" ".join(c.split()) for c in row if c and c.strip()]
        if cells:
            rows.append(" | ".join(cells))
    if not rows:
        return [], []
    return [{
        "title": filename,
        "url": f"file://{filename}",
        "text": "\n".join(rows),
        "source_type": "file",
    }], []


def extract_document(filename: str, data: bytes, image_dir=None):
    """Return (sections, images) extracted from an uploaded PDF, Word, or text/web file."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return _extract_pdf(filename, data, image_dir=image_dir)
    if ext == ".docx":
        return _extract_docx(filename, data, image_dir=image_dir)
    if ext == ".doc":
        return _extract_legacy_doc(filename, data)
    if ext in (".csv", ".tsv"):
        return _extract_csv(filename, data, delimiter="\t" if ext == ".tsv" else ",")
    if ext == ".json":
        raw = _decode_bytes(data)
        try:
            pretty = json.dumps(json.loads(raw), indent=2, ensure_ascii=False)
        except Exception:
            pretty = raw
        return ([{"title": filename, "url": f"file://{filename}", "text": pretty, "source_type": "file"}]
                if pretty.strip() else []), []
    if ext in (".html", ".htm", ".xhtml", ".php"):
        raw = _decode_bytes(data)
        raw = re.sub(r"<\?(?:php|=).*?\?>", " ", raw, flags=re.S | re.I)
        title, text, _, _ = scraper.parse_page(raw, f"file://{filename}", include_footer=True, include_header=True)
        return ([{"title": title or filename, "url": f"file://{filename}", "text": text, "source_type": "file"}]
                if text.strip() else []), []
    if ext in (".txt", ".md", ".xml", ""):
        text = _decode_bytes(data).strip()
        return ([{"title": filename, "url": f"file://{filename}", "text": text, "source_type": "file"}]
                if text else []), []
    raise ValueError(f"Unsupported file type '{ext}'. Supported: PDF, Word (.docx/.doc), TXT, MD, CSV, JSON, HTML, PHP.")
