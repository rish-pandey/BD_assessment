"""Per-format loaders: raw file -> list[Element].

Every loader is defensive: a failure in one page/table/sheet is logged and
skipped rather than aborting the whole file. The public entrypoint is
:func:`load_file`, which dispatches on the file extension.

Format coverage:
  documents   : .pdf .docx .pptx .txt .md .markdown
  spreadsheets: .csv .xlsx .xls
  images      : .png .jpg .jpeg .tif .tiff .bmp .gif .webp   (OCR)
  code        : .py .js .ts .java .c .cpp .go .rs .sql ...    (read as text)
  web (bonus) : .html .htm
"""

from __future__ import annotations

import io
from pathlib import Path

from src.config import get_settings
from src.ingestion.models import ChunkType, Element
from src.utils.logging import get_logger

log = get_logger("loaders")


class UnsupportedFormatError(ValueError):
    """Raised when no loader is registered for a file extension."""


# --------------------------------------------------------------------------- #
# Small shared helpers
# --------------------------------------------------------------------------- #
def _read_text(path: Path) -> str:
    """Read a text file, tolerating non-UTF-8 encodings."""
    data = path.read_bytes()
    for enc in ("utf-8", "utf-16", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="ignore")


def _rows_to_markdown(rows: list[list]) -> str:
    """Render a list-of-rows table as GitHub-flavoured markdown."""
    cleaned = [
        [("" if c is None else str(c)).replace("\n", " ").strip() for c in r]
        for r in rows
        if r is not None
    ]
    cleaned = [r for r in cleaned if any(cell for cell in r)]
    if not cleaned:
        return ""
    ncol = max(len(r) for r in cleaned)

    def fmt(r: list[str]) -> str:
        r = r + [""] * (ncol - len(r))
        return "| " + " | ".join(r[:ncol]) + " |"

    lines = [fmt(cleaned[0]), "| " + " | ".join(["---"] * ncol) + " |"]
    lines += [fmt(r) for r in cleaned[1:]]
    return "\n".join(lines)


_TESSERACT_READY = False


def _ensure_tesseract() -> bool:
    """Point pytesseract at the configured binary; return availability."""
    global _TESSERACT_READY
    if _TESSERACT_READY:
        return True
    try:
        import pytesseract

        cmd = get_settings().tesseract_cmd
        if cmd:
            pytesseract.pytesseract.tesseract_cmd = cmd
        pytesseract.get_tesseract_version()
        _TESSERACT_READY = True
        return True
    except Exception as err:  # noqa: BLE001
        log.warning("Tesseract OCR unavailable (%s); OCR will be skipped.", err)
        return False


def _ocr_image(img) -> str:
    """Run OCR on a PIL image, returning '' if Tesseract is unavailable."""
    if not _ensure_tesseract():
        return ""
    try:
        import pytesseract

        return pytesseract.image_to_string(img).strip()
    except Exception as err:  # noqa: BLE001
        log.warning("OCR failed: %s", err)
        return ""


# --------------------------------------------------------------------------- #
# Documents
# --------------------------------------------------------------------------- #
def _describe_image_with_vlm(image_path: Path, prompt: str) -> str:
    """Send an image to the VLM to generate a detailed text summary/description."""
    try:
        from src.config import get_settings
        settings = get_settings()
        
        # Safety check: if Ollama is selected but not a vision model, skip it
        if settings.llm.provider == "ollama" and not any(k in settings.llm.model.lower() for k in ("llava", "vision", "vl")):
            log.info("Skipping VLM description: local Ollama model '%s' is not a vision model.", settings.llm.model)
            return ""

        from src.llm.provider import get_llm
        llm = get_llm()
        messages = [
            {"role": "user", "content": prompt}
        ]
        # Request a visual analysis
        response = llm.chat_vision(messages, image_path, max_tokens=1024, temperature=0.1)
        return response.strip()
    except Exception as err:
        log.warning("VLM image description failed for %s: %s. Falling back to default OCR.", image_path.name, err)
        return ""


def load_pdf(path: Path) -> list[Element]:
    """PDF via PyMuPDF (text per page) + pdfplumber (tables); OCR scanned pages."""
    import fitz  # PyMuPDF

    tables_by_page = _extract_pdf_tables(path)
    elements: list[Element] = []
    doc = fitz.open(path)
    
    # Prepare cache directory for PDF page images
    cache_dir = get_settings().abspath("data/cache/images")
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            ctype = ChunkType.TEXT
            
            # Save PDF page as image for vision analysis
            img_path = cache_dir / f"{path.stem}_page_{i}.png"
            image_path_str = None
            try:
                pix = page.get_pixmap(dpi=150)
                pix.save(str(img_path))
                image_path_str = str(img_path)
            except Exception as err:
                log.warning("Failed to save page image for %s page %d: %s", path.name, i, err)

            meta = {}
            if image_path_str:
                meta["image_path"] = image_path_str

            is_scanned = len(text) < 20
            if is_scanned:
                ocr_text = _ocr_pdf_page(page)
                if ocr_text:
                    text, ctype = ocr_text, ChunkType.OCR

            # If scanned or very little text (like a mechanical drawing), run VLM description
            if (is_scanned or len(text) < 150) and image_path_str:
                vlm_desc = _describe_image_with_vlm(
                    Path(image_path_str),
                    "Analyze this PDF page (scanned document or technical drawing). "
                    "Reconstruct any title blocks, list all dimensions, labels, and text annotations. "
                    "Describe the diagrams, components, layout, and visual features in detail."
                )
                if vlm_desc:
                    if text.strip():
                        text = f"[Extracted Text/OCR]\n{text}\n\n[Visual Analysis & Dimensions]\n{vlm_desc}"
                    else:
                        text = vlm_desc
                        ctype = ChunkType.OCR

            if text.strip():
                elements.append(Element(text=text, type=ctype, page=i, meta=meta))
            elif image_path_str:
                placeholder = f"Scanned page from {path.name} (page {i})"
                elements.append(Element(text=placeholder, type=ChunkType.OCR, page=i, meta=meta))

            for tbl_md in tables_by_page.get(i, []):
                tbl_meta = {"format": "markdown"}
                if image_path_str:
                    tbl_meta["image_path"] = image_path_str
                elements.append(
                    Element(text=tbl_md, type=ChunkType.TABLE, page=i, meta=tbl_meta)
                )
    finally:
        doc.close()
    return elements


def _extract_pdf_tables(path: Path) -> dict[int, list[str]]:
    """Best-effort table extraction per page using pdfplumber."""
    out: dict[int, list[str]] = {}
    try:
        import pdfplumber

        with pdfplumber.open(path) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                try:
                    tables = page.extract_tables() or []
                except Exception:  # noqa: BLE001
                    tables = []
                mds = [md for t in tables if (md := _rows_to_markdown(t))]
                if mds:
                    out[i] = mds
    except Exception as err:  # noqa: BLE001
        log.warning("pdfplumber table extraction failed for %s: %s", path.name, err)
    return out


def _ocr_pdf_page(page) -> str:
    """Rasterize a PDF page and OCR it."""
    try:
        from PIL import Image

        pix = page.get_pixmap(dpi=200)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        return _ocr_image(img)
    except Exception as err:  # noqa: BLE001
        log.warning("PDF-page OCR failed: %s", err)
        return ""


def load_docx(path: Path) -> list[Element]:
    """DOCX: paragraphs (heading-aware) + tables as markdown."""
    import docx

    d = docx.Document(str(path))
    elements: list[Element] = []
    current_section: str | None = None
    for para in d.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style = getattr(para.style, "name", "") or ""
        if style.startswith("Heading") or style == "Title":
            current_section = text
        elements.append(Element(text=text, type=ChunkType.TEXT, section=current_section))
    for table in d.tables:
        rows = [[cell.text for cell in row.cells] for row in table.rows]
        md = _rows_to_markdown(rows)
        if md:
            elements.append(Element(text=md, type=ChunkType.TABLE,
                                    meta={"format": "markdown"}))
    return elements


def load_pptx(path: Path) -> list[Element]:
    """PPTX: text per slide + slide tables; slide number becomes the page."""
    from pptx import Presentation

    prs = Presentation(str(path))
    elements: list[Element] = []
    for i, slide in enumerate(prs.slides, start=1):
        texts: list[str] = []
        for shape in slide.shapes:
            if shape.has_text_frame and shape.text_frame.text.strip():
                texts.append(shape.text_frame.text.strip())
            if shape.has_table:
                rows = [[c.text for c in row.cells] for row in shape.table.rows]
                md = _rows_to_markdown(rows)
                if md:
                    elements.append(Element(text=md, type=ChunkType.TABLE, page=i,
                                            meta={"format": "markdown"}))
        joined = "\n".join(texts)
        if joined.strip():
            elements.append(Element(text=joined, type=ChunkType.TEXT, page=i))
    return elements


def load_txt(path: Path) -> list[Element]:
    """Plain text -> one text element."""
    text = _read_text(path)
    return [Element(text=text, type=ChunkType.TEXT)] if text.strip() else []


def load_markdown(path: Path) -> list[Element]:
    """Markdown split on top-level headings so sections chunk cleanly."""
    text = _read_text(path)
    elements: list[Element] = []
    section: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if body:
            elements.append(Element(text=body, type=ChunkType.TEXT, section=section))

    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            flush()
            buffer = []
            section = line.lstrip("#").strip()
        buffer.append(line)
    flush()
    return elements or ([Element(text=text, type=ChunkType.TEXT)] if text.strip() else [])


def load_html(path: Path) -> list[Element]:
    """HTML (bonus): strip scripts/styles, keep visible text."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(_read_text(path), "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    text = "\n".join(line.strip() for line in soup.get_text("\n").splitlines() if line.strip())
    return [Element(text=text, type=ChunkType.TEXT)] if text.strip() else []


# --------------------------------------------------------------------------- #
# Spreadsheets / data
# --------------------------------------------------------------------------- #
def _table_element_from_df(df, path: Path, display_name: str,
                           sheet: str | None = None) -> Element:
    """Build a retrievable table element from a DataFrame.

    The text is a schema + sample-rows preview (what retrieval needs); the raw
    file path/sheet are stored in ``meta`` so the Table/Data agent can run real
    SQL against the source later.
    """
    n_rows, n_cols = int(df.shape[0]), int(df.shape[1])
    schema = ", ".join(f"{c} ({df[c].dtype})" for c in df.columns)
    preview_rows = [[str(c) for c in df.columns]] + df.head(15).astype(str).values.tolist()
    text = (
        f"Table: {display_name}" + (f" | sheet: {sheet}" if sheet else "")
        + f"\nShape: {n_rows} rows x {n_cols} columns"
        + f"\nColumns: {schema}\n\nSample rows:\n{_rows_to_markdown(preview_rows)}"
    )
    meta = {
        "kind": "table_source",
        "path": str(path),
        "sheet": sheet,
   "columns": [str(c) for c in df.columns],
        "n_rows": n_rows,
        "n_cols": n_cols,
    }
    return Element(text=text, type=ChunkType.TABLE,
                   section=display_name, meta=meta)


def load_csv(path: Path) -> list[Element]:
    """CSV -> one table element (preview text + source pointer for SQL agent)."""
    import pandas as pd

    df = pd.read_csv(path)
    return [_table_element_from_df(df, path, path.stem)]


def load_xlsx(path: Path) -> list[Element]:
    """XLSX/XLS -> one table element per sheet."""
    import pandas as pd

    xls = pd.ExcelFile(path)
    elements: list[Element] = []
    for sheet in xls.sheet_names:
        try:
            df = xls.parse(sheet)
        except Exception as err:  # noqa: BLE001
            log.warning("Failed to read sheet %s of %s: %s", sheet, path.name, err)
            continue
        if df.empty:
            continue
        elements.append(_table_element_from_df(df, path, f"{path.stem}:{sheet}", sheet=sheet))
    return elements


# --------------------------------------------------------------------------- #
# Images (OCR) and code
# --------------------------------------------------------------------------- #
def load_image(path: Path) -> list[Element]:
    """Image -> OCR text element (empty text still recorded for traceability)."""
    from PIL import Image

    img = Image.open(path)
    text = _ocr_image(img)
    
    # Run VLM description to extract visual details and dimensions
    vlm_desc = _describe_image_with_vlm(
        path,
        "Analyze this image or technical diagram. Extract all visible text, numbers, "
        "and reconstruct any tables in Markdown. If it is an engineering drawing, diagram, "
        "or chart, describe the visual elements, parts, and all dimensions or data values shown."
    )
    
    if vlm_desc:
        if text.strip():
            text = f"[OCR Text]\n{text}\n\n[Visual Analysis & Dimensions]\n{vlm_desc}"
        else:
            text = vlm_desc

    if not text.strip():
        log.info("No OCR text or VLM description recovered from %s", path.name)
        return []
        
    return [Element(text=text, type=ChunkType.OCR, page=1, meta={"ocr": True, "image_path": str(path)})]


def load_code(path: Path) -> list[Element]:
    """Source code -> code element tagged with its language."""
    text = _read_text(path)
    lang = path.suffix.lstrip(".").lower()
    return [Element(text=text, type=ChunkType.CODE, meta={"language": lang})] if text.strip() else []


# --------------------------------------------------------------------------- #
# Dispatch registry
# --------------------------------------------------------------------------- #
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif", ".webp"}
CODE_EXTS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".c", ".cc", ".cpp", ".h",
    ".hpp", ".cs", ".go", ".rs", ".rb", ".php", ".sql", ".sh", ".ps1", ".r",
    ".scala", ".kt", ".swift", ".m", ".pl", ".lua", ".yaml", ".yml", ".json",
    ".toml", ".ini", ".xml",
}

LOADERS = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".pptx": load_pptx,
    ".txt": load_txt,
    ".md": load_markdown,
    ".markdown": load_markdown,
    ".csv": load_csv,
    ".xlsx": load_xlsx,
    ".xls": load_xlsx,
    ".html": load_html,
    ".htm": load_html,
    **{ext: load_image for ext in IMAGE_EXTS},
    **{ext: load_code for ext in CODE_EXTS},
}

SUPPORTED_EXTENSIONS = sorted(LOADERS)


def load_file(path: str | Path) -> list[Element]:
    """Dispatch to the right loader based on file extension."""
    p = Path(path)
    ext = p.suffix.lower()
    loader = LOADERS.get(ext)
    if loader is None:
        raise UnsupportedFormatError(
            f"Unsupported file type '{ext}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )
    return loader(p)
