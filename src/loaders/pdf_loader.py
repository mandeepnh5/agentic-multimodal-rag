"""PDF / text ingestion (Option B): unstructured `fast` element typing +
`chunk_by_title`, plus a PyMuPDF pass for real table structure, plus a
Tesseract fallback for scanned (image-only) pages.

Output: clean, citable Documents — title-bounded body text, atomic tables
(markdown + per-row facts), or OCR text — each tagged with a page number.
"""

from __future__ import annotations

from itertools import groupby
from pathlib import Path

from langchain_core.documents import Document

from src.errors import IngestError, add_note
from src.loaders.image_loader import ocr_image
from src.nltk_setup import ensure_nltk_data
from src.schema import make_document

# unstructured element categories that are page-level boilerplate.
_BOILERPLATE = frozenset({"Header", "Footer", "PageNumber"})

# Below this many extractable characters, treat a PDF page as scanned -> OCR it.
_SCANNED_PAGE_CHAR_THRESHOLD = 40


# ── table helpers (PyMuPDF) ──────────────────────────────────────────────────

def _looks_like_real_table(rows: list[list]) -> bool:
    """Reject PyMuPDF false positives (two-column prose, sidebars)."""
    if len(rows) < 3 or not rows[0] or len(rows[0]) < 2:
        return False
    header = [c for c in rows[0] if c]
    if not header:
        return False
    if sum(len(str(c)) for c in header) / len(header) > 30:  # long "header" => prose
        return False
    data_cells = [c for row in rows[1:] for c in row]
    if not data_cells:
        return False
    filled = sum(1 for c in data_cells if c not in (None, ""))
    return filled / len(data_cells) >= 0.5


def _table_to_markdown(rows: list[list]) -> str:
    def cell(c) -> str:
        return str(c).replace("|", "\\|").replace("\n", " ").strip() if c else ""

    width = max(len(r) for r in rows)
    norm = [[cell(c) for c in r] + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(norm[0]) + " |",
             "| " + " | ".join(["---"] * width) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in norm[1:]]
    return "\n".join(lines)


def _row_to_fact(header: list[str], row: list) -> str | None:
    pairs = []
    for h, v in zip(header, row):
        h_str = (h or "").strip()
        v_str = ("" if v is None else str(v)).strip()
        if h_str and v_str:
            pairs.append(f"{h_str}: {v_str}")
    return "; ".join(pairs) if pairs else None


def _extract_tables(path: Path, name: str, start_ordinal: int) -> list[Document]:
    """One markdown Document per real table + one fact Document per row."""
    import pymupdf

    out: list[Document] = []
    ordinal = start_ordinal
    try:
        doc = pymupdf.open(str(path))
    except Exception as exc:
        add_note(f"Tables in {name} couldn't be read: {exc}")
        return out

    with doc:
        for page_idx, page in enumerate(doc):
            out, ordinal = _page_tables(page, page_idx, name, out, ordinal)
    return out


def _page_tables(page, page_idx: int, name: str, out: list, ordinal: int):
    """Add a page's tables (as Markdown) and their rows (as facts) to `out`."""
    try:
        tables = page.find_tables().tables
    except Exception as exc:
        add_note(f"Tables on page {page_idx + 1} of {name} couldn't be read: {exc}")
        tables = []
    for t_idx, table in enumerate(tables):
        try:
            rows = table.extract()
        except Exception:
            continue
        if not _looks_like_real_table(rows):
            continue
        header = [str(c or "").strip() for c in rows[0]]
        out.append(make_document(
            _table_to_markdown(rows), source_file=name, modality="pdf",
            ordinal=ordinal, category="Table", page=page_idx + 1,
            extra={"table_idx": t_idx},
        ))
        ordinal += 1
        for r_idx, row in enumerate(rows[1:], start=1):
            fact = _row_to_fact(header, row)
            if fact:
                out.append(make_document(
                    fact, source_file=name, modality="pdf", ordinal=ordinal,
                    category="TableRow", page=page_idx + 1,
                    extra={"table_idx": t_idx, "row_idx": r_idx},
                ))
                ordinal += 1
    return out, ordinal


def _ocr_scanned_pages(path: Path, name: str, start_ordinal: int) -> list[Document]:
    """OCR every page that has little or no text of its own (scanned pages)."""
    import pymupdf

    out: list[Document] = []
    ordinal = start_ordinal
    try:
        doc = pymupdf.open(str(path))
    except Exception as exc:
        add_note(f"{name} couldn't be checked for scanned pages: {exc}")
        return out

    with doc:
        for page_idx, page in enumerate(doc):
            text = _ocr_page(page, page_idx, name)
            if text:
                out.append(make_document(
                    text, source_file=name, modality="pdf", ordinal=ordinal,
                    category="OCR", page=page_idx + 1,
                ))
                ordinal += 1
    return out


def _ocr_page(page, page_idx: int, name: str) -> str:
    """OCR text for a scanned page, or "" for a normal one."""
    chars = len((page.get_text() or "").strip())
    # A short page with real text and no pictures ("Thank you!") isn't scanned;
    # reading it again with OCR would store it twice.
    if chars >= _SCANNED_PAGE_CHAR_THRESHOLD or (chars and not page.get_images()):
        return ""
    try:
        from io import BytesIO

        from PIL import Image

        pix = page.get_pixmap(dpi=200)
        img = Image.open(BytesIO(pix.tobytes("png")))
        return ocr_image(img)
    except Exception as exc:
        add_note(f"Page {page_idx + 1} of {name} looks scanned but couldn't be read: {exc}")
        return ""


def _check_pdf(path: Path) -> None:
    """Fail early, with a clear message, on a password-protected or broken PDF."""
    import pymupdf

    try:
        with pymupdf.open(str(path)) as doc:
            locked = doc.needs_pass
    except Exception as exc:
        raise IngestError(f"{path.name} isn't a readable PDF. Details: {exc}") from exc
    if locked:
        raise IngestError(f"{path.name} is password-protected. Remove the password and "
                          "add it again.")


# ── main entry ───────────────────────────────────────────────────────────────

def load_pdf(file_path: str) -> list[Document]:
    """Load a PDF or text file into citable Documents."""
    path = Path(file_path)
    ext = path.suffix.lower()
    if ext not in {".pdf", ".txt", ".md"}:
        raise IngestError(f"Unsupported document type: {ext or '(none)'}.")
    if not path.exists():
        raise IngestError(f"File not found: {path.name}")

    if ext == ".pdf":
        _check_pdf(path)
    ensure_nltk_data()
    modality = "pdf" if ext == ".pdf" else "text"

    try:
        if ext == ".pdf":
            from unstructured.partition.pdf import partition_pdf

            elements = partition_pdf(filename=str(path), strategy="fast",
                                     infer_table_structure=False)
        else:
            from unstructured.partition.text import partition_text

            elements = partition_text(filename=str(path))
    except Exception as exc:
        raise IngestError(
            f"Failed to read {path.name}. It may be corrupted, encrypted, or "
            f"scanned-only. Details: {exc}"
        ) from exc

    # Drop boilerplate before chunking so it never reaches embeddings.
    elements = [el for el in elements if getattr(el, "category", None) not in _BOILERPLATE]

    docs: list[Document] = []
    ordinal = 0
    if elements:
        from unstructured.chunking.title import chunk_by_title

        # Chunk each page on its own. A chunk that spans pages keeps only its first
        # page number, so anything from the later pages would be cited wrongly.
        for page, group in groupby(
                elements, key=lambda el: getattr(el.metadata, "page_number", None)):
            for ch in chunk_by_title(list(group), max_characters=1000,
                                     combine_text_under_n_chars=200, new_after_n_chars=900):
                text = (ch.text or "").strip()
                if not text:
                    continue
                docs.append(make_document(
                    text, source_file=path.name, modality=modality, ordinal=ordinal,
                    category=getattr(ch, "category", "NarrativeText"), page=page,
                ))
                ordinal += 1

    if ext == ".pdf":
        # Real table structure (unstructured "fast" flattens tables).
        docs.extend(_extract_tables(path, path.name, ordinal))
        # Check every page: a PDF can mix normal and scanned pages.
        docs.extend(_ocr_scanned_pages(path, path.name, len(docs)))

    if not docs:
        raise IngestError(f"No readable text was found in {path.name}. It may be empty.")
    return docs
