import html
import io
import json
import re
import time
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np
import pymupdf

from databasemgr import DatabaseManager
from util import get_file_hash, get_file_as_blob

OCR_ENGINE = "PP-StructureV3"

# Recognition model for the text within each page. The PP-StructureV3 default is
# the multilingual PP-OCRv5_server_rec, which is trained heavily on Chinese (no
# inter-word spaces) and tends to drop spaces and mis-case English -- e.g.
# "GENERALINFORMATION". The dedicated English model is more accurate on English
# documents. Note: passing lang="en" does NOT help, as PP-OCRv5 maps "en" back
# to the multilingual server model; the model must be named explicitly.
TEXT_RECOGNITION_MODEL = "en_PP-OCRv5_mobile_rec"

db_manager = DatabaseManager("database.db")

# The OCR pipeline loads ~16 models and is expensive to build, so create it
# lazily and only once. Importing paddleocr is also deferred to here, which means
# the export functions below can run without paddle installed/loaded.
_pipeline = None


def _fmt(seconds: float) -> str:
    """Compact human duration, e.g. '850ms', '3.2s', '4m12s'."""
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    if seconds < 60:
        return f"{seconds:.1f}s"
    return f"{int(seconds // 60)}m{int(seconds % 60):02d}s"


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        t = time.perf_counter()
        print(f'Loading OCR pipeline ({OCR_ENGINE}, rec={TEXT_RECOGNITION_MODEL})... ',
              end='', flush=True)
        from paddleocr import PPStructureV3
        _pipeline = PPStructureV3(text_recognition_model_name=TEXT_RECOGNITION_MODEL)
        print(f'ready in {_fmt(time.perf_counter() - t)}', flush=True)
    return _pipeline


def init_db():
    db_manager.execute_query('''CREATE TABLE IF NOT EXISTS "documents" (
        "id"          INTEGER NOT NULL UNIQUE,
        "name"        TEXT NOT NULL,
        "pdfdata"     BLOB NOT NULL,
        "pdfhash"     TEXT NOT NULL UNIQUE,
        "num_pages"   INTEGER NOT NULL,
        "ocr_engine"  TEXT,
        "created_at"  TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        PRIMARY KEY("id" AUTOINCREMENT))''')

    # One row per page. "result_json" is the complete PP-StructureV3 parsing
    # result (OCR text + polygons/boxes, layout blocks, reading order, tables,
    # formulas...) -- everything needed to later export markdown, a searchable
    # PDF, etc. "ocr_text" is a plain-text flattening for full-text search, and
    # width/height are the rendered pixel dimensions the polygons are expressed
    # in (needed to map boxes back onto a PDF page).
    db_manager.execute_query('''CREATE TABLE IF NOT EXISTS "document_pages" (
        "id"                  INTEGER NOT NULL UNIQUE,
        "document_id"         INTEGER NOT NULL,
        "page_number"         INTEGER NOT NULL,
        "width"               INTEGER,
        "height"              INTEGER,
        "markdown"            TEXT,
        "continuation_flags"  TEXT,
        "ocr_text"            TEXT,
        "result_json"         TEXT,
        PRIMARY KEY("id" AUTOINCREMENT),
        FOREIGN KEY("document_id") REFERENCES "documents"("id"),
        UNIQUE("document_id", "page_number"))''')

    # Figures/images that PP-StructureV3 carves out of the page and references
    # from the markdown. "rel_path" is the path used inside the markdown text.
    db_manager.execute_query('''CREATE TABLE IF NOT EXISTS "document_images" (
        "id"           INTEGER NOT NULL UNIQUE,
        "document_id"  INTEGER NOT NULL,
        "page_number"  INTEGER NOT NULL,
        "rel_path"     TEXT NOT NULL,
        "image_data"   BLOB NOT NULL,
        PRIMARY KEY("id" AUTOINCREMENT),
        FOREIGN KEY("document_id") REFERENCES "documents"("id"),
        UNIQUE("document_id", "rel_path"))''')


def get_document_by_hash(hash: str):
    rows = db_manager.fetch_data('''SELECT * FROM "documents" WHERE "pdfhash" = ?''', (hash,))
    return rows[0] if rows else None


# PaddleX renders PDF pages at 2x (≈144 DPI); match that so per-page OCR quality
# and the stored pixel-coordinate space are identical to feeding the whole PDF.
_PDF_RENDER_DPI = 144


def ocr_pdf(pdf_path: str):
    """Run the OCR pipeline over a PDF, yielding one record per page.

    Pages are rendered and recognized ONE AT A TIME. Handing the whole PDF to
    pipeline.predict() makes it process every page up front, accumulating all of
    their intermediate GPU tensors at once -- which exhausts VRAM on large
    documents. Per-page processing keeps GPU (and host) memory bounded and gives
    true streaming progress.

    This is a generator so callers can persist each page as it is produced. Each
    record includes a "timing" breakdown ({ocr, encode, json} seconds) so the
    consumer can report where time is going, plus the page's markdown,
    continuation flags, a plain-text flattening, the rendered dimensions, the
    full parsing result, and any extracted images (PNG bytes by relative path).
    """
    pipeline = get_pipeline()
    import paddle
    cuda = paddle.device.is_compiled_with_cuda()

    doc = pymupdf.open(pdf_path)
    try:
        page_count = doc.page_count
        for page_index in range(page_count):
            page_number = page_index + 1

            t = time.perf_counter()
            # Render to a BGR ndarray (PaddleX's default channel order) so each
            # page's GPU memory is freed before the next one is processed.
            pix = doc[page_index].get_pixmap(dpi=_PDF_RENDER_DPI)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            img = np.ascontiguousarray(img[:, :, 2::-1])  # RGB(A) -> BGR, drop alpha
            results = list(pipeline.predict(
                input=img,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False))
            ocr_s = time.perf_counter() - t
            res = results[0]

            # Release cached GPU blocks periodically to curb fragmentation over
            # long documents (headroom is tight on small cards).
            if cuda and page_number % 20 == 0:
                paddle.device.cuda.empty_cache()

            t = time.perf_counter()
            result = res.json["res"]
            md = res.markdown
            markdown_text = md.get("markdown_texts", "")

            # PaddleX names extracted images per page from their bounding box, so
            # the same path can recur across pages. Namespace each by page number
            # to make it globally unique, and update this page's markdown to match.
            images = {}
            for rel_path, image in md.get("markdown_images", {}).items():
                page_rel_path = f"imgs/page_{page_number:04d}/{Path(rel_path).name}"
                markdown_text = markdown_text.replace(rel_path, page_rel_path)
                buf = io.BytesIO()
                image.save(buf, format="PNG")
                images[page_rel_path] = buf.getvalue()
            encode_s = time.perf_counter() - t

            ocr_text = " ".join(result.get("overall_ocr_res", {}).get("rec_texts", []))

            t = time.perf_counter()
            result_json = json.dumps(res.json)
            json_s = time.perf_counter() - t

            yield {
                "page_number": page_number,
                "width": result.get("width"),
                "height": result.get("height"),
                "markdown": markdown_text,
                "continuation_flags": list(md.get("page_continuation_flags", (True, True))),
                "ocr_text": ocr_text,
                "result_json": result_json,
                "images": images,
                "num_images": len(images),
                "result_json_bytes": len(result_json),
                "timing": {"ocr": ocr_s, "encode": encode_s, "json": json_s},
            }
    finally:
        doc.close()


def _delete_document(document_id: int) -> None:
    """Remove a document and all its pages/images."""
    db_manager.execute_query('''DELETE FROM "document_images" WHERE "document_id" = ?''', (document_id,))
    db_manager.execute_query('''DELETE FROM "document_pages" WHERE "document_id" = ?''', (document_id,))
    db_manager.execute_query('''DELETE FROM "documents" WHERE "id" = ?''', (document_id,))


def store_pdf_and_pages(pdf_path: str, progress_every: int = 10) -> int:
    """Store the PDF and its OCR results. Returns the document id.

    Idempotent on file hash: a fully-stored document is returned as-is. A
    partially-stored document (e.g. a previous run that crashed) is discarded
    and re-processed, since OCR cannot resume mid-stream. Each page is committed
    as it is OCR'd, so progress survives a failure.
    """
    hash = get_file_hash(pdf_path)
    existing = get_document_by_hash(hash)
    if existing is not None:
        stored = db_manager.fetch_data(
            '''SELECT COUNT(*) AS c FROM "document_pages" WHERE "document_id" = ?''',
            (existing["id"],))[0]["c"]
        if stored >= existing["num_pages"]:
            print(f'Document already stored (id={existing["id"]}), skipping OCR.')
            return existing["id"]
        print(f'Found incomplete document (id={existing["id"]}, {stored}/{existing["num_pages"]} '
              f'pages), discarding and re-processing.')
        _delete_document(existing["id"])

    blob = get_file_as_blob(pdf_path)
    doc = pymupdf.open(pdf_path)
    name, page_count = doc.name, doc.page_count
    doc.close()

    print('Creating document database entry... ', end='')
    document_id = db_manager.execute_query(
        '''INSERT INTO "documents" ("name", "pdfdata", "pdfhash", "num_pages", "ocr_engine")
           VALUES (?, ?, ?, ?, ?)''',
        (name, blob, hash, page_count, f"{OCR_ENGINE} ({TEXT_RECOGNITION_MODEL})"))
    assert document_id is not None
    print('Done!')

    print(f'Processing {page_count} pages with OCR...', flush=True)
    start = time.perf_counter()
    # Cumulative wall time per phase, to reveal where the run spends its time.
    totals = {"ocr": 0.0, "encode": 0.0, "json": 0.0, "db": 0.0}
    n_images = 0

    for page in ocr_pdf(pdf_path):
        t = time.perf_counter()
        db_manager.execute_query(
            '''INSERT INTO "document_pages"
               ("document_id", "page_number", "width", "height", "markdown",
                "continuation_flags", "ocr_text", "result_json")
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)''',
            (document_id, page["page_number"], page["width"], page["height"],
             page["markdown"], json.dumps(page["continuation_flags"]),
             page["ocr_text"], page["result_json"]))

        for rel_path, image_data in page["images"].items():
            db_manager.execute_query(
                '''INSERT INTO "document_images"
                   ("document_id", "page_number", "rel_path", "image_data")
                   VALUES (?, ?, ?, ?)''',
                (document_id, page["page_number"], rel_path, image_data))
        db_s = time.perf_counter() - t

        tm = page["timing"]
        totals["ocr"] += tm["ocr"]
        totals["encode"] += tm["encode"]
        totals["json"] += tm["json"]
        totals["db"] += db_s
        n_images += page["num_images"]

        n = page["page_number"]
        if progress_every and n % progress_every == 0:
            elapsed = time.perf_counter() - start
            print(
                f'  p{n}/{page_count} | {n / elapsed:.2f} pg/s | '
                f'last: ocr {_fmt(tm["ocr"])} enc {_fmt(tm["encode"])} '
                f'json {_fmt(tm["json"])}({page["result_json_bytes"]//1024}KB) '
                f'db {_fmt(db_s)}({page["num_images"]} imgs) | '
                f'totals: ocr {_fmt(totals["ocr"])} enc {_fmt(totals["encode"])} '
                f'json {_fmt(totals["json"])} db {_fmt(totals["db"])}',
                flush=True)

    elapsed = time.perf_counter() - start
    rate = f'{page_count / elapsed:.2f}' if elapsed else 'n/a'
    print(f'Done! Processed {page_count} pages ({n_images} images) in {_fmt(elapsed)} '
          f'({rate} pages/s)')
    print(f'  time breakdown: OCR {_fmt(totals["ocr"])} ({100*totals["ocr"]/elapsed:.0f}%) | '
          f'encode {_fmt(totals["encode"])} ({100*totals["encode"]/elapsed:.0f}%) | '
          f'json {_fmt(totals["json"])} ({100*totals["json"]/elapsed:.0f}%) | '
          f'db {_fmt(totals["db"])} ({100*totals["db"]/elapsed:.0f}%)')
    return document_id


def _concatenate_markdown(pages: list[dict]) -> str:
    """Stitch per-page markdown into one document.

    Mirrors LayoutParsingResultV2.concatenate_markdown_pages, using the stored
    continuation flags to decide whether a page joins onto the previous one with
    a space or a paragraph break -- so we don't need to load the OCR pipeline
    just to export.
    """
    markdown_texts = ""
    prev_page_end_flag = True
    for page in pages:
        text = page["markdown"] or ""
        flags = json.loads(page["continuation_flags"]) if page["continuation_flags"] else [True, True]
        first_flag, last_flag = flags[0], flags[1]

        if not first_flag and not prev_page_end_flag:
            last_char = markdown_texts[-1] if markdown_texts else ""
            first_char = text[0] if text else ""
            last_cjk = bool(re.match(r"[一-鿿]", last_char))
            first_cjk = bool(re.match(r"[一-鿿]", first_char))
            markdown_texts += text if (last_cjk or first_cjk) else " " + text
        else:
            markdown_texts += "\n\n" + text
        prev_page_end_flag = last_flag
    return markdown_texts.lstrip("\n")


def export_markdown(document_id: int, output_dir: str = "./output", filename: str | None = None) -> Path:
    """Export a stored document's OCR results as a markdown file (+ images).

    Reads everything back from the database; the OCR pipeline is not required.
    """
    doc = db_manager.fetch_data('''SELECT "name" FROM "documents" WHERE "id" = ?''', (document_id,))
    if not doc:
        raise ValueError(f"No document with id {document_id}")

    pages = db_manager.fetch_data(
        '''SELECT "markdown", "continuation_flags" FROM "document_pages"
           WHERE "document_id" = ? ORDER BY "page_number"''', (document_id,))
    images = db_manager.fetch_data(
        '''SELECT "rel_path", "image_data" FROM "document_images"
           WHERE "document_id" = ?''', (document_id,))

    t = time.perf_counter()
    output_path = Path(output_dir)
    stem = filename or Path(doc[0]["name"]).stem
    md_path = output_path / f"{stem}.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(_concatenate_markdown(pages), encoding="utf-8")

    for image in images:
        image_path = output_path / image["rel_path"]
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image_path.write_bytes(image["image_data"])

    print(f'Exported markdown to {md_path} ({len(pages)} pages, {len(images)} images '
          f'in {_fmt(time.perf_counter() - t)})')
    return md_path


# Labels whose blocks are figures placed from stored images, not rendered as
# text (their block_content is just OCR noise from inside the figure).
_IMAGE_LABELS = {"image", "figure", "chart", "seal"}
_TITLE_LABELS = {"title", "doc_title", "paragraph_title", "chapter_title", "abstract_title"}
_BOX_RE = re.compile(r"box_(\d+)_(\d+)_(\d+)_(\d+)")
_TABLE_CSS = "table, td, th { border: 1px solid #444; border-collapse: collapse; padding: 2px; }"

# Block labels whose text is considered for the PDF outline (bookmarks).
_TITLE_BLOCK_LABELS = {
    "doc_title", "title", "chapter_title", "header", "paragraph_title", "abstract_title",
}

# Used only when no recurring chapter headers are detected (e.g. short documents
# without running headers): map a title block's label to a nesting level.
_FALLBACK_LEVELS = {
    "doc_title": 1, "title": 1, "chapter_title": 1, "header": 1,
    "paragraph_title": 2, "abstract_title": 2,
}

# All-caps callouts that look like titles but are not chapter/section headings.
_ADMONITIONS = {
    "CAUTION", "CAUTICN", "CAUTIOM", "WARNING", "WARNINGS", "NOTE", "NOTES",
    "DANGER", "IMPORTANT", "ANTIDOTE",
}

# A caps-prefix must head at least this many title blocks to count as a chapter.
# This separates real running headers (which repeat across a chapter's pages)
# from one-off all-caps fragments like acronyms or part numbers.
_MIN_CHAPTER_OCCURRENCES = 5


def _outline_title(content: str) -> str | None:
    """Normalize a block's text into an outline title, or None if unsuitable.

    Collapses whitespace and rejects empty, numeric-only (page numbers), OCR
    garbage (too few letters), and admonition callouts (CAUTION/WARNING/...).
    """
    title = " ".join(content.split()).strip()
    if len(title) < 3 or title.isdigit():
        return None
    if len(re.sub(r"[^A-Za-z]", "", title)) < 4:
        return None
    first_tokens = [re.sub(r"[^A-Za-z]", "", t).upper() for t in title.split()[:2]]
    if any(t in _ADMONITIONS for t in first_tokens):
        return None
    return title


def _caps_prefix_tokens(title: str) -> list[str]:
    """Leading run of all-caps tokens (a chapter name like 'FUEL SYSTEM/...')."""
    tokens = []
    for tok in title.split():
        if any(c.isupper() for c in tok) and not any(c.islower() for c in tok):
            tokens.append(tok)
        else:
            break
    return tokens


def _norm_key(text: str) -> str:
    """Normalize a heading for comparison (ignore spacing/punctuation/case)."""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def _build_outline(raw: list[tuple]) -> list[list]:
    """Turn raw title blocks into a hierarchical ``[level, title, page]`` TOC.

    Factory-manual running headers look like ``CHAPTER NAME (caps) Section Name``.
    The recurring all-caps prefix is treated as a chapter (level 1, one bookmark
    per distinct chapter at its first page); the remainder becomes a section
    nested beneath (level 2). Titles without a recognized chapter prefix nest
    under whichever chapter is active at that page.

    If no recurring chapter headers are found (e.g. a short document), falls back
    to assigning levels from each block's label.

    ``raw`` is a list of ``(page_number, block_label, normalized_title)``.
    """
    if not raw:
        return []

    # Count caps-prefixes (at every length) to find headers that recur.
    freq: Counter = Counter()
    display: Counter = Counter()
    for _, _, title in raw:
        caps = _caps_prefix_tokens(title)
        for i in range(1, len(caps) + 1):
            freq[_norm_key(" ".join(caps[:i]))] += 1
        if caps:
            display[(_norm_key(" ".join(caps)), " ".join(caps))] += 1
    chapter_keys = {k for k, c in freq.items() if c >= _MIN_CHAPTER_OCCURRENCES}

    if not chapter_keys:
        # Fallback: level straight from the block label, deduping repeats.
        toc, last = [], {}
        for page, label, title in raw:
            level = _FALLBACK_LEVELS.get(label, 2)
            if last.get(level) != title:
                toc.append([level, title, page])
                last[level] = title
        return toc

    # Canonical display string per chapter (most common spaced variant).
    canonical: dict[str, str] = {}
    for (key, text), _ in display.most_common():
        if key in chapter_keys and key not in canonical:
            canonical[key] = text

    def chapter_split(title: str):
        """Return (chapter_key, section) using the longest recurring prefix."""
        caps = _caps_prefix_tokens(title)
        for i in range(len(caps), 0, -1):
            key = _norm_key(" ".join(caps[:i]))
            if key in chapter_keys:
                section = " ".join(title.split()[i:]).strip()
                return key, (section or None)
        return None, title

    chapters: "OrderedDict[str, dict]" = OrderedDict()
    pre_chapter: list[list] = []
    active = None

    def add_section(chapter: dict, section: str, page: int):
        key = _norm_key(section)
        if key and key not in chapter["seen"]:
            chapter["seen"].add(key)
            chapter["sections"].append((page, section))

    for page, _, title in raw:
        key, section = chapter_split(title)
        if key is not None:
            if key not in chapters:
                chapters[key] = {"display": canonical.get(key, title),
                                 "first_page": page, "sections": [], "seen": set()}
            active = key
            if section:
                add_section(chapters[key], section, page)
        elif active is not None:
            add_section(chapters[active], title, page)
        else:
            pre_chapter.append([1, title, page])  # front matter before any chapter

    toc = list(pre_chapter)
    for chapter in chapters.values():
        toc.append([1, chapter["display"], chapter["first_page"]])
        for page, section in chapter["sections"]:
            toc.append([2, section, page])
    return toc


def _normalize_toc(toc: list[list]) -> list[list]:
    """Make a flat outline valid for PyMuPDF's set_toc.

    set_toc requires the first entry to be level 1 and forbids a level from
    jumping more than one deeper than its predecessor (e.g. a section with no
    preceding chapter). Clamp each level to at most ``previous + 1``.
    """
    normalized = []
    prev_level = 0
    for level, title, page in toc:
        level = min(level, prev_level + 1)
        normalized.append([level, title, page])
        prev_level = level
    return normalized


def _block_html(label: str, content: str) -> str:
    """Render a text-like block's content as a small HTML fragment."""
    safe = html.escape(content).replace("\n", "<br>")
    if label in _TITLE_LABELS:
        return f"<b>{safe}</b>"
    if label == "formula":
        return f"<code>{safe}</code>"
    return safe


def export_reconstructed_pdf(document_id: int, output_path: str | None = None,
                             page_width_pt: float = 612.0, add_outline: bool = True,
                             progress_every: int = 25) -> Path:
    """Rebuild a digital PDF from the stored OCR layout.

    Produces a brand-new PDF (not an overlay on the scan) with selectable text,
    HTML-rendered tables, and embedded figures, each positioned by its stored
    bounding box. Pages are scaled so their width is ``page_width_pt`` (Letter
    width by default) while preserving the original aspect ratio. Reads only
    from the database -- the OCR pipeline is not required.

    When ``add_outline`` is set, title/header blocks are turned into PDF
    bookmarks (chapter and section markers) so the document can be browsed from
    the reader's outline panel.
    """
    doc_rows = db_manager.fetch_data('''SELECT "name" FROM "documents" WHERE "id" = ?''', (document_id,))
    if not doc_rows:
        raise ValueError(f"No document with id {document_id}")

    print(f'Reconstructing PDF for document {document_id}... ', end='', flush=True)
    t = time.perf_counter()
    pages = db_manager.fetch_data(
        '''SELECT "page_number", "width", "height", "result_json" FROM "document_pages"
           WHERE "document_id" = ? ORDER BY "page_number"''', (document_id,))
    image_rows = db_manager.fetch_data(
        '''SELECT "page_number", "rel_path", "image_data" FROM "document_images"
           WHERE "document_id" = ?''', (document_id,))
    print(f'loaded {len(pages)} pages, {len(image_rows)} images from DB in {_fmt(time.perf_counter() - t)}',
          flush=True)

    # Group figures by page; the bbox is encoded in the image's filename.
    images_by_page: dict[int, list] = {}
    for row in image_rows:
        images_by_page.setdefault(row["page_number"], []).append(row)

    pdf = pymupdf.open()
    raw_outline: list[tuple] = []
    render_start = time.perf_counter()
    for page in pages:
        res = json.loads(page["result_json"])["res"]
        px_w, px_h = page["width"] or res.get("width"), page["height"] or res.get("height")
        scale = page_width_pt / px_w
        new_page = pdf.new_page(width=px_w * scale, height=px_h * scale)

        # Text and tables, in reading order (block_order/block_id may be None).
        def _order(b):
            return next((v for v in (b.get("block_order"), b.get("block_id")) if v is not None), 0)
        blocks = sorted(res.get("parsing_res_list", []), key=_order)
        for block in blocks:
            label = block.get("block_label", "text")
            content = block.get("block_content") or ""
            if label in _IMAGE_LABELS or not content.strip():
                continue

            # Collect title/header blocks; the hierarchy is built after the loop
            # once all running headers are known (see _build_outline).
            if add_outline and label in _TITLE_BLOCK_LABELS:
                title = _outline_title(content)
                if title:
                    raw_outline.append((page["page_number"], label, title))

            x1, y1, x2, y2 = block["block_bbox"]
            rect = pymupdf.Rect(x1 * scale, y1 * scale, x2 * scale, y2 * scale)
            if label == "table":
                new_page.insert_htmlbox(rect, content, css=_TABLE_CSS, scale_low=0)
            else:
                new_page.insert_htmlbox(rect, _block_html(label, content), scale_low=0)

        # Figures, positioned by the bbox embedded in their filename.
        for img in images_by_page.get(page["page_number"], []):
            match = _BOX_RE.search(img["rel_path"])
            if not match:
                continue
            x1, y1, x2, y2 = (int(v) for v in match.groups())
            rect = pymupdf.Rect(x1 * scale, y1 * scale, x2 * scale, y2 * scale)
            new_page.insert_image(rect, stream=img["image_data"])

        n = page["page_number"]
        if progress_every and n % progress_every == 0:
            elapsed = time.perf_counter() - render_start
            print(f'  rendered {n}/{len(pages)} pages ({n / elapsed:.2f} pg/s)', flush=True)

    print(f'  rendered all pages in {_fmt(time.perf_counter() - render_start)}', flush=True)

    toc = _build_outline(raw_outline) if add_outline else []
    if toc:
        pdf.set_toc(_normalize_toc(toc))

    if output_path is None:
        output_path = f"./output/{Path(doc_rows[0]['name']).stem}_reconstructed.pdf"
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    pdf.save(str(out), garbage=4, deflate=True)
    pdf.close()
    print(f'  saved PDF ({out.stat().st_size // 1024 // 1024}MB) in {_fmt(time.perf_counter() - t)}', flush=True)
    outline_note = f' with {len(toc)} bookmarks' if (add_outline and toc) else ''
    print(f'Exported reconstructed PDF to {out}{outline_note}')
    return out
