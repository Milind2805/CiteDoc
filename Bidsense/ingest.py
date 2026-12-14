# ingest.py
# Turns one document (PDF, Word, TXT or Markdown) into sections and chunks.
# Used by build_index.py and by the app for uploads.
#
#   python ingest.py data/TenderDocument.pdf          # print the sections and a few chunks
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import pymupdf

CHUNK_CHARS = 500
OVERLAP = 100
MIN_TEXT = 50          # a page with fewer characters than this is treated as scanned
SMALL_SECTION = 150    # sections shorter than this are merged into the next one
OCR_DPI = 300
PAGE_CHARS = 3000      # Word/TXT files without page breaks are split into pages of this size
HANDWRITING_CONF = 60  # below this average OCR confidence a page is treated as handwritten
                       # (measured: handwritten notes 34-42, a typed scan 84)
MAX_TRANSCRIBE = 40    # most pages per document sent to Gemini for transcription
SUFFIXES = (".pdf", ".docx", ".txt", ".md")
UTF8 = {"encoding": "utf-8", "errors": "replace"}   # Tesseract prints UTF-8; Windows would guess cp1252

HEADING = re.compile(
    r"^(\d{1,2}(\.\d{1,2}){0,2}\.?"                              # "9." or "4.1" on its own line
    r"|(section|part|annexure|appendix|schedule|chapter)\b.{0,60}"  # "Section 3 - Bid Data Sheet"
    r"|[A-H]\.\s+[A-Z][A-Za-z ,&/-]{2,50}"                      # "C. Preparation of Bid"
    r"|#{1,6}\s+\S.{0,100})$",                                   # "## Results" (Markdown, Word headings)
    re.IGNORECASE,
)


# Old Hindi fonts (Kruti Dev and similar) store Hindi as Latin letters mixed with symbols,
# like  dk;kZy; uxj ifj"kn.  Real English almost never has these symbols inside a word.
LEGACY = re.compile(r"[A-Za-z][;\"<>{}\[\]@~^|\\\u00d8\u00c1\u00d1\u00bc\u00bd\u00b4\u00bf\u00a6]+[A-Za-z]")


def looks_legacy_hindi(text):
    return len(LEGACY.findall(text)) >= 15


def identifiers(text):
    """Emails, reference numbers and dates from a text layer, which stay exact even in old fonts."""
    found = re.findall(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)
    found += [t for t in re.findall(r"[\w.@/:-]*\d[\w.@/:-]*", text) if len(t) >= 4]
    return list(dict.fromkeys(found))[:40]


def has_tesseract():
    return shutil.which("tesseract") is not None


def ocr_langs():
    try:
        out = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True, **UTF8).stdout
    except OSError:
        return "eng"
    langs = [l for l in ("eng", "hin") if l in out.split()]
    return "+".join(langs) or "eng"


def ocr_page(page, langs):
    """OCR one page with tesseract, turning it upright first (scans are often sideways).

    Returns (text, confidence), where confidence is tesseract's average word confidence (0-100).
    """
    with tempfile.TemporaryDirectory() as tmp:
        small = Path(tmp) / "small.png"
        page.get_pixmap(dpi=150).save(small)
        osd = subprocess.run(["tesseract", str(small), "-", "--psm", "0"],
                             capture_output=True, text=True, **UTF8).stdout
        m = re.search(r"Rotate: (\d+)", osd)
        if m and int(m.group(1)):
            page.set_rotation((page.rotation + int(m.group(1))) % 360)
        big = Path(tmp) / "page.png"
        page.get_pixmap(dpi=OCR_DPI).save(big)
        out = Path(tmp) / "out"
        subprocess.run(["tesseract", str(big), str(out), "-l", langs, "--psm", "3", "txt", "tsv"],
                       capture_output=True, text=True, **UTF8)
        text = out.with_suffix(".txt").read_text(encoding="utf-8", errors="replace") \
            if out.with_suffix(".txt").exists() else ""
        confs = []
        tsv = out.with_suffix(".tsv")
        if tsv.exists():
            for row in tsv.read_text(encoding="utf-8", errors="replace").splitlines()[1:]:
                cols = row.split("\t")
                if len(cols) == 12 and cols[0] == "5" and cols[11].strip():
                    try:
                        confs.append(float(cols[10]))
                    except ValueError:
                        pass
        return text, (sum(confs) / len(confs) if confs else 0.0)


def page_image(page, rotation):
    """JPEG of the page as it was photographed (tesseract's rotation guess fails on handwriting)."""
    page.set_rotation(rotation)
    return page.get_pixmap(dpi=150).tobytes("jpeg", jpg_quality=80)


def try_transcribe(transcribe, image, log, num):
    """Call Gemini, waiting and retrying when the free tier is busy or rate-limited."""
    for attempt in range(3):
        try:
            return transcribe(image)
        except Exception as e:
            msg = str(e)
            if attempt < 2 and any(code in msg for code in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE")):
                log(f"Gemini busy on page {num}, waiting 20 s")
                time.sleep(20)
                continue
            log(f"could not transcribe page {num}: {msg[:80]}")
            return None


def is_hindi(text):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    return sum(1 for c in letters if "ऀ" <= c <= "ॿ") / len(letters) > 0.3


def read_pages(path, ocr=True, max_ocr_pages=60, log=print, transcribe=None):
    """Return [{"page", "lines", "ocr", "handwritten", "tables"}] for every page of the document.

    transcribe: optional function(jpeg bytes) -> text (Gemini). Used for pages that OCR
    cannot read, such as handwritten notes, and for scans when tesseract is not installed.
    """
    suffix = Path(path).suffix.lower()
    if suffix == ".docx":
        return docx_pages(path)
    if suffix in (".txt", ".md"):
        text = Path(path).read_text(encoding="utf-8", errors="replace")
        return paginate([("line", l) for l in text.splitlines()])
    doc = pymupdf.open(path)
    langs = ocr_langs() if ocr and has_tesseract() else None
    if ocr and not langs:
        log("tesseract is not installed: scanned pages will be skipped"
            if not transcribe else "tesseract is not installed: scanned pages will be read by Gemini")
    pages, n_ocr, n_gemini, skipped = [], 0, 0, []
    for num, page in enumerate(doc, start=1):
        text = page.get_text()
        used_ocr = handwritten = False
        scanned = len(text.strip()) < MIN_TEXT
        legacy = not scanned and looks_legacy_hindi(text)
        if (scanned or legacy) and ocr and n_ocr < max_ocr_pages:
            rotation = page.rotation
            conf = 0.0
            keep = identifiers(text) if legacy else []
            if langs:
                log(f"OCR page {num} ({langs})" + (" - old Hindi font, text layer is unreadable" if legacy else ""))
                text, conf = ocr_page(page, langs)
                used_ocr = True
            if scanned and conf < HANDWRITING_CONF:
                if transcribe and n_gemini < MAX_TRANSCRIBE:
                    log(f"page {num}: OCR could not read it (confidence {conf:.0f}), reading it with Gemini")
                    got = try_transcribe(transcribe, page_image(page, rotation), log, num)
                    n_gemini += 1
                    if got and got.strip():
                        text, used_ocr, handwritten = got, True, True
                elif langs:
                    skipped.append(num)
            if keep and used_ocr:
                text += "\n[TEXT LAYER] " + " ".join(keep)
            n_ocr += 1
        lines = [re.sub(r"\s+", " ", l).strip() for l in text.splitlines()]
        pages.append({
            "page": num,
            "lines": [l for l in lines if l],
            "ocr": used_ocr,
            "handwritten": handwritten,
            "low_quality": num in skipped,
            "tables": [] if used_ocr else table_rows(page),
        })
    if skipped:
        log(f"{len(skipped)} pages look handwritten or unclear (OCR confidence below "
            f"{HANDWRITING_CONF}); turn on Gemini reading to index them properly")
    return pages


def table_rows(page):
    """Rows of each table on the page, with column headers attached to the values."""
    out = []
    try:
        found = page.find_tables()
    except Exception:
        return out
    for tab in found.tables:
        lines = format_table(tab.extract())
        if lines:
            out.append(lines)
    return out


def format_table(rows):
    rows = [[(c or "").replace("\n", " ").strip() for c in r] for r in rows]
    rows = [r for r in rows if any(r)]
    if len(rows) < 2:
        return []
    ncols = max(len(r) for r in rows)
    lines = []
    if ncols <= 3:
        # label | : | value forms: the first row is not a header
        for r in rows:
            line = " ".join(c for c in r if c)
            if line:
                lines.append(line)
    else:
        header = rows[0]
        for r in rows[1:]:
            pairs = []
            for j, cell in enumerate(r):
                if not cell:
                    continue
                label = header[j] if j < len(header) else ""
                pairs.append(f"{label}: {cell}" if label else cell)
            if pairs:
                lines.append(" | ".join(pairs))
    return lines


def paginate(items, use_breaks=False):
    """Pages for files without real pages. items: ("line", text), ("table", rows) or ("break",).
    Word's own page breaks are used when the file has them; otherwise a page is ~PAGE_CHARS."""
    pages, cur, size = [], {"lines": [], "tables": []}, 0

    def flush():
        nonlocal cur, size
        if cur["lines"]:
            pages.append({"page": len(pages) + 1, "ocr": False, **cur})
        cur, size = {"lines": [], "tables": []}, 0

    for item in items:
        if item[0] == "break":
            if use_breaks:
                flush()
            continue
        if not use_breaks and size >= PAGE_CHARS:
            flush()
        if item[0] == "line":
            line = re.sub(r"\s+", " ", item[1]).strip()
            if line:
                cur["lines"].append(line)
                size += len(line)
        else:
            rows = [[(c or "").strip() for c in r] for r in item[1]]
            for r in rows:
                line = " | ".join(c for c in r if c)
                if line:
                    cur["lines"].append(line)
                    size += len(line)
            table = format_table(rows)
            if table:
                cur["tables"].append(table)
    flush()
    return pages


def docx_pages(path):
    from docx import Document
    from docx.oxml.ns import qn

    def text_of(el):
        return "".join(t.text or "" for t in el.iter(qn("w:t")))

    items, breaks = [], 0
    for el in Document(path).element.body.iterchildren():
        if el.tag == qn("w:p"):
            if (any(True for _ in el.iter(qn("w:lastRenderedPageBreak")))
                    or any(b.get(qn("w:type")) == "page" for b in el.iter(qn("w:br")))):
                items.append(("break",))
                breaks += 1
            style = el.find(f"{qn('w:pPr')}/{qn('w:pStyle')}")
            name = (style.get(qn("w:val")) or "").lower() if style is not None else ""
            text = text_of(el).strip()
            if text:
                items.append(("line", f"# {text}" if name.startswith(("heading", "title")) else text))
        elif el.tag == qn("w:tbl"):
            rows = [[text_of(tc).strip() for tc in tr.iter(qn("w:tc"))] for tr in el.iter(qn("w:tr"))]
            items.append(("table", rows))
    return paginate(items, use_breaks=breaks > 0)


def furniture(pages):
    """Running headers and footers: lines that repeat at the top or bottom of several pages."""
    if len(pages) < 5:
        return set()
    seen = Counter()
    for p in pages:
        edge = p["lines"][:3] + p["lines"][-3:]
        seen.update({key(l) for l in edge if sum(c.isalpha() for c in l) >= 4})
    return {l for l, n in seen.items() if n >= 3}


def key(line):
    return re.sub(r"\d+", "#", line.lower())


def split_sections(pages):
    """Group the document's lines into sections that start at clause headings.

    Returns (sections, where) with where[(page, line_number)] = section number.
    """
    skip = furniture(pages)
    sections, where = [], {}
    cur = {"title": "", "parts": []}      # parts: [(page, text)]

    def size(sec):
        return sum(len(t) for _, t in sec["parts"])

    for p in pages:
        lines = p["lines"]
        for i, line in enumerate(lines):
            if key(line) in skip:
                where[(p["page"], i)] = len(sections)
                continue
            if HEADING.match(line) and size(cur) >= SMALL_SECTION:
                sections.append(cur)
                title = line
                nxt = lines[i + 1] if i + 1 < len(lines) else ""
                if re.fullmatch(r"[\d.]+", line) and 0 < len(nxt) < 80:
                    title = f"{line} {nxt}"
                cur = {"title": title, "parts": []}
            cur["parts"].append((p["page"], line))
            where[(p["page"], i)] = len(sections)
    if cur["parts"]:
        sections.append(cur)
    return sections, where


def chunk_text(text, size=CHUNK_CHARS, overlap=OVERLAP):
    """Split text into pieces of about `size` characters. Returns [(start, piece)]."""
    out, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(" ", start, end)
            if cut > start + size // 2:
                end = cut
        piece = text[start:end].strip()
        if piece:
            out.append((start, piece))
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return out


def build(path, ocr=True, translate=None, log=print, transcribe=None):
    """Chunks and sections for one document.

    translate: optional function(text) -> English text, used for Hindi pages.
    transcribe: optional function(jpeg bytes) -> text, used for pages OCR cannot read.
    """
    source = Path(path).name
    stem = Path(path).stem
    pages = read_pages(path, ocr=ocr, log=log, transcribe=transcribe)

    if translate:
        for p in pages:
            text = " ".join(p["lines"])
            if is_hindi(text):
                log(f"translating page {p['page']}")
                try:
                    english = translate(text)
                except Exception as e:
                    log(f"translation failed on page {p['page']}: {str(e)[:80]}")
                    continue
                p["lines"] = p["lines"] + ["[ENGLISH TRANSLATION]"] + english.splitlines()

    groups, where = split_sections(pages)
    sections = []
    for sec in groups:
        text, starts, pages_at = "", [], []
        for page, line in sec["parts"]:
            starts.append(len(text))
            pages_at.append(page)
            text += line + " "
        page_at = [[st, pg] for j, (st, pg) in enumerate(zip(starts, pages_at))
                   if j == 0 or pg != pages_at[j - 1]]
        sections.append({"title": sec["title"], "pages": sorted(set(pages_at)),
                         "page_at": page_at, "text": text.strip()})

    # Search chunks are cut from each page's running text (this scored best in the eval);
    # each one remembers the clause it starts in, so the whole clause can be sent to Gemini.
    chunks = []
    for p in pages:
        text, line_at = "", []
        for i, line in enumerate(p["lines"]):
            line_at.append(len(text))
            text += line + " "
        text = text.strip()
        for i, (pos, piece) in enumerate(chunk_text(text)):
            line = max(j for j, st in enumerate(line_at) if st <= pos)
            chunks.append({
                "id": f"{stem}_p{p['page']}_c{i}",
                "source": source,
                "page": p["page"],
                "section": where.get((p["page"], line), 0),
                "text": piece,
            })
        section = where.get((p["page"], 0), 0)
        for t_num, rows in enumerate(p["tables"]):
            buf, parts = "", []
            for row in rows:
                if buf and len(buf) + len(row) > CHUNK_CHARS:
                    parts.append(buf)
                    buf = ""
                buf = f"{buf} || {row}" if buf else row
            if buf:
                parts.append(buf)
            for i, piece in enumerate(parts):
                chunks.append({
                    "id": f"{stem}_p{p['page']}_t{t_num}_{i}",
                    "source": source,
                    "page": p["page"],
                    "section": section,
                    "text": "[TABLE] " + piece,
                })

    info = {
        "pages": len(pages),
        "ocr_pages": [p["page"] for p in pages if p["ocr"]],
        "handwritten_pages": [p["page"] for p in pages if p.get("handwritten")],
        "low_quality_pages": [p["page"] for p in pages if p.get("low_quality")],
        "empty_pages": [p["page"] for p in pages if not p["lines"]],
        "format": Path(path).suffix.lower().lstrip("."),
    }
    return chunks, sections, info


if __name__ == "__main__":
    pdf = sys.argv[1] if len(sys.argv) > 1 else "data/TenderDocument.pdf"
    chunks, sections, info = build(pdf)
    print(f"{pdf}: {info['pages']} pages, {len(sections)} sections, {len(chunks)} chunks, "
          f"OCR pages {info['ocr_pages']}")
    for s in sections[:40]:
        print(f"  p{s['pages'][0]:>3}  {len(s['text']):>5} chars  {s['title'][:70]}")
