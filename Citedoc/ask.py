# ask.py
# Answer a question: retrieve, rerank, (maybe) rewrite the query, build context, ask Gemini
# (or a local model when RAG_OFFLINE=1), then check the citations and numbers in the answer.
#
#   python ask.py
import hashlib
import json
import logging
import os
import re
import time
import warnings
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()
logging.getLogger("google_genai").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message=".*automatic function calling.*")

import local_llm
import query
from local_llm import OFFLINE
from query import HERE, rerank

MODEL = local_llm.LOCAL_MODEL if OFFLINE else os.environ.get("RAG_MODEL", "gemini-3.5-flash-lite")
MODE = os.environ.get("RAG_MODE", "hybrid")
TOP_K = int(os.environ.get("RAG_TOP_K", "15"))             # candidates from hybrid search
KEEP = int(os.environ.get("RAG_KEEP", "10"))                # chunks kept after reranking
MULTIQ = int(os.environ.get("RAG_MULTIQ", "1"))            # allow query rewriting
REWRITE_BELOW = float(os.environ.get("RAG_REWRITE_BELOW", "0.30"))   # rewrite only if unsure
REFUSE_BELOW = float(os.environ.get("RAG_REFUSE_BELOW", "0.02"))     # refuse without calling Gemini
MIN_DENSE = float(os.environ.get("RAG_MIN_SCORE", "0.60"))  # old gate, used when reranker is off
EXPAND = int(os.environ.get("RAG_EXPAND", "3"))            # best hits that get their whole clause
SECTION_MAX = int(os.environ.get("RAG_SECTION_MAX", "1800"))  # send whole clause if shorter
SECTION_MIN = int(os.environ.get("RAG_SECTION_MIN", "700"))   # shorter clauses also get neighbours
CONTEXT_MAX = int(os.environ.get("RAG_CONTEXT_MAX", "9000"))  # characters of excerpts
FALLBACK_MODEL = os.environ.get("RAG_FALLBACK_MODEL", "gemini-3.5-flash")  # "none" to turn off
FALLBACK_ABOVE = float(os.environ.get("RAG_FALLBACK_ABOVE", "0.5"))  # retry a refusal above this
TRANSCRIBE_MODEL = os.environ.get("RAG_TRANSCRIBE_MODEL", MODEL)   # reads handwritten pages
if OFFLINE:
    FALLBACK_MODEL = "none"          # the stronger second opinion is a Gemini model
    TRANSCRIBE_MODEL = MODEL
USE_RERANKER = query.RERANK_MODEL.lower() != "none"
SETTINGS = (f"{MODEL}|{MODE}|{TOP_K}|{KEEP}|{MULTIQ}|{REWRITE_BELOW}|{REFUSE_BELOW}|"
            f"{EXPAND}|{SECTION_MAX}|{CONTEXT_MAX}|{query.RERANK_MODEL}|{query.INDEX_VERSION}|"
            f"{FALLBACK_MODEL}|{FALLBACK_ABOVE}|{SECTION_MIN}|stem1")

REFUSAL = "I can't find this in the document."
INSTRUCTIONS = (
    "You answer questions about the user's documents using ONLY the excerpts below. "
    "Each excerpt starts with its file name and pages; [p.N] marks inside an excerpt show where "
    "a new page starts. After each fact, cite the file and exact page like [report.pdf p.17]. "
    "Answer in the same language as the question. Be direct: start with the answer, then any "
    "needed detail. If the question asks for an explanation or summary, write it in your own "
    "words from the excerpts, still citing pages. "
    "Excerpts marked [TABLE] show table rows as 'Column: value' pairs; use those column labels. "
    "Text after [ENGLISH TRANSLATION] is a machine translation of a Hindi page; prefer numbers "
    "from the original text. "
    "Rules for numbers: when a question asks for an amount, date or period and the excerpts contain "
    "several numbers, report only a number whose label is clearly attached to it in the text, and "
    "quote that label. If the labels are missing or ambiguous, list the candidate numbers with their "
    "pages and say the labels are unclear. If different excerpts give different values for the same "
    "item, report both values with their pages. Never guess which number is meant. "
    f"If the excerpts do not contain the answer, reply exactly: {REFUSAL}"
)

_client = None


def client():
    global _client
    if OFFLINE:
        raise RuntimeError("offline mode: Gemini is turned off")
    if _client is None:
        from google import genai
        _client = genai.Client()
    return _client


def generate(prompt, as_json=False, model=None):
    if OFFLINE:
        return local_llm.generate(prompt, as_json)
    from google.genai import types

    config = types.GenerateContentConfig(
        temperature=0, response_mime_type="application/json" if as_json else None)
    return client().models.generate_content(model=model or MODEL, contents=prompt,
                                            config=config).text


def translate_hindi(text):
    return generate(
        "Translate this OCR text of a Hindi document into English. Keep every "
        "number, amount, date, name and reference number exactly as written. Skip OCR noise. "
        "Output only the translation.\n\n" + text)


TRANSCRIBE_PROMPT = (
    "These are photos or scans of {n} pages, in order, often handwritten notes. For each page, "
    "write a line '=== PAGE k ===' (k = 1 to {n}) and then all the text on that page exactly as "
    "written, in reading order. A page may be sideways or upside down: read it the right way up. "
    "Keep headings, numbered points, bullets and arrows (write arrows as ->). For a diagram or "
    "table, write its labels and what connects to what. Write [?] for a word you cannot read. "
    "Do not summarise, explain or add anything.")


TRANSCRIBE_ONE = (
    "This is a photo or scan of one page, often handwritten notes. Write all the text on the page "
    "exactly as written, in reading order. Keep headings, numbered points, bullets and arrows "
    "(write arrows as ->). Write [?] for a word you cannot read. Do not summarise, explain or add "
    "anything.")


def transcribe_pages(images):
    """Text of each page image (JPEG bytes), for handwriting and scans that OCR cannot read.

    Several pages go in one call, which keeps under the free tier's calls-per-minute limit.
    Returns one string per image, or raises ValueError if the pages could not be split apart.
    """
    if OFFLINE:
        return [local_llm.generate(TRANSCRIBE_ONE, image=img) for img in images]
    from google.genai import types

    parts = [types.Part.from_bytes(data=img, mime_type="image/jpeg") for img in images]
    resp = client().models.generate_content(
        model=TRANSCRIBE_MODEL, contents=parts + [TRANSCRIBE_PROMPT.format(n=len(images))],
        config=types.GenerateContentConfig(temperature=0))
    text = resp.text or ""
    if not text.strip():
        reason = "unknown"
        try:
            reason = str(resp.candidates[0].finish_reason)
        except (AttributeError, IndexError, TypeError):
            reason = str(getattr(resp, "prompt_feedback", None) or "no candidates")
        raise RuntimeError(f"empty reply from Gemini (reason: {reason})")
    pieces = re.split(r"^[\s*#_]*=+\s*PAGE\s*\d+\s*=+[\s*#_]*$", text, flags=re.MULTILINE | re.IGNORECASE)
    pages = [p.strip() for p in pieces[1:]]
    if len(pages) != len(images):
        if len(images) == 1:
            return [text.strip()]
        raise ValueError(f"expected {len(images)} pages, got {len(pages)}")
    return pages


# ---------------------------------------------------------------- retrieval steps
def rewrite_queries(q):
    """Two alternative search queries in the wording the document itself would likely use."""
    text = generate(
        "Rewrite this question as 2 different short search queries that use the wording the "
        "document itself would likely use: its formal terms, section headings or table labels "
        "(for example 'Period of Validity of Bid' instead of 'how long is my bid valid'). "
        "Output only the 2 queries, one per line, with no numbering or extra text."
        "\n\nQUESTION: " + q)
    lines = [re.sub(r"^[\s\-\*\d\.\)]+", "", l).strip() for l in text.splitlines()]
    return [l for l in lines if l][:2]


def best(hits):
    if not hits:
        return 0.0
    return max(h["rerank"] for h in hits) if USE_RERANKER else max(h["score"] for h in hits)


def english(hits):
    """The reranker only understands English; its scores mean little for Hindi text."""
    from ingest import is_hindi

    return not any(is_hindi(h["text"]) for h in hits[:3])


def with_pages(sec, start=0, end=None):
    """Section text between start and end, with [p.N] marks where pages change."""
    text = sec["text"]
    end = len(text) if end is None else end
    marks = [(pos, pg) for pos, pg in sec.get("page_at", []) if start < pos < end]
    out, last = [], start
    for pos, pg in marks:
        out.append(text[last:pos])
        out.append(f"[p.{pg}] ")
        last = pos
    out.append(text[last:end])
    return "".join(out).strip()


def context_blocks(lib, hits):
    """Turn the kept chunks into excerpts. The best EXPAND hits get their whole clause (when it
    is short) or their neighbouring chunks; the rest are sent as they are."""
    blocks, used_sections, used_idx = [], set(), set()
    for rank, h in enumerate(hits):
        if h["idx"] in used_idx or (h["doc"], h["section"]) in used_sections:
            continue
        sec = lib.section(h)
        table = h["text"].startswith("[TABLE]")
        if rank < EXPAND and not table and len(sec["text"]) <= SECTION_MAX:
            used_sections.add((h["doc"], h["section"]))
            text = with_pages(sec)
            pages = set(sec["pages"])
            if h["text"] not in sec["text"]:        # chunk runs past the end of the clause
                text = merge([text, h["text"]])
                pages.add(h["page"])
            if len(sec["text"]) < SECTION_MIN:      # tiny clause (e.g. a table cut into pieces):
                for n in lib.neighbours(h["idx"]):  # the answer is often in the next chunk
                    if n["text"].startswith("[TABLE]") or n["idx"] in used_idx or n["text"] in text:
                        continue
                    used_idx.add(n["idx"])
                    text = merge([text, n["text"]]) if n["idx"] > h["idx"] else merge([n["text"], text])
                    pages.add(n["page"])
            blocks.append({"source": h["source"], "pages": sorted(pages), "text": text,
                           "title": sec["title"]})
            continue
        group = [h]
        if rank < EXPAND and not table:
            near = [n for n in lib.neighbours(h["idx"]) if not n["text"].startswith("[TABLE]")]
            group = [n for n in near if n["idx"] < h["idx"]] + [h] + \
                    [n for n in near if n["idx"] > h["idx"]]
        group = [g for g in group if g["idx"] not in used_idx]
        used_idx.update(g["idx"] for g in group)
        blocks.append({"source": h["source"], "pages": sorted({g["page"] for g in group}),
                       "text": merge([g["text"] for g in group]), "title": sec["title"]})

    out, total = [], 0
    for b in blocks:                         # keep the best blocks within the size budget
        if out and total + len(b["text"]) > CONTEXT_MAX:
            continue
        total += len(b["text"])
        out.append(b)
    return out


def merge(texts):
    """Join overlapping consecutive chunks without repeating the overlap."""
    out = texts[0]
    for t in texts[1:]:
        cut = 0
        for n in range(min(len(out), len(t), 150), 15, -1):
            if out.endswith(t[:n]):
                cut = n
                break
        out = out + (t[cut:] if cut else " " + t)
    return out


def label(block):
    p = block["pages"]
    pages = f"p.{p[0]}" if len(p) == 1 else f"p.{p[0]}-{p[-1]}"
    return f"[{block['source']} {pages}]"


# ---------------------------------------------------------------- answer checks
CITE = re.compile(r"\[([^\[\]]*?\.(?:pdf|docx|txt|md))([^\[\]]*)\]", re.IGNORECASE)


def digits(s):
    return re.sub(r"(?<=\d),(?=\d)", "", s)


def check_answer(text, blocks, question=""):
    """Warnings for cited pages that were not in the excerpts, and numbers not found in them."""
    if text.strip().startswith(REFUSAL[:20]):
        return []
    found = []
    allowed = {(b["source"].lower(), p) for b in blocks for p in b["pages"]}
    for m in CITE.finditer(text):
        src = m.group(1).strip().lower()
        for p in re.findall(r"\d+", m.group(2)):
            if (src, int(p)) not in allowed:
                found.append(f"Cites {m.group(1).strip()} p.{p}, which was not in the retrieved text.")
    haystack = digits(" ".join(b["text"] for b in blocks) + " " + question)
    body = CITE.sub(" ", text)
    missing = []
    for num in re.findall(r"\d[\d,]*(?:\.\d+)?", body):
        n = digits(num).rstrip(".")
        n = re.sub(r"\.0+$", "", n)
        if len(re.sub(r"\D", "", n)) < 2 or n in missing:
            continue
        if n not in haystack:
            missing.append(n)
    if missing:
        found.append("These numbers are not in the retrieved text, check them: " + ", ".join(missing))
    return found


# ---------------------------------------------------------------- cache
CACHE_FILE = HERE / "cache" / "answers.json"
_cache = None


def cache():
    global _cache
    if _cache is None:
        try:
            _cache = json.loads(CACHE_FILE.read_text("utf-8"))
        except (OSError, ValueError):
            _cache = {}
    return _cache


def cache_key(lib, q, docs):
    q = re.sub(r"\s+", " ", q.strip().lower())
    raw = f"{lib.fingerprint()}|{SETTINGS}|{sorted(docs or lib.names())}|{q}"
    return hashlib.sha1(raw.encode()).hexdigest()


def cache_put(key, value):
    cache()[key] = value
    try:
        CACHE_FILE.parent.mkdir(exist_ok=True)
        tmp = CACHE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(_cache, ensure_ascii=False), "utf-8")
        tmp.replace(CACHE_FILE)
    except OSError:
        pass


# ---------------------------------------------------------------- main entry
@dataclass
class Answer:
    text: str
    hits: list
    blocks: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    llm_calls: int = 0
    seconds: float = 0.0
    cached: bool = False
    rewrote: bool = False
    confidence: float = 0.0
    fallback: bool = False          # answered by the stronger model after a doubtful refusal


def answer(q, docs=None, lib=None, use_cache=True):
    lib = lib or default_library()
    key = cache_key(lib, q, docs)
    if use_cache and key in cache():
        return Answer(**{**cache()[key], "cached": True, "llm_calls": 0, "seconds": 0.0})

    start = time.time()
    calls = 0
    hits = rerank(q, lib.search(q, TOP_K, docs, mode=MODE))
    rewrote = False
    trust = USE_RERANKER and english(hits)
    if MULTIQ and (best(hits) < REWRITE_BELOW if trust else True):
        rewrote = True
        calls += 1
        try:
            alts = rewrite_queries(q)
        except Exception:
            alts = []
        seen = {h["idx"] for h in hits}
        extra = []
        for alt in alts:
            for h in lib.search(alt, 4, docs, mode=MODE):
                if h["idx"] not in seen:
                    seen.add(h["idx"])
                    extra.append(h)
        hits = rerank(q, hits + extra)

    confidence = best(hits)
    # Scanned (OCR) and Hindi text make the reranker score unreliable, so such documents
    # never get the early refusal: Gemini reads the excerpts and decides.
    ocr = any(lib.docs[d]["meta"].get("ocr_pages") for d in {h["doc"] for h in hits[:3]})
    unreliable = ocr or not english(hits)
    if not USE_RERANKER:
        gate = MIN_DENSE
    else:
        gate = 0.0 if unreliable else REFUSE_BELOW
    if not hits or confidence < gate:
        result = Answer(REFUSAL, hits[:KEEP], llm_calls=calls, rewrote=rewrote,
                        confidence=confidence, seconds=round(time.time() - start, 2))
        return result

    kept = hits[:KEEP]
    blocks = context_blocks(lib, kept)
    context = "\n\n".join(f"{label(b)}\n{b['text']}" for b in blocks)
    prompt = f"{INSTRUCTIONS}\n\nEXCERPTS:\n{context}\n\nQUESTION: {q}"
    text = generate(prompt)
    calls += 1
    # The fast model sometimes refuses with the answer in front of it. When search was confident
    # (or the text is Hindi, where the reranker can't judge), ask the stronger model once.
    fallback = False
    if (text.strip().startswith(REFUSAL[:20]) and FALLBACK_MODEL.lower() != "none"
            and FALLBACK_MODEL != MODEL and (confidence >= FALLBACK_ABOVE or unreliable)):
        try:
            text = generate(prompt, model=FALLBACK_MODEL)
            fallback = True
        except Exception:
            pass                    # e.g. its free quota is used up: keep the first answer
        calls += 1
    warn = check_answer(text, blocks, q)
    if OFFLINE and not CITE.search(text) and not text.strip().startswith(REFUSAL[:20]):
        warn.append("This answer does not cite a page. Check it against the excerpts below.")
    result = Answer(text, kept, blocks, warn, calls,
                    round(time.time() - start, 2), False, rewrote, confidence, fallback)
    if use_cache:
        cache_put(key, {"text": result.text, "warnings": result.warnings, "fallback": fallback,
                        "rewrote": result.rewrote, "confidence": result.confidence,
                        "blocks": blocks, "hits": [{**h, "text": h["text"][:600]} for h in kept]})
    return result


_library = None


def default_library():
    global _library
    if _library is None:
        _library = query.load_library()
    return _library


if __name__ == "__main__":
    lib = default_library()
    print(f"[docs={lib.names()} mode={MODE} top_k={TOP_K} keep={KEEP} reranker={query.RERANK_MODEL}]")
    while True:
        q = input("\nQuestion (blank to quit): ").strip()
        if not q:
            break
        try:
            a = answer(q, lib=lib)
        except Exception as e:      # e.g. Gemini free-tier rate limit (429) or no network
            print(f"\nCould not get an answer ({str(e)[:200]})."
                  + ("" if OFFLINE else " Wait about 15 seconds and ask again."))
            continue
        print("\n" + a.text)
        for w in a.warnings:
            print("WARNING:", w)
        print(f"\n[{a.llm_calls} {local_llm.NAME} calls, {a.seconds}s, confidence {a.confidence:.2f}, "
              f"rewrote={a.rewrote}, cached={a.cached}]")
        print("Excerpts:", [label(b) for b in a.blocks])
