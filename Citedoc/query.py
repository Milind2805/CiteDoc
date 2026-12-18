# query.py
# The document library and retrieval: BM25, dense embeddings, hybrid fusion and reranking.
#
#   python query.py                   # ask retrieval-only questions in the terminal
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
INDEX_DIR = HERE / "indexes"
INDEX_VERSION = 3            # bump when ingest.py changes how chunks are made
SUFFIXES = (".pdf", ".docx", ".txt", ".md")

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
PREFIX = "Represent this sentence for searching relevant passages: "
RERANK_MODEL = os.environ.get("RAG_RERANKER", "cross-encoder/ms-marco-MiniLM-L-6-v2")

_embedder = None
_reranker = None


def load_model(cls, name):
    """In offline mode use the copy on disk without contacting Hugging Face; the first run has to
    download the model (nothing from your documents is sent)."""
    from local_llm import OFFLINE
    if OFFLINE:
        try:
            return cls(name, local_files_only=True)
        except Exception:
            print(f"[query] {name} is not on this computer yet, downloading it once", flush=True)
    return cls(name)


def embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = load_model(SentenceTransformer, EMBED_MODEL)
    return _embedder


def embed(texts, query=False):
    if query:
        texts = [PREFIX + t for t in texts]
    return embedder().encode(texts, batch_size=32, normalize_embeddings=True).astype(np.float32)


def reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = load_model(CrossEncoder, RERANK_MODEL)
    return _reranker


def rerank(question, hits):
    """Score each hit against the question with a cross-encoder (0..1, higher is better)."""
    if not hits:
        return hits
    if RERANK_MODEL.lower() == "none":
        for h in hits:
            h["rerank"] = h["score"]
        return sorted(hits, key=lambda h: h["rerank"], reverse=True)
    raw = np.asarray(reranker().predict([(question, h["text"]) for h in hits]), dtype=float)
    if raw.min() < 0 or raw.max() > 1:
        raw = 1 / (1 + np.exp(-raw))
    for h, s in zip(hits, raw):
        h["rerank"] = float(s)
    return sorted(hits, key=lambda h: h["rerank"], reverse=True)


# ---------------------------------------------------------------- BM25
STOP = {"the", "a", "an", "of", "and", "or", "to", "in", "for", "is", "are", "be", "by", "on",
        "at", "as", "with", "what", "which", "that", "this", "shall", "if", "it", "from", "any",
        "does", "do", "how", "who", "when", "where"}


def stem(w):
    """Light suffix stripping so 'opened', 'opening' and 'opens' all match 'open'."""
    if len(w) <= 3 or not (w.isalpha() and w.isascii()):
        return w
    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("ss"):
        pass
    elif w.endswith("s"):
        w = w[:-1]
    for suffix in ("ing", "ed"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            w = w[:-len(suffix)]
            if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "lsz":
                w = w[:-1]                                     # bidding -> bid
            break
    if w.endswith("e") and len(w) > 3:
        w = w[:-1]                                             # date, dated, dates -> dat
    return w


def tokenize(text):
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())        # 4,31,005 -> 431005
    out = []
    for t in re.findall(r"[a-z0-9]+(?:\.[0-9]+)*|[\u0900-\u097f]+", text):
        if t in STOP:
            continue
        t = stem(t)
        out.append(t)
        if "." in t:                                           # 4310.00 also matches 4310
            out.extend(p for p in t.split(".") if p)
    return out


def file_hash(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------- library
class Library:
    """All loaded documents, searchable together or one at a time."""

    def __init__(self):
        self.docs = {}          # file name -> {"chunks", "sections", "emb", "meta", "facts"}
        self._index()

    def copy(self):
        other = Library.__new__(Library)
        other.docs = dict(self.docs)
        other._index()
        return other

    def names(self):
        return list(self.docs)

    def add(self, name, chunks, sections, emb, meta, facts=None):
        self.docs[name] = {"chunks": chunks, "sections": sections, "emb": emb,
                           "meta": meta, "facts": facts}
        self._index()

    def _index(self):
        self.chunks = []
        for name, d in self.docs.items():
            for c in d["chunks"]:
                self.chunks.append({**c, "doc": name})
        parts = [d["emb"] for d in self.docs.values() if len(d["chunks"])]
        self.emb = np.vstack(parts) if parts and all(p is not None for p in parts) else None
        self.doc_of = np.array([c["doc"] for c in self.chunks])
        self.inv = defaultdict(list)
        self.dl = np.zeros(len(self.chunks))
        for i, c in enumerate(self.chunks):
            tf = Counter(tokenize(c["text"]))
            self.dl[i] = sum(tf.values())
            for t, n in tf.items():
                self.inv[t].append((i, n))
        self.avgdl = self.dl.mean() if len(self.chunks) else 1.0

    # ------------------------------------------------------------ scoring
    def bm25(self, question, k1=1.5, b=0.75):
        scores = np.zeros(len(self.chunks))
        n = len(self.chunks)
        for t in set(tokenize(question)):
            postings = self.inv.get(t)
            if not postings:
                continue
            idf = math.log(1 + (n - len(postings) + 0.5) / (len(postings) + 0.5))
            for i, tf in postings:
                scores[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * self.dl[i] / self.avgdl))
        return scores

    def dense(self, question):
        if self.emb is None:
            raise RuntimeError("embeddings are missing; run build_index.py")
        return self.emb @ embed([question], query=True)[0]

    def search(self, question, k=10, docs=None, mode="hybrid", pool=50, rrf_k=60):
        """Top-k chunks, best first. docs: list of file names to search (None = all).

        score is the dense cosine similarity (BM25 score in bm25 mode).
        """
        if not self.chunks:
            return []
        allowed = np.isin(self.doc_of, list(docs)) if docs else np.ones(len(self.chunks), bool)
        dense = self.dense(question) if mode in ("dense", "hybrid") else None
        bm = self.bm25(question) if mode in ("bm25", "hybrid") else None

        def ranking(scores, need_positive=False):
            s = np.where(allowed, scores, -np.inf)
            order = np.argsort(-s)[:pool]
            return [int(i) for i in order if np.isfinite(s[i]) and (not need_positive or s[i] > 0)]

        if mode == "dense":
            order = ranking(dense)[:k]
            fused = {i: float(dense[i]) for i in order}
        elif mode == "bm25":
            order = ranking(bm, need_positive=True)[:k]
            fused = {i: float(bm[i]) for i in order}
        else:
            fused = defaultdict(float)
            for lst in (ranking(dense), ranking(bm, need_positive=True)):
                for rank, i in enumerate(lst, start=1):
                    fused[i] += 1.0 / (rrf_k + rank)
            order = sorted(fused, key=fused.get, reverse=True)[:k]

        return [self.hit(i, score=float(dense[i]) if dense is not None else float(bm[i]),
                         rrf=float(fused[i])) for i in order]

    def hit(self, i, **extra):
        c = self.chunks[i]
        return {"idx": i, "doc": c["doc"], "source": c["source"], "page": c["page"],
                "section": c["section"], "text": c["text"], **extra}

    def neighbours(self, i):
        """The chunks just before and after chunk i in the same document."""
        out = []
        for j in (i - 1, i + 1):
            if 0 <= j < len(self.chunks) and self.chunks[j]["doc"] == self.chunks[i]["doc"]:
                out.append(self.hit(j, score=0.0))
        return out

    def section(self, h):
        return self.docs[h["doc"]]["sections"][h["section"]]

    def fingerprint(self):
        return hashlib.sha1("|".join(sorted(
            d["meta"].get("sha1", n) for n, d in self.docs.items())).encode()).hexdigest()[:12]


# ---------------------------------------------------------------- building and loading
def doc_files(data_dir=DATA_DIR):
    return sorted(p for p in Path(data_dir).iterdir() if p.suffix.lower() in SUFFIXES)


def index_folder(name, index_dir=INDEX_DIR):
    """indexes/<stem> for PDFs (as before), indexes/<stem>_<ext> for other files."""
    p = Path(name)
    ext = p.suffix.lower()
    return Path(index_dir) / (p.stem if ext == ".pdf" else f"{p.stem}_{ext.lstrip('.')}")


def build_doc(pdf_path, name=None, ocr=True, translate=None, embeddings=True, log=print,
              transcribe=None):
    """Read, chunk and embed one document. Returns (chunks, sections, emb, meta)."""
    import ingest

    chunks, sections, info = ingest.build(pdf_path, ocr=ocr, translate=translate, log=log,
                                          transcribe=transcribe)
    if name:
        for c in chunks:
            c["source"] = name
    emb = None
    if embeddings and chunks:
        log(f"embedding {len(chunks)} chunks")
        emb = embed([c["text"] for c in chunks])
    meta = {"version": INDEX_VERSION, "sha1": file_hash(pdf_path), "translated": bool(translate),
            **info}
    return chunks, sections, emb, meta


def save_doc(folder, chunks, sections, emb, meta):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False, indent=1), "utf-8")
    (folder / "sections.json").write_text(json.dumps(sections, ensure_ascii=False, indent=1), "utf-8")
    (folder / "meta.json").write_text(json.dumps(meta, indent=1), "utf-8")
    if emb is not None:
        np.save(folder / "embeddings.npy", emb)
    (folder / "facts.json").unlink(missing_ok=True)       # facts belong to the old version


def load_doc(folder):
    read = lambda f: json.loads((folder / f).read_text("utf-8"))
    emb_file = folder / "embeddings.npy"
    facts_file = folder / "facts.json"
    return (read("chunks.json"), read("sections.json"),
            np.load(emb_file) if emb_file.exists() else None, read("meta.json"),
            read("facts.json") if facts_file.exists() else None)


def is_current(pdf, folder, need_embeddings=True):
    try:
        meta = json.loads((folder / "meta.json").read_text("utf-8"))
    except (OSError, ValueError):
        return False
    if need_embeddings and not (folder / "embeddings.npy").exists():
        return False
    return meta.get("version") == INDEX_VERSION and meta.get("sha1") == file_hash(pdf)


def load_library(data_dir=DATA_DIR, index_dir=INDEX_DIR, build_missing=True, embeddings=True,
                 log=print):
    """Load every document in data/, building or refreshing its index when the file changed."""
    lib = Library()
    for pdf in doc_files(data_dir):
        folder = index_folder(pdf.name, index_dir)
        if not is_current(pdf, folder, embeddings):
            if not build_missing:
                log(f"skipping {pdf.name}: index missing or out of date")
                continue
            log(f"building index for {pdf.name}")
            save_doc(folder, *build_doc(pdf, embeddings=embeddings, log=log))
        chunks, sections, emb, meta, facts = load_doc(folder)
        lib.docs[pdf.name] = {"chunks": chunks, "sections": sections, "emb": emb,
                              "meta": meta, "facts": facts}
    lib._index()
    return lib


if __name__ == "__main__":
    mode = os.environ.get("RAG_MODE", "hybrid")
    lib = load_library()
    print(f"docs: {lib.names()} | {len(lib.chunks)} chunks | mode={mode}")
    while True:
        q = input("\nQuestion (blank to quit): ").strip()
        if not q:
            break
        hits = rerank(q, lib.search(q, 10, mode=mode))
        for rank, c in enumerate(hits[:5], start=1):
            print(f"\n#{rank}  rerank={c['rerank']:.3f}  {c['source']} p.{c['page']}")
            print(c["text"][:250].replace("\n", " "))
