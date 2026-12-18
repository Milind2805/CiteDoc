import html
import os
import tempfile

import streamlit as st

from pathlib import Path

st.set_page_config(page_title="CiteDoc", page_icon="📐")

try:
    css = (Path(__file__).parent / "style.css").read_text("utf-8")
    if os.environ.get("RAG_OFFLINE"):           # no request to Google Fonts in offline mode
        css = "\n".join(l for l in css.splitlines() if not l.startswith("@import"))
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
except OSError:
    pass   # the app works without the stylesheet

try:
    if "GEMINI_API_KEY" in st.secrets:
        os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
except Exception:
    pass

MAX_QUESTIONS = 10   # Gemini calls per browser session, to protect the shared free quota
MAX_UPLOAD_MB = 20
MAX_PAGES = 150
MAX_UPLOADS = 3


@st.cache_resource(show_spinner="Loading the search index (first run can take a few minutes)...")
def base_library():
    import query

    lib = query.load_library()
    query.rerank("warm up", lib.search("warm up", 2, mode="hybrid"))   # load both models once
    return lib


try:
    import ask
    import facts
    import local_llm
    import query

    if ask.OFFLINE:
        local_llm.check()
    base = base_library()
except Exception as e:
    import traceback

    traceback.print_exc()   # full traceback goes to the app logs (Manage app)
    st.error(f"The app could not start: {type(e).__name__}: {str(e)[:200]}")
    st.stop()

OFFLINE, LLM = ask.OFFLINE, local_llm.NAME
if OFFLINE:                 # no shared quota to protect on your own computer
    MAX_QUESTIONS, MAX_UPLOAD_MB, MAX_PAGES, MAX_UPLOADS = None, 100, 500, 20

if "lib" not in st.session_state:
    st.session_state.lib = base.copy()      # uploads are added to this session only
    st.session_state.added = set()
    st.session_state.n_asked = 0
    st.session_state.selected = base.names()
    st.session_state.last = None
lib = st.session_state.lib


def spend():
    if MAX_QUESTIONS and st.session_state.n_asked >= MAX_QUESTIONS:
        st.warning(f"Demo limit of {MAX_QUESTIONS} Gemini calls per session reached. "
                   "Refresh the page to start again.")
        return False
    st.session_state.n_asked += 1
    return True


def add_upload(f, translate, handwriting):
    import pymupdf

    key = (f.name, f.size, handwriting)
    suffix = Path(f.name).suffix.lower()
    if key in st.session_state.added:
        return
    if f.size > MAX_UPLOAD_MB * 1024 * 1024:
        st.sidebar.error(f"{f.name} is larger than {MAX_UPLOAD_MB} MB.")
        return
    if len(st.session_state.added) >= MAX_UPLOADS:
        st.sidebar.error(f"You can add up to {MAX_UPLOADS} documents per session.")
        return
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "upload" + suffix)
        with open(path, "wb") as out:
            out.write(f.getbuffer())
        if suffix == ".pdf":
            try:
                pages = len(pymupdf.open(path))
            except Exception:
                st.sidebar.error(f"{f.name} could not be opened as a PDF.")
                return
            if pages > MAX_PAGES:
                st.sidebar.error(f"{f.name} has {pages} pages; the limit is {MAX_PAGES}.")
                return
        name = f.name
        while name in lib.docs:
            name = name[:-len(suffix)] + " (upload)" + suffix
        with st.sidebar.status(f"Indexing {f.name}...") as status:
            try:
                chunks, sections, emb, meta = query.build_doc(
                    path, name=name, translate=ask.translate_hindi if translate else None,
                    transcribe=ask.transcribe_pages if handwriting else None, log=status.write)
            except Exception as e:
                status.update(label=f"Could not read {f.name}: {str(e)[:120]}", state="error")
                return
            pages = meta["pages"]
            if not chunks:
                status.update(label=f"No text found in {f.name}", state="error")
                return
            if pages > MAX_PAGES:
                status.update(label=f"{f.name} has {pages} pages; the limit is {MAX_PAGES}.",
                              state="error")
                return
            lib.add(name, chunks, sections, emb, meta)
            st.session_state.selected = st.session_state.selected + [name]
            note = f", OCR on {len(meta['ocr_pages'])} pages" if meta["ocr_pages"] else ""
            if meta.get("handwritten_pages"):
                note += f", {len(meta['handwritten_pages'])} handwritten pages read by {LLM}"
            low = meta.get("low_quality_pages", [])
            if low and handwriting:
                why = "; ".join(meta.get("gemini_errors", [])) or "unknown reason"
                st.sidebar.warning(f"{LLM} could not read {len(low)} pages of {name} "
                                   f"(p. {', '.join(map(str, low))}; reason: {why}), so they use "
                                   "rough OCR text and answers from them may be missing. Refresh "
                                   "the page and upload the file again in a minute to retry.")
            elif low:
                st.sidebar.warning(f"{len(low)} pages of {name} look handwritten or unclear, so "
                                   "answers from them may be missing. Tick 'Read handwritten pages' "
                                   "and upload it again.")
            status.update(label=f"Added {name} ({pages} pages{note})", state="complete")
    st.session_state.added.add(key)


with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("Add documents: PDF, Word, TXT or Markdown (this session only)",
                               type=["pdf", "docx", "txt", "md"], accept_multiple_files=True)
    if OFFLINE:
        handwriting = st.checkbox("Read handwritten pages with the local model (slow)")
        translate = st.checkbox("Translate Hindi scanned pages to English (slow)")
        st.success(f"Offline mode: {LLM} runs on this computer. Your documents and questions "
                   "are not sent anywhere.")
    else:
        handwriting = st.checkbox("Read handwritten pages with Gemini (1 call per 3 pages)", value=True)
        translate = st.checkbox("Translate Hindi scanned pages to English (uses Gemini)")
        st.caption("Excerpts of your documents, and handwritten page images, are sent to Google's "
                   "Gemini API (free tier). Don't upload confidential files.")
    for f in uploads or []:
        add_upload(f, translate, handwriting)
    selected = st.multiselect("Search in", lib.names(), key="selected")

    st.header("About")
    st.write(
        "Ask questions about your own documents and get answers that cite the page. Hybrid "
        f"retrieval (BM25 + embeddings), a reranker, and {LLM}. Scanned pages are read with "
        f"OCR (English and Hindi), and handwritten pages by {LLM}. The sample documents are "
        "public government tenders."
    )
    st.write("Evaluated on a hand-written question set; see the README for results and limitations.")
    st.write("Code: github.com/Milind2805/CiteDoc")
    if not OFFLINE:
        st.caption("Free demo: the first load can take a minute, and the Gemini free tier can be busy.")

st.markdown(
    '<div class="sheet-head"><span>DOCUMENT Q&amp;A</span>'
    '<span>CHECK EVERY CITED PAGE</span></div>'
    '<h1 class="sheet-title">CiteDoc</h1>'
    '<p class="sheet-sub">Ask a question about any document and get the answer '
    'with the page it came from.</p>',
    unsafe_allow_html=True,
)

if len(selected) == 1:
    doc = selected[0]
    known = lib.docs[doc].get("facts")
    if known and "facts" not in known:
        known = None                            # made by an older version: extract again
    with st.expander(f"Overview: {doc}", expanded=bool(known)):
        if known:
            if known.get("type"):
                st.markdown(f"**{known['type'].capitalize()}**")
            if known.get("summary"):
                st.write(known["summary"])
            if known["facts"]:
                st.table([{"Fact": f["label"], "Value": f["value"], "Page": f.get("page"),
                           "Check": "⚠️" if f.get("check") else ""} for f in known["facts"]])
        elif st.button(f"Summarise this document (1 {LLM} call)") and spend():
            with st.spinner("Reading the document..."):
                try:
                    lib.docs[doc]["facts"] = facts.extract(lib, doc)
                    st.rerun()
                except Exception as e:
                    st.session_state.n_asked -= 1
                    st.error(f"Could not extract the facts right now: {str(e)[:200]}")

question = st.chat_input("Ask a question about your documents")

if question:
    if not selected:
        st.warning("Choose at least one document in the sidebar.")
        st.stop()
    cached = ask.cache_key(lib, question, selected) in ask.cache()
    if not cached and not spend():
        st.stop()
    with st.spinner("Searching, then answering on this computer (can take a minute or more)..."
                    if OFFLINE else "Searching the documents..."):
        try:
            st.session_state.last = (question, ask.answer(question, docs=selected, lib=lib))
        except Exception as e:  # e.g. Gemini free-tier rate limit or a retired model name
            st.session_state.n_asked -= 1
            st.markdown(f'<div class="q"><span>Q</span>{html.escape(question)}</div>',
                        unsafe_allow_html=True)
            st.error("The local model could not answer. Check that Ollama is running." if OFFLINE else
                     "Could not get an answer right now (the free Gemini quota may be busy). "
                     "Wait about 15 seconds and try again.")
            st.caption(f"Technical detail: {str(e)[:300]}")
            st.stop()

if not st.session_state.last:
    st.markdown(
        '<div class="empty"><b>Nothing asked yet.</b> Add your own document in the sidebar or '
        'use the samples, then type a question below: a fact (<i>what is the deadline?</i>), '
        'an explanation (<i>how is the fee calculated?</i>) or a summary of a section. '
        'Pick one document in the sidebar for the most precise answers.'
        '</div>', unsafe_allow_html=True)

if st.session_state.last:
    question, result = st.session_state.last
    st.markdown(f'<div class="q"><span>Q</span>{html.escape(question)}</div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(result.text)
    for w in result.warnings:
        st.warning(w)
    with st.expander(f"Excerpts given to {LLM} ({len(result.blocks)})"):
        for b in result.blocks:
            st.markdown(f"**{ask.label(b)}** {b.get('title', '')}")
            st.text(b["text"][:1200])
    info = "cached answer" if result.cached else (
        f"{result.llm_calls} {LLM} call{'s' if result.llm_calls != 1 else ''}, {result.seconds}s")
    if getattr(result, "fallback", False):
        info += " · checked again with the stronger model"
    if MAX_QUESTIONS:
        info += f" · Gemini calls used this session: {st.session_state.n_asked}/{MAX_QUESTIONS}"
    st.caption(info)
