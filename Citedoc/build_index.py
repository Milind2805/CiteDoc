# build_index.py
# Build the search index for every document in data/ (PDF, Word, TXT, Markdown).
# Only files that changed are rebuilt.
#
#   python build_index.py                # chunk + embed new or changed PDFs into indexes/
#   python build_index.py --force        # rebuild everything
#   python build_index.py --translate    # also add English translations of Hindi pages (Gemini)
#   python build_index.py --handwriting  # read handwritten pages with Gemini (1 call per page)
#   RAG_OFFLINE=1 uses the local model instead of Gemini for --translate and --handwriting
#   python build_index.py --no-embed     # chunks only (for testing without the model)
import argparse

import query

ap = argparse.ArgumentParser()
ap.add_argument("--force", action="store_true")
ap.add_argument("--translate", action="store_true")
ap.add_argument("--handwriting", action="store_true")
ap.add_argument("--no-ocr", action="store_true")
ap.add_argument("--no-embed", action="store_true")
args = ap.parse_args()

import ask
from local_llm import NAME, OFFLINE, check

if OFFLINE and (args.translate or args.handwriting):
    check()

translate = ask.translate_hindi if args.translate else None
transcribe = ask.transcribe_pages if args.handwriting else None

for pdf in query.doc_files():
    folder = query.index_folder(pdf.name)
    if not args.force and query.is_current(pdf, folder, not args.no_embed):
        print(f"{pdf.name}: up to date")
        continue
    chunks, sections, emb, meta = query.build_doc(
        pdf, ocr=not args.no_ocr, translate=translate, embeddings=not args.no_embed,
        transcribe=transcribe)
    query.save_doc(folder, chunks, sections, emb, meta)
    print(f"{pdf.name}: {meta['pages']} pages, {len(sections)} sections, {len(chunks)} chunks, "
          f"OCR pages {meta['ocr_pages']}, read by {NAME} {meta.get('handwritten_pages', [])}")
