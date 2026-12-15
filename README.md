# CiteDoc

Ask questions about any document (PDF, Word, TXT or Markdown) and get answers with page citations. It was built and evaluated on real e-procurement tender PDFs, including scanned Hindi pages, which are a hard test case. It also reads handwritten notes. It uses free tools only: local embeddings, a local reranker, Tesseract OCR and the Gemini free tier.

The focus of this project is **evaluation**: I wrote a question set first, then measured how each change to retrieval and prompting moved the answers, instead of judging by a few demo questions.

[Live Demo](https://citedoc-ueraak2g4ap6u7fgt2bbht.streamlit.app/)

> **Privacy:** search runs locally, but the excerpts used to answer each question (and, for handwritten pages, the page images) are sent to Google's Gemini API. On the free tier Google may use this content to improve its products, and human reviewers may read it. Don't upload confidential documents to the demo. A fully offline mode is planned (see *What I'd do next*).

## How it works

1. **Ingest** (`ingest.py`): PDFs are read page by page with PyMuPDF. Word files are read with python-docx, keeping Word's own page breaks when the file has them; TXT and Markdown files (and Word files without page breaks) are split into pages of about 3,000 characters. Word and Markdown headings start new sections. Pages with almost no text are OCR'd with Tesseract (English + Hindi), after turning sideways scans upright. Handwritten pages are sent to Gemini to be transcribed instead (3 pages per call, at most 40 pages per document). To decide which pages those are, a quick low-resolution OCR pass measures Tesseract's average word confidence: handwriting scores about 30 to 45, a typed scan 75 to 85, and the cut-off is 60. These pages skip the slow full-resolution OCR. If the first 3 scanned pages all look handwritten, the rest of the document is assumed to be notes and is not checked page by page. Up to 4 calls run at once, waiting and retrying when the free tier is busy; if Gemini's reply cannot be split back into pages, those pages are sent one by one. Pages that still fail get a second try one at a time after a 20-second pause; anything left uses the OCR text, and the app shows which pages and why (for example the daily quota). Every upload message is also printed to the server log. Sending 3 pages per call matters because the free tier limits calls per minute: a 33-page set of handwritten notes needs 11 calls instead of 33. With one page per call it took about 2 minutes on the deployed app and 3 pages fell back to OCR when the limit was hit. Running headers and footers are removed and the document is split into sections at headings like `9.`, `C. Preparation of Bid`, `Annexure K` or `## Results`.
2. **Index** (`build_index.py`): ~500-character search chunks cut from each page's text, plus table chunks where every value keeps its column header. Each chunk remembers its clause. Embeddings with `BAAI/bge-small-en-v1.5`, stored per document in `indexes/<name>/` (JSON + `.npy`; non-PDF files get `indexes/<name>_<ext>/`). Only files that changed are rebuilt.
3. **Retrieve** (`query.py`): hybrid search (BM25 with light stemming, so "opened" matches "Opening Date", + embeddings, reciprocal rank fusion) over all PDFs or the ones you pick, top 15, then a cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) orders them.
4. **Rewrite only when unsure** (`ask.py`): if the best reranker score is low, Gemini rewrites the question into the wording a document would use and the extra results are merged. Confident questions skip this call.
5. **Refuse early:** if nothing scores above the refusal threshold, the answer is "I can't find this in the document." without calling Gemini. Scanned (OCR) and Hindi documents skip this check, because the reranker's scores are unreliable on them; Gemini decides instead.
6. **Context:** the best 10 chunks are sent; the top 3 are widened to their whole clause (when the clause is short) or to the chunks before and after, across page breaks. Very short clauses (table cells cut into pieces) get the neighbouring chunks as well, because the value is often in the next chunk. `[p.N]` marks inside an excerpt show where pages change.
7. **Answer:** Gemini (`gemini-3.5-flash-lite`) answers only from the excerpts and cites file and page.
   - **Second opinion on doubtful refusals:** if the fast model says it can't find the answer although search was confident (reranker score 0.5 or more, or a Hindi page), the stronger `gemini-3.5-flash` is asked once. If its free quota is used up, the first answer is kept. In the evaluation it turned one wrong refusal into the right answer (the scanned estimate, `e03`); on unanswerable questions it only confirms the refusal, at the cost of one extra call. `RAG_FALLBACK_MODEL=none` turns it off.
8. **Check:** every cited page must be one that was sent, and every number in the answer must appear in the excerpts; otherwise the app shows a warning.
9. **Cache:** repeated questions are answered from `cache/answers.json` without a Gemini call.

### Overview card

`facts.py` makes an overview of one document with a single Gemini call: what kind of document it is, a 2-3 sentence summary, and up to 8 key facts chosen for that kind of document (for a tender: EMD, deadlines, amounts; for a paper: dataset, method, main result), each with its page. Values whose numbers are not in the text are flagged. The app shows it when one document is selected.

### Your own documents

In the app, upload up to 3 documents (PDF, Word, TXT or Markdown; 20 MB and 150 pages each). They are indexed in your session only (OCR included) and can be searched alone or together with the built-in samples. "Read handwritten pages with Gemini" is on by default (roughly 1 call per 3 handwritten pages) and only affects pages that OCR cannot read. Tick "Translate Hindi scanned pages" to add an English translation of Hindi pages (one Gemini call per page), which makes them searchable with English questions.

To add a document permanently, put it in `Bidsense/data/` and run `python build_index.py`.

## Evaluation

`eval.json` has 35 questions in two splits:

- **dev (16):** the original questions on `TenderDocument.pdf`. All settings were tuned on these.
- **test (19):** written as a held-out set (but see below: it was later looked at while tuning): 12 more on `TenderDocument.pdf` (2 unanswerable), 4 on the tender notice, 3 on the scanned Hindi technical sanction (`esima12.pdf`).

Answers are auto-scored against gold numbers/keywords (`eval_answers.py`); anything the scorer cannot decide is marked CHECK. The script also logs Gemini calls, seconds and warnings per question.

Results of the first version (dev set):

| Configuration | OK | CHECK | WRONG |
|---|---|---|---|
| Hybrid search, top-5 | 8 | 3 | 5 |
| top-10 | 10 | 5 | 1 |
| top-10 + neighbouring chunks | 12 | 3 | 1 |
| top-10 + neighbours + query rewriting | **13** | 3 | **0** |

That version made 2 Gemini calls for every question (rewrite + answer).

What each change fixed:
- **Table-aware chunking:** numbers in tables keep their column labels instead of floating free of them
- **More chunks and neighbours:** answers that sit across a chunk boundary
- **Query rewriting:** questions phrased differently from the tender's wording

Current version (35 questions on one tender file, a notice and a scanned estimate; keyword scoring, so a correct answer worded differently can show as CHECK or WRONG):

| Split | OK | CHECK | WRONG | Gemini calls / question | Median seconds |
|---|---|---|---|---|---|
| dev (16) | 11 | 3 | 2 | 1.12 | 1.9 |
| test (19) | 17 | 1 | 1 | 1.32 | 2.2 |

How to read this:

- Checked by hand, dev is about 13/16: `q05` and `q08` are correct answers that miss one scoring keyword. Real misses are `q06` (partly right), `q09` (gives "see the Bid Data Sheet" instead of the office) and `q11` (refuses although the answer is in the document).
- On test, `t02` is correct but the scorer wanted the phrase "for building works", so by hand it is 18/19. The real miss is `t03` (the clause about bids more than 10% below the estimate is not found).
- Both splits were looked at while tuning, so they are not clean held-out tests. Treat them as regression checks, not as accuracy on new documents.
- Times are medians. The free Gemini tier sometimes retries for minutes when it is overloaded (the slowest question took about 7 minutes), which would distort an average.
- The stronger-model fallback answered `e03` in this run. It did not rescue `q11`: that question used one extra call and still ended in a refusal.

### Evaluation tools

```bash
python eval_retrieval.py --rerank            # retrieval only, no Gemini: page and evidence hit rates
python eval_context.py                       # is the answer inside the excerpts Gemini would get?
python eval_answers.py --split dev           # full answers, scored
python eval_answers.py --split test
```

`eval_retrieval.py --modes hybrid --rerank` also prints the top reranker scores of answerable vs unanswerable questions, which is how to set `RAG_REFUSE_BELOW` and `RAG_REWRITE_BELOW`. The defaults (0.02 and 0.30) are starting points, not yet calibrated.

## Limitations (read before trusting the numbers)

- **Small question set.** 35 questions is still small; the dev score is optimistic because settings were picked on it.
- **Hindi.** The embedding model and reranker are English-only, so English questions cannot find Hindi text. Build the index with `python build_index.py --translate --force` (one Gemini call per Hindi page) so each Hindi page also carries an English translation; without it, Hindi pages rank poorly and the early refusal check is skipped for them. Translations are machine-made: check amounts against the cited page. OCR on handwritten or blurry pages is mostly noise unless they are read by Gemini (see below).
- **Privacy.** Only search is local; answering (and reading handwriting) uses the Gemini API, which on the free tier may keep and use what is sent.
- **Handwriting.** Gemini's transcription of handwritten notes is usually readable but can misread words, numbers or diagrams, and anything it cannot read is marked `[?]`. Always check the cited page. Clear printed or typed documents give better answers than photos of notes.
- **Legacy Hindi fonts.** `Tendernotice_1.pdf` is typed in a Kruti Dev-style font, so its text layer extracts as Latin gibberish. The indexer detects such pages and reads them with OCR instead. It also states that rates are valid for 120 days from opening, while `TenderDocument.pdf` says 180 days.
- **Cross-references.** Tenders often say "as specified in the Bid Data Sheet", so the answer lives on a different page from the clause that asks the question.
- **Conflicting values.** The tender states two different EMD amounts on different pages (p.4 and p.16); the system should show both with citations, not pick one.
- **Auto-scoring** is keyword-based, so CHECK rows were read by hand.

## Run it

```bash
cd Bidsense
pip install -r requirements.txt     # also install Tesseract for OCR (packages.txt on Linux)
python build_index.py               # index every document in data/ (first run downloads the models)
python build_index.py --translate --force   # same, plus English translations of Hindi pages (needs GEMINI_API_KEY)
python build_index.py --handwriting --force # read handwritten or unreadable scanned pages with Gemini (needs GEMINI_API_KEY)
export GEMINI_API_KEY=...           # PowerShell: $env:GEMINI_API_KEY="..."
python facts.py                     # optional: overview of each document
python ask.py                       # ask questions in the terminal
streamlit run app.py                # the web app
```

Commit the `indexes/` folder after building so the deployed app starts fast; otherwise it builds the index on its first start.

Settings (environment variables, defaults in `ask.py`): `RAG_TOP_K=15`, `RAG_KEEP=10`, `RAG_EXPAND=3`, `RAG_SECTION_MAX=1800`, `RAG_REWRITE_BELOW=0.30`, `RAG_REFUSE_BELOW=0.02`, `RAG_MULTIQ=1`, `RAG_MODE=hybrid`, `RAG_RERANKER=cross-encoder/ms-marco-MiniLM-L-6-v2` (`none` turns it off), `RAG_MODEL=gemini-3.5-flash-lite`, `RAG_FALLBACK_MODEL=gemini-3.5-flash` (`none` turns it off), `RAG_FALLBACK_ABOVE=0.5`, `RAG_TRANSCRIBE_MODEL` (model that reads handwritten pages, defaults to `RAG_MODEL`), `RAG_TRANSCRIBE_BATCH=3` (pages per Gemini call), `RAG_TRANSCRIBE_WORKERS=4` (calls at the same time; lower it if the free tier keeps saying busy).

## Stack

Python · PyMuPDF · python-docx · Tesseract OCR · sentence-transformers (bge-small embeddings, MiniLM cross-encoder) · BM25 · Gemini API (free tier) · Streamlit

## What I'd do next

- An offline mode: answer with a local model through Ollama, so no document leaves the computer, and measure the accuracy cost on the same question set
- Resolve "see Bid Data Sheet" cross-references explicitly
- A multilingual embedding model for Hindi tenders
