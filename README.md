# CiteDoc

Ask questions about any document (PDF, Word, TXT or Markdown) and get answers with page citations. It was built and evaluated on real e-procurement tender PDFs, including scanned Hindi pages, which are a hard test case. It also reads handwritten notes. It uses free tools only: local embeddings, a local reranker, Tesseract OCR and either the Gemini free tier or, in offline mode, a local model through Ollama.

The focus of this project is **evaluation**: I wrote a question set first, then measured how each change to retrieval and prompting moved the answers, instead of judging by a few demo questions.

[Live Demo](https://citedoc-jstuqkjsqbqgxygfuburzy.streamlit.app/)
(https://github.com/userattachments/assets/59b917a9-27a9-4bae-ac16-36d836b1e3f3)



> **Privacy:** in the live demo and by default, search runs locally but the excerpts used to answer each question (and, for handwritten pages, the page images) are sent to Google's Gemini API. On the free tier Google may use this content to improve its products, and human reviewers may read it. Don't upload confidential documents to the demo. For those, run the app on your own computer in [offline model](#offline-mode), where nothing is sent to Gemini.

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

## Offline mode

Answers, overviews, query rewriting, Hindi translation and handwriting are all handled by a model running on your own computer through [Ollama](https://ollama.com), so documents and questions never leave it.

```bash
ollama pull qwen3.5:4b        # once, about 3.4 GB; suggested for 8 GB of RAM
cd Bidsense
python run_offline.py         # checks Ollama, then opens the app
```

- **It is a switch for the whole program** (`RAG_OFFLINE=1`, set by `run_offline.py`), not a checkbox, so a session cannot mix the two. The Gemini client refuses to start while it is on.
- **Only this computer:** it rejects an Ollama address on another machine and Ollama's cloud models, which run on Ollama's servers. The app listens on `localhost` only, with Streamlit's usage statistics and Google Fonts turned off.
- **Internet is needed once**, to download the Ollama model and the embedding and reranking models.
- **Differences from Gemini:** no stronger second model after a doubtful refusal; handwritten pages are read one at a time and are off by default because they are slow on a CPU; answers without a page citation get a warning. The demo's question and upload limits are lifted.
- **Answers are cached as plain text** in `cache/answers.json` on your computer. Delete that folder after working with confidential files.
- **Slow or short of memory?** Try `RAG_LOCAL_MODEL=qwen3.5:2b`, or send less text with `RAG_CONTEXT_MAX=5000`. With 16 GB of RAM, try `qwen3.5:9b`.

To measure what offline mode costs in accuracy, run the same questions through both models. The second script prints a results table and every question whose status changed:

```bash
python eval_answers.py                  # Gemini
RAG_OFFLINE=1 python eval_answers.py    # local model (PowerShell: $env:RAG_OFFLINE="1"; python eval_answers.py)
python compare_answers.py
```

The committed sample indexes contain English translations of the Hindi pages made by Gemini, so this compares the answering step, not translation.

### Offline results

`qwen3.5:4b` through Ollama on a thin laptop (Core i7-1250U, 16 GB RAM, no GPU, plugged in, thinking turned off), against `gemini-3.5-flash-lite` on the same 35 questions and the same indexes:

| Model | Split | OK | CHECK | WRONG | Answers with warnings | Median seconds |
|---|---|---|---|---|---|---|
| Gemini | dev (16) | 11 | 3 | 2 | 0 | 1.9 |
| Gemini | test (19) | 17 | 1 | 1 | 0 | 2.2 |
| qwen3.5:4b | dev (16) | 11 | 3 | 2 | 3 | 65.0 |
| qwen3.5:4b | test (19) | 17 | 2 | 0 | 4 | 53.5 |

Checked by hand, the local model got about 30 of 35 right and Gemini about 31 of 35. The cost is speed: roughly a minute per answer on this CPU, about 30 times slower.

- **Same refusals:** it refused the three unanswerable questions (`q15`, `t11`, `t12`) and, on `q16`, said the pre-bid details are blank in the document.
- **Shared misses:** `q09` and `q11` (and `t03`, where it answered with the Bid Data Sheet instead of the 10% rule) are misses for both models.
- **Extra misses:** `q05` lists only some of the documents for Envelope A. On `n03` it swapped the two amounts (tender form 43,100 and EMD 2,000, where the notice gives 2,000 and 4,310) and cited a file called `report.pdf` that does not exist. The keyword scorer marked `n03` OK because "4310" appears inside "43,100", so the hand check is lower than the automatic one.
- **The page check earned its place:** it flagged `n03` (the invented file name), and `q13`, where the account details are right but cited to p.17 instead of p.16. It also gives some false alarms: the small model often cites as `[p.1]` without the file name, and trailing commas confuse the number check.
- **Slow by design:** one call per answer, as with Gemini (1.11 calls per question), but each call takes about a minute here. A GPU or a smaller context would shrink that.
- **Caveat:** settings were tuned on the dev set with Gemini, and 35 questions is small, so treat this as "close on this set", not a general claim.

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
- **Privacy.** Outside offline mode only search is local; answering (and reading handwriting) uses the Gemini API, which on the free tier may keep and use what is sent.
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
python run_offline.py               # the web app with a local model instead of Gemini
```

Commit the `indexes/` folder after building so the deployed app starts fast; otherwise it builds the index on its first start.

Settings (environment variables, defaults in `ask.py`): `RAG_TOP_K=15`, `RAG_KEEP=10`, `RAG_EXPAND=3`, `RAG_SECTION_MAX=1800`, `RAG_REWRITE_BELOW=0.30`, `RAG_REFUSE_BELOW=0.02`, `RAG_MULTIQ=1`, `RAG_MODE=hybrid`, `RAG_RERANKER=cross-encoder/ms-marco-MiniLM-L-6-v2` (`none` turns it off), `RAG_MODEL=gemini-3.5-flash-lite`, `RAG_FALLBACK_MODEL=gemini-3.5-flash` (`none` turns it off), `RAG_FALLBACK_ABOVE=0.5`, `RAG_TRANSCRIBE_MODEL` (model that reads handwritten pages, defaults to `RAG_MODEL`), `RAG_TRANSCRIBE_BATCH=3` (pages per Gemini call), `RAG_TRANSCRIBE_WORKERS=4` (calls at the same time; lower it if the free tier keeps saying busy). Offline mode: `RAG_OFFLINE=1`, `RAG_LOCAL_MODEL=qwen3.5:4b`, `RAG_OLLAMA_URL=http://127.0.0.1:11434`, `RAG_LOCAL_TIMEOUT=1800` (seconds).

## Stack

Python · PyMuPDF · python-docx · Tesseract OCR · sentence-transformers (bge-small embeddings, MiniLM cross-encoder) · BM25 · Gemini API (free tier) · Ollama (offline mode) · Streamlit

## What I'd do next

- Resolve "see Bid Data Sheet" cross-references explicitly
- A multilingual embedding model for Hindi tenders
