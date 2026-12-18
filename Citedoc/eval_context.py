"""
What Gemini would see, without calling Gemini: for each answerable question, build the excerpts
exactly as ask.py does (search, rerank, keep, expand to clauses/neighbours) and check whether
every gold number/keyword is inside them. Query rewriting is skipped (it needs Gemini).

    python eval_context.py                       # settings from ask.py / environment
    RAG_MODE=bm25 RAG_RERANKER=none python eval_context.py
"""
import argparse
import json
from pathlib import Path

import ask
from eval_retrieval import needles, norm
from query import rerank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"])
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    import query
    lib = query.load_library(embeddings=ask.MODE != "bm25")
    items = json.loads(Path("eval.json").read_text(encoding="utf-8"))
    items = [q for q in items if q["answerable"] and q.get("doc") in lib.docs]
    if args.split:
        items = [q for q in items if q.get("split") == args.split]

    full, chars, miss = 0, [], []
    for q in items:
        hits = rerank(q["question"], lib.search(q["question"], ask.TOP_K, [q["doc"]], mode=ask.MODE))
        blocks = ask.context_blocks(lib, hits[:ask.KEEP])
        blob = norm(" ".join(b["text"] for b in blocks))
        ns = needles(q)
        got = [n for n in ns if n in blob]
        chars.append(sum(len(b["text"]) for b in blocks))
        if len(got) == len(ns):
            full += 1
        else:
            miss.append((q["id"], q["type"], f"{len(got)}/{len(ns)}", [ask.label(b) for b in blocks]))
        if args.verbose:
            print(q["id"], f"{len(got)}/{len(ns)}", [ask.label(b) for b in blocks])

    n = len(items)
    print(f"mode={ask.MODE} reranker={query.RERANK_MODEL} top_k={ask.TOP_K} keep={ask.KEEP} "
          f"section_max={ask.SECTION_MAX}")
    print(f"All gold items in the excerpts: {full}/{n} ({full / n:.2f})")
    print(f"Excerpt size: avg {sum(chars) / n:.0f} chars, max {max(chars)}")
    for m in miss:
        print("  missing:", *m)


if __name__ == "__main__":
    main()
