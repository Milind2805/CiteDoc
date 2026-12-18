"""
End-to-end check: run every question in eval.json through ask.answer() and score the answers.

    python eval_answers.py                 # every question
    python eval_answers.py --split test    # only the held-out questions
    python eval_answers.py --sleep 8       # wait longer between calls if Gemini rate-limits you

Automatic status per question:
    OK     answerable: every gold number/keyword appears in the answer; unanswerable: it refused
    CHECK  only some gold items appear (or none are defined), or an unanswerable question got an
           answer saying the details are missing: read the answer yourself
    WRONG  refused an answerable question, answered an unanswerable one, no gold item found,
           or the answer contains a number known to be wrong (BAD_NUMBERS below)
The automatic check is approximate. Read the CHECK rows, and skim the OK rows too.
Also logs Gemini calls, seconds and citation/number warnings per question.
Writes answers_report_<split>.csv (answers_report_all.csv without --split). With RAG_OFFLINE=1 the
local model answers and the file ends in _offline.csv; compare_answers.py puts the two side by side.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import ask
import local_llm
from eval_retrieval import needles, norm

BAD_NUMBERS = {"q04": ["2000"]}      # q04: Rs. 2000 is the bid document fee, not the EMD
REFUSAL = norm("I can't find this in the document")
# phrases that mean "the document does not give this" without using the exact refusal sentence
SOFT_NEGATIVE = [norm(p) for p in (
    "not explicitly", "not specified", "not mentioned", "not provided", "not available",
    "not stated", "not filled", "does not contain", "do not contain", "would be mentioned",
    "left blank", "is blank", "are blank",
)]


def call(q, doc, tries=3, wait=15):
    for attempt in range(tries):
        try:
            return ask.answer(q, docs=[doc] if doc else None, use_cache=False)
        except Exception as e:                      # rate limit or network error
            print(f"   (error: {str(e)[:80]}; retrying in {wait}s)")
            time.sleep(wait)
    return ask.Answer("ERROR: no answer", [])


def save(report, rows):
    with open(report, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sleep", type=float, default=0.0 if ask.OFFLINE else 5.0,
                    help="seconds between questions")
    ap.add_argument("--split", choices=["dev", "test"])
    args = ap.parse_args()

    if ask.OFFLINE:
        local_llm.check()
    lib = ask.default_library()
    items = json.loads(Path("eval.json").read_text(encoding="utf-8"))
    items = [q for q in items if q.get("doc") in lib.docs]
    if args.split:
        items = [q for q in items if q.get("split") == args.split]
    rows = []
    report = f"answers_report_{args.split or 'all'}{'_offline' if ask.OFFLINE else ''}.csv"
    print(f"model={ask.MODEL} docs={lib.names()} mode={ask.MODE} top_k={ask.TOP_K} keep={ask.KEEP} "
          f"reranker={ask.query.RERANK_MODEL} rewrite_below={ask.REWRITE_BELOW}\n")

    for q in items:
        res = call(q["question"], q.get("doc"))
        text = res.text
        a = norm(text)
        refused = a.startswith(REFUSAL)
        ns = needles(q)
        found = sum(1 for n in ns if n in a)
        bad = [b for b in BAD_NUMBERS.get(q["id"], []) if norm(b) in a]

        if not q["answerable"]:
            if refused:
                status = "OK"
            elif any(p in a for p in SOFT_NEGATIVE):
                status = "CHECK"          # says the details are missing: read it, usually acceptable
            else:
                status = "WRONG"
        elif refused or text.startswith("ERROR") or bad:
            status = "WRONG"
        elif ns and found == len(ns):
            status = "OK"
        elif ns and found == 0:
            status = "WRONG"
        else:
            status = "CHECK"

        pages = sorted({p for b in res.blocks for p in b["pages"]} or {h["page"] for h in res.hits})
        print(f"{q['id']} {status:<5} found {found}/{len(ns)} calls={res.llm_calls} "
              f"{res.seconds}s pages={pages}")
        print("    " + text.replace("\n", " ")[:160])
        for w in res.warnings:
            print("    warning: " + w[:150])
        rows.append({
            "id": q["id"], "model": ask.MODEL, "split": q.get("split", ""), "doc": q.get("doc"), "status": status,
            "question": q["question"], "needles_found": f"{found}/{len(ns)}", "answer": text,
            "gold_answer": q.get("gold_answer"), "retrieved_pages": pages,
            "llm_calls": res.llm_calls, "seconds": res.seconds, "rewrote": res.rewrote, "fallback": res.fallback,
            "confidence": round(res.confidence, 3), "warnings": " | ".join(res.warnings),
        })
        save(report, rows)                # after every question: a local run can take an hour
        time.sleep(args.sleep)

    for split in sorted({r["split"] for r in rows}):
        part = [r for r in rows if r["split"] == split]
        c = {s: sum(r["status"] == s for r in part) for s in ("OK", "CHECK", "WRONG")}
        print(f"\n[{split or 'all'}] OK {c['OK']}/{len(part)} | CHECK {c['CHECK']}/{len(part)} | "
              f"WRONG {c['WRONG']}/{len(part)}")
    calls = sum(r["llm_calls"] for r in rows)
    secs = sum(r["seconds"] for r in rows)
    print(f"\n{local_llm.NAME} calls: {calls} for {len(rows)} questions ({calls / len(rows):.2f} per question), "
          f"avg {secs / len(rows):.1f}s per question, "
          f"{sum(bool(r['warnings']) for r in rows)} answers with warnings")
    print(f"Saved {report} (open it in Excel to read the full answers).")


if __name__ == "__main__":
    main()
