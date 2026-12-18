# facts.py
# Overview card for one document: what kind of document it is, a short summary, and the key
# facts for that kind of document (dates, amounts, names, IDs...). One Gemini call.
#
#   python facts.py                      # every document in data/
#   python facts.py TenderDocument.pdf   # one document
import json
import sys

import ask
import query

# Searches that pull out the parts most documents put their key facts in.
PROBES = [
    "title purpose scope introduction summary abstract",
    "date deadline period duration schedule",
    "amount cost price fee total value rupees",
    "name organisation authority author issued by",
    "reference number ID registration",
    "conclusion result requirements conditions",
]
MAX_FACTS = 8


def extract(lib, doc, per_probe=3, start_chunks=6):
    """Return {"type", "summary", "facts": [{"label", "value", "page", "check"?}]}."""
    chunks = [i for i, c in enumerate(lib.chunks) if c["doc"] == doc]
    picked = chunks[:start_chunks]               # the start of a document says what it is
    for q in PROBES:
        picked += [h["idx"] for h in lib.search(q, per_probe, [doc], mode=ask.MODE)]
    blocks, seen = [], set()
    for i in picked:
        if i in seen:
            continue
        seen.add(i)
        h = lib.hit(i)
        blocks.append({"source": h["source"], "pages": [h["page"]], "text": h["text"]})
    blocks.sort(key=lambda b: b["pages"][0])
    context = "\n\n".join(f"[p.{b['pages'][0]}]\n{b['text']}" for b in blocks)
    prompt = (
        "Below are excerpts from one document. Return a JSON object with:\n"
        '  "type": what kind of document this is, in a few words (e.g. "tender notice", '
        '"research paper", "lecture notes", "rental agreement");\n'
        '  "summary": 2-3 plain sentences on what it is about;\n'
        f'  "facts": up to {MAX_FACTS} of the most useful facts for this kind of document, as '
        '[{"label": "...", "value": "...", "page": N}], with the value copied as written '
        "(keep units and currency) and the page from the [p.N] mark.\n"
        "Use only the excerpts. Leave out anything they do not clearly state.\n\n"
        "EXCERPTS:\n" + context)
    data = json.loads(ask.generate(prompt, as_json=True))
    out = {"type": str(data.get("type") or ""), "summary": str(data.get("summary") or ""),
           "facts": []}
    for item in (data.get("facts") or [])[:MAX_FACTS]:
        if not isinstance(item, dict) or not item.get("value"):
            continue
        fact = {"label": str(item.get("label") or ""), "value": str(item["value"]),
                "page": item.get("page")}
        if ask.check_answer(f"{fact['value']} [{doc} p.{fact['page']}]", blocks):
            fact["check"] = True
        out["facts"].append(fact)
    return out


if __name__ == "__main__":
    lib = query.load_library()
    docs = sys.argv[1:] or lib.names()
    for doc in docs:
        info = extract(lib, doc)
        folder = query.index_folder(doc)
        (folder / "facts.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), "utf-8")
        print(f"\n{doc} ({info['type']}): {info['summary']}")
        for f in info["facts"]:
            print(f"  {f['label']}: {f['value']} (p.{f['page']}){'  <- check' if f.get('check') else ''}")
