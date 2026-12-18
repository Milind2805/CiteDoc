"""
Accuracy cost of offline mode: compare two reports written by eval_answers.py.

    python compare_answers.py                                  # Gemini vs offline, every report found
    python compare_answers.py answers_report_dev.csv answers_report_dev_offline.csv
"""
import csv
import statistics
import sys
from pathlib import Path


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def read_default(suffix):
    """answers_report_all if it exists, otherwise the dev and test reports together."""
    if Path(f"answers_report_all{suffix}.csv").exists():
        return read(f"answers_report_all{suffix}.csv")
    return {**read(f"answers_report_dev{suffix}.csv"), **read(f"answers_report_test{suffix}.csv")}


def main():
    given = len(sys.argv) > 2
    files = sys.argv[1:3] if given else ["Gemini", "offline"]
    try:
        a, b = map(read, files) if given else (read_default(""), read_default("_offline"))
    except OSError as e:
        sys.exit(f"{e}\nRun eval_answers.py without and with RAG_OFFLINE=1 first.")
    ids = [i for i in a if i in b]
    if not ids:
        sys.exit("The two reports have no questions in common.")
    if len(ids) < max(len(a), len(b)):
        print(f"Only the {len(ids)} questions in both reports are compared.\n")

    print("| Model | Split | OK | CHECK | WRONG | With warnings | Median seconds |")
    print("|---|---|---|---|---|---|---|")
    for path, rep in zip(files, (a, b)):
        for split in sorted({a[i]["split"] for i in ids}):
            rows = [rep[i] for i in ids if a[i]["split"] == split]
            n = [sum(r["status"] == s for r in rows) for s in ("OK", "CHECK", "WRONG")]
            print(f"| {rows[0].get('model') or path} | {split} ({len(rows)}) | {n[0]} | {n[1]} | {n[2]} | "
                  f"{sum(bool(r['warnings']) for r in rows)} | "
                  f"{statistics.median(float(r['seconds']) for r in rows):.1f} |")

    changed = [i for i in ids if a[i]["status"] != b[i]["status"]]
    print(f"\n{len(changed)} questions changed status (read these answers yourself):")
    for i in changed:
        print(f"\n{i} {a[i]['status']} -> {b[i]['status']}: {a[i]['question']}")
        print("   gold:   ", a[i]["gold_answer"][:200])
        print("   first:  ", " ".join(a[i]["answer"].split())[:200])
        print("   second: ", " ".join(b[i]["answer"].split())[:200])


if __name__ == "__main__":
    main()
