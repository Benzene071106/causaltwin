"""Number ledger check: re-read every quoted number from results/*.json.

    python scripts/check_numbers.py                      # README only
    python scripts/check_numbers.py --deck deck.pptx     # also the submission deck (.pptx/.pdf/.md)
    python scripts/check_numbers.py --json out.json      # full table as JSON

Exit code 1 if any quoted number disagrees with its results file (mismatch) or a
ledger reader breaks (error). 'missing' (wording changed) is reported, and fails
only with --strict.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from causaltwin.ledger import check, read_text, summarise  # noqa: E402
from causaltwin.ledger_entries import ENTRIES  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", action="append", default=[], help="deck file(s): .pptx, .pdf, .md")
    ap.add_argument("--json", help="write the full table here")
    ap.add_argument("--strict", action="store_true", help="also fail on 'missing'")
    a = ap.parse_args(argv)

    docs = {"README.md": read_text(ROOT / "README.md")}
    if a.deck:
        docs["deck"] = "\n".join(read_text(Path(p)) for p in a.deck)
    rows = check(ENTRIES, ROOT, docs)
    s = summarise(rows)
    for r in rows:
        if r["status"] != "ok":
            print(f"{r['status'].upper():8} {r['doc']:9} {r['id']:26} expected {r['expected']}, "
                  f"written {r['written'] or '-'} | {r['template']}")
    print(f"ledger: {s['ok']} ok, {s['mismatch']} mismatch, {s['missing']} missing, {s['error']} error "
          f"({len(ENTRIES)} numbers, docs: {', '.join(docs)})")
    if a.json:
        Path(a.json).write_text(json.dumps({"summary": s, "rows": rows}, indent=1, ensure_ascii=False))
    bad = s["mismatch"] + s["error"] + (s["missing"] if a.strict else 0)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
