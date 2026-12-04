"""Number ledger: every number we quote must be re-readable from results/*.json.

Each `Entry` says where a number lives (a results file and a function that reads
it), how it is rounded for prose, and the sentences that quote it. A sentence is a
template with one `{}` where the number sits, e.g. "best lever {} / 200". The
checker finds every place a template's words appear in a document and compares the
number written there with the number the results file gives today.

Statuses per (entry, document):
  ok        the template appears and every occurrence carries the right number
  mismatch  the words appear but the number differs (the document is stale or wrong)
  missing   the words do not appear at all (the wording changed: update the ledger)
"""
from __future__ import annotations

import json
import re
import subprocess
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

NUM = r"(-?\d[\d,]*(?:\.\d+)?)"


@dataclass(frozen=True)
class Entry:
    id: str
    source: str                       # path under the repo, e.g. results/tep.json
    read: Callable[[dict], float]     # pulls the number out of the parsed JSON
    fmt: str                          # "int", "pct"/"pct1" (fraction -> %), "0f", "1f", "2f"
    quotes: dict[str, tuple[str, ...]] = field(default_factory=dict)  # doc key -> templates
    note: str = ""


def render(value: float, fmt: str) -> str:
    if fmt == "int":
        if abs(value - round(value)) > 1e-9:
            raise ValueError(f"expected a whole number, got {value}")
        return f"{int(round(value)):,}" if abs(value) >= 10000 else str(int(round(value)))
    if fmt == "pct":
        return f"{value * 100:.0f}"
    if fmt == "pct1":
        return f"{value * 100:.1f}"
    if fmt in ("0f", "1f", "2f"):
        return f"{value:.{fmt[0]}f}"
    raise ValueError(f"unknown format {fmt!r}")


def _norm(text: str) -> str:
    text = text.replace(" ", " ").replace(" ", " ").replace(" ", " ")
    text = text.replace("−", "-").replace("–", "-").replace("**", "")
    return re.sub(r"\s+", " ", text)


def template_regex(template: str) -> re.Pattern:
    if template.count("{}") != 1:
        raise ValueError(f"template needs exactly one {{}}: {template!r}")
    before, after = (re.escape(_norm(p)) for p in template.split("{}"))
    before = before.replace(r"\ ", r"\s*")
    after = after.replace(r"\ ", r"\s*")
    return re.compile(before + NUM + after)


def find_numbers(text: str, template: str) -> list[str]:
    return [m.group(1) for m in template_regex(template).finditer(_norm(text))]


def read_text(path: Path) -> str:
    """Plain text of .md/.txt/.py, .pptx (slide text + notes) or .pdf (pdftotext)."""
    suf = path.suffix.lower()
    if suf == ".pptx":
        parts = []
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist()
                     if re.match(r"ppt/(slides/slide|notesSlides/notesSlide)\d+\.xml$", n)]
            for n in sorted(names, key=lambda s: (s.split("/")[1], int(re.findall(r"\d+", s)[-1]))):
                xml = z.read(n).decode("utf-8", "ignore")
                parts.append(" ".join(re.findall(r"<a:t>([^<]*)</a:t>", xml)))
        import html
        return html.unescape("\n".join(parts))
    if suf == ".pdf":
        out = subprocess.run(["pdftotext", "-layout", str(path), "-"], capture_output=True,
                             text=True, check=True)
        return out.stdout
    return path.read_text(encoding="utf-8", errors="ignore")


def _same(written: str, expected: str) -> bool:
    return written.replace(",", "") == expected.replace(",", "")


def check(entries: list[Entry], root: Path, docs: dict[str, str]) -> list[dict]:
    """docs: key -> text. Entries quoting a key that is not in docs are skipped."""
    rows, cache = [], {}
    for e in entries:
        if e.source not in cache:
            cache[e.source] = json.loads((root / e.source).read_text())
        try:
            expected = render(e.read(cache[e.source]), e.fmt)
            err = None
        except Exception as exc:  # a broken reader is a ledger bug: report it, don't hide it
            expected, err = None, f"{type(exc).__name__}: {exc}"
        for key, templates in e.quotes.items():
            if key not in docs:
                continue
            for tpl in templates:
                row = {"id": e.id, "doc": key, "template": tpl, "source": e.source,
                       "expected": expected}
                if err:
                    rows.append({**row, "status": "error", "written": [], "detail": err})
                    continue
                written = find_numbers(docs[key], tpl)
                if not written:
                    status = "missing"
                elif all(_same(w, expected) for w in written):
                    status = "ok"
                else:
                    status = "mismatch"
                rows.append({**row, "status": status, "written": written})
    return rows


def summarise(rows: list[dict]) -> dict:
    out = {"ok": 0, "mismatch": 0, "missing": 0, "error": 0}
    for r in rows:
        out[r["status"]] += 1
    return out
