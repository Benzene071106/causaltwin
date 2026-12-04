import json
import zipfile
from pathlib import Path

import pytest

from causaltwin.ledger import Entry, check, find_numbers, read_text, render, summarise
from causaltwin.ledger_entries import ENTRIES

ROOT = Path(__file__).resolve().parents[1]


def test_render_formats():
    assert render(200, "int") == "200"
    assert render(12000, "int") == "12,000"
    assert render(0.4880, "pct") == "49"
    assert render(0.1885, "pct1") == "18.9"
    assert render(45.94, "0f") == "46"
    assert render(4.94, "1f") == "4.9"
    assert render(0.2887, "2f") == "0.29"
    with pytest.raises(ValueError):
        render(3.5, "int")
    with pytest.raises(ValueError):
        render(1, "bogus")


def test_template_tolerates_spacing_bold_and_unicode_minus():
    text = "caught **99 /  100** plant changes; cut −10% load"
    assert find_numbers(text, "caught {} / 100 plant") == ["99"]
    assert find_numbers(text, "cut {}% load") == ["-10"]


def test_template_needs_exactly_one_slot():
    with pytest.raises(ValueError):
        find_numbers("x", "no slot")
    with pytest.raises(ValueError):
        find_numbers("x", "{} and {}")


def _entries(tmp_path, value):
    (tmp_path / "r.json").write_text(json.dumps({"a": {"b": value}}))
    return [Entry("e1", "r.json", lambda d: d["a"]["b"], "int", {"doc": ("best lever {} / 200",)})]


def test_check_ok_mismatch_missing_and_skips_absent_docs(tmp_path):
    ents = _entries(tmp_path, 200)
    ok = check(ents, tmp_path, {"doc": "We got best lever 200 / 200 twice: best lever 200/200."})
    assert [r["status"] for r in ok] == ["ok"] and ok[0]["written"] == ["200", "200"]
    bad = check(ents, tmp_path, {"doc": "best lever 200 / 200 here, but best lever 196 / 200 there"})
    assert bad[0]["status"] == "mismatch"
    gone = check(ents, tmp_path, {"doc": "the wording changed"})
    assert gone[0]["status"] == "missing"
    assert check(ents, tmp_path, {"other": "best lever 1 / 200"}) == []
    assert summarise(ok + bad + gone) == {"ok": 1, "mismatch": 1, "missing": 1, "error": 0}


def test_broken_reader_is_reported_not_hidden(tmp_path):
    (tmp_path / "r.json").write_text("{}")
    ents = [Entry("e", "r.json", lambda d: d["nope"], "int", {"doc": ("x {} y",)})]
    rows = check(ents, tmp_path, {"doc": "x 1 y"})
    assert rows[0]["status"] == "error" and "KeyError" in rows[0]["detail"]


def test_reads_pptx_slides_and_notes(tmp_path):
    p = tmp_path / "d.pptx"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("ppt/slides/slide2.xml", "<a:t>second &amp; 7 / 12</a:t>")
        z.writestr("ppt/slides/slide1.xml", "<a:t>first</a:t><a:t>99 / 100</a:t>")
        z.writestr("ppt/notesSlides/notesSlide1.xml", "<a:t>note 48%</a:t>")
    t = read_text(p)
    assert t.index("first") < t.index("second") and "second & 7 / 12" in t and "note 48%" in t


def test_ledger_ids_unique_sources_exist_and_every_number_is_quoted():
    ids = [e.id for e in ENTRIES]
    assert len(ids) == len(set(ids))
    for e in ENTRIES:
        assert (ROOT / e.source).exists(), e.source
        assert any(e.quotes.get(k) for k in e.quotes), f"{e.id} is never quoted"


def test_readme_numbers_match_results_files():
    """Integration: every README number in the ledger is present and right."""
    rows = check(ENTRIES, ROOT, {"README.md": read_text(ROOT / "README.md")})
    bad = [r for r in rows if r["status"] != "ok"]
    assert not bad, bad[:5]
    assert len(rows) >= 40


def test_cli_exit_codes(tmp_path):
    import subprocess
    import sys
    ok = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_numbers.py")],
                        capture_output=True, text=True)
    assert ok.returncode == 0, ok.stdout + ok.stderr
    deck = tmp_path / "deck.md"
    deck.write_text("Half-size changes: only 36 of 100 caught.")  # wrong on purpose (real: 37)
    out = tmp_path / "o.json"
    bad = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_numbers.py"),
                          "--deck", str(deck), "--json", str(out)], capture_output=True, text=True)
    assert bad.returncode == 1 and "MISMATCH" in bad.stdout
    rows = json.loads(out.read_text())["rows"]
    assert any(r["id"] == "alarm_half" and r["status"] == "mismatch" and r["written"] == ["36"] for r in rows)
