"""Reusable page building blocks so every page shares one layout language.

Everything here only *presents* numbers the caller passes in; no component computes
or invents data. HTML text is escaped; only **bold** is allowed in prose.
"""
from __future__ import annotations

import html
import json
import math
import re
import threading
from pathlib import Path

import streamlit as st

from ctui import theme
from causaltwin.viz import NEG_COLOR, POS_COLOR, ROLE_COLOR

_BOLD = re.compile(r"\*\*(.+?)\*\*")
SECTIONS = Path(__file__).resolve().parents[1] / "views" / "sections"
# Streamlit runs every browser session in its own thread, so "am I inside a section" must be
# per thread. (A module global let one visitor's page change another visitor's header.)
_local = threading.local()


def _is_embedded() -> bool:
    return getattr(_local, "embedded", False)


def run_section(name: str):
    """Render views/sections/<name>.py inside the current page (e.g. inside a tab). Its page
    header shrinks to an intro line, because the page already has a title.

    Runs the file with exec in a fresh namespace, not runpy.run_path: runpy registers the code
    as sys.modules['__section__'] and deletes that entry afterwards, a shared global that
    concurrent visitors (one thread each) should not touch."""
    path = SECTIONS / f"{name}.py"
    code = compile(path.read_text(encoding="utf-8"), str(path), "exec")
    prev = _is_embedded()
    _local.embedded = True
    try:
        exec(code, {"__name__": "__section__", "__file__": str(path)})  # noqa: S102 - our own file
    finally:
        _local.embedded = prev


def _md(text: str) -> str:
    """Escape text for HTML, then allow **bold** only."""
    return _BOLD.sub(r"<b>\1</b>", html.escape(str(text)))


def _html(s: str):
    st.markdown(s, unsafe_allow_html=True)


# ================================================================ text blocks
def badge(text: str, tone: str = "", live: bool = False) -> str:
    dot = {"good": theme.GOOD, "bad": theme.BAD, "warn": theme.WARN, "accent": theme.ACCENT_SOFT}.get(tone)
    d = f"<span class='dot' style='background:{dot}'></span>" if dot else ""
    return f"<span class='ct-badge {tone}{' live' if live else ''}'>{d}{html.escape(text)}</span>"


def page_header(eyebrow: str, title: str, subtitle: str, badges: list[tuple[str, str]] | None = None):
    b = "".join(badge(t, tone) for t, tone in (badges or []))
    if _is_embedded():
        _html(f"<div class='ct-intro'><div class='ct-sub'>{_md(subtitle)}</div>"
              f"<div class='ct-badges'>{b}</div></div>")
        return
    _html(f"<div class='ct-header'><div class='ct-header-row'><div>"
          f"<div class='ct-eyebrow'>{html.escape(eyebrow)}</div>"
          f"<div class='ct-title'>{html.escape(title)}</div></div>"
          f"<div class='ct-badges'>{b}</div></div>"
          f"<div class='ct-sub'>{_md(subtitle)}</div></div>")


def section(title: str, desc: str | None = None, step: int | None = None):
    d = f"<div class='ct-desc'>{_md(desc)}</div>" if desc else ""
    n = f"<span class='ct-step'>{step:02d}</span>" if step else ""
    _html(f"<div class='ct-section'><div class='ct-h'>{n}{html.escape(title)}</div>{d}</div>")


def stat(label: str, value: str, foot: str = "", unit: str = "", tone: str = "", spark: str = ""):
    """A KPI tile. `spark` is an SVG string from sparkline(); `tone` adds a status edge and colours the value."""
    color = {"good": theme.GOOD, "bad": theme.BAD, "warn": theme.WARN}.get(tone)
    style = f" style='color:{color}'" if color else ""
    u = f" <small>{html.escape(unit)}</small>" if unit else ""
    f = f"<div class='foot'>{_md(foot)}</div>" if foot else ""
    s = f"<div class='spark'>{spark}</div>" if spark else ""
    _html(f"<div class='ct-stat {tone}'><div class='lbl'>{html.escape(label)}</div>"
          f"<div class='val'{style}>{html.escape(value)}{u}</div>{f}{s}</div>")


def callout(kicker: str, headline: str, body: str = "", tone: str = ""):
    _html(f"<div class='ct-callout {tone}'><div class='k'>{html.escape(kicker)}</div>"
          f"<div class='h'>{html.escape(headline)}</div>"
          + (f"<div class='b'>{_md(body)}</div>" if body else "") + "</div>")


def ledger(rows: list[tuple[str, str, str, str]]):
    """rows: (tone, title, detail, value). Tone picks the status icon."""
    icon = {"good": ("✓", theme.GOOD), "bad": ("✕", theme.BAD), "warn": ("!", theme.WARN),
            "": ("•", theme.ACCENT_SOFT)}
    out = []
    for tone, t, d, v in rows:
        ch, c = icon.get(tone, icon[""])
        out.append(f"<div class='row'><div class='ic' style='color:{c}'>{ch}</div>"
                   f"<div><div class='t'>{_md(t)}</div>"
                   + (f"<div class='d'>{_md(d)}</div>" if d else "") + "</div>"
                   f"<div class='v'>{html.escape(v)}</div></div>")
    _html(f"<div class='ct-ledger'>{''.join(out)}</div>")


def details(label: str = "Details"):
    """A collapsed toggle for method terms and long explanations, so the page itself stays short."""
    return st.expander(label, icon=":material/info:", expanded=False)


def big_number(label: str, value: str, unit: str, rows: list[tuple[str, str]], color: str,
               right: str = ""):
    """One headline number in large type, with a few short facts under it."""
    card(label, f"<div class='ct-big'><div class='n' style='color:{color}'>{html.escape(value)}"
                f"<small>{html.escape(unit)}</small></div><div class='lines'>{kv(rows)}</div></div>", right)


def empty(text: str):
    _html(f"<div class='ct-empty'>{_md(text)}</div>")


def card(title: str, body_html: str, right: str = ""):
    """A surface with a small header. body_html must already be safe HTML (built by this module)."""
    _html(f"<div class='ct-card'><div class='ct-card-h'><span>{html.escape(title)}</span>"
          f"<span>{right}</span></div>{body_html}</div>")


def chart(fig, height: int | None = None, legend_bottom: bool = False, key: str | None = None):
    theme.style_fig(fig, height=height, legend_bottom=legend_bottom)
    st.plotly_chart(fig, width="stretch", theme=None, key=key,
                    config={"displayModeBar": False, "responsive": True})


def graph_legend():
    roles = "".join(f"<span><i style='background:{c}'></i>{r}</span>" for r, c in ROLE_COLOR.items())
    _html(f"<div class='ct-legend'>{roles}"
          f"<span><em style='color:{POS_COLOR}'>→</em> increases</span>"
          f"<span><em style='color:{NEG_COLOR}'>→</em> decreases</span>"
          f"<span>thicker arrow = more confident</span></div>")


def footer():
    _html("<div class='ct-footer'>CausalTwin · SNH’26 AI track · Data: our own simulator (labelled "
          "as simulated everywhere), the AI4I 2020 Predictive Maintenance Dataset (UCI, CC BY 4.0) and "
          "the Tennessee Eastman Process benchmark (Braatz group data). Every number in this app is "
          "read from <code>results/</code> or computed live by the twin; the scripts in the "
          "repository regenerate them.</div>")


# ================================================================ small SVG marks
def sparkline(values, color: str = theme.ACCENT, w: int = 220, h: int = 36, fill: bool = True,
              marks: list[int] | None = None) -> str:
    """Inline SVG sparkline of real values. `marks` are indices to tick (e.g. failures)."""
    vals = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    if len(vals) < 2:
        return ""
    lo, hi = min(vals), max(vals)
    rng = (hi - lo) or 1.0
    n = len(vals)
    pts = [(i * w / (n - 1), h - 3 - (v - lo) / rng * (h - 6)) for i, v in enumerate(vals)]
    d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    area = (f"<path d='{d} L{w},{h} L0,{h} Z' fill='{theme.rgba(color, 0.14)}' stroke='none'/>"
            if fill else "")
    ticks = "".join(f"<line x1='{i * w / (n - 1):.1f}' x2='{i * w / (n - 1):.1f}' y1='{h - 4}' y2='{h}' "
                    f"stroke='{theme.BAD}' stroke-width='1.2'/>" for i in (marks or []))
    return (f"<svg viewBox='0 0 {w} {h}' width='100%' height='{h}' preserveAspectRatio='none' "
            f"aria-hidden='true'>{area}<path d='{d}' fill='none' stroke='{color}' stroke-width='1.6' "
            f"vector-effect='non-scaling-stroke' stroke-linejoin='round'/>{ticks}</svg>")


def gauge(frac: float, center: str, sub: str, color: str, size: int = 132) -> str:
    """Ring gauge (270° arc) filled to `frac` in [0, 1]."""
    frac = max(0.0, min(1.0, float(frac)))
    r, cx = size / 2 - 10, size / 2
    circ = 2 * math.pi * r
    arc = 0.75 * circ
    return (f"<svg width='{size}' height='{size}' viewBox='0 0 {size} {size}' role='img' "
            f"aria-label='{html.escape(center)} {html.escape(sub)}'>"
            f"<g transform='rotate(135 {cx} {cx})'>"
            f"<circle cx='{cx}' cy='{cx}' r='{r}' fill='none' stroke='{theme.RAISED}' stroke-width='9' "
            f"stroke-dasharray='{arc:.1f} {circ:.1f}' stroke-linecap='round'/>"
            f"<circle class='arc' style='--len:{arc * frac:.1f}' cx='{cx}' cy='{cx}' r='{r}' fill='none' "
            f"stroke='{color}' stroke-width='9' stroke-dasharray='{arc * frac:.1f} {circ:.1f}' "
            f"stroke-linecap='round'/></g>"
            f"<text x='50%' y='49%' text-anchor='middle' fill='{theme.TEXT}' font-family='{theme.MONO}' "
            f"font-size='{size * 0.2:.0f}' font-weight='500' letter-spacing='-1'>{html.escape(center)}</text>"
            f"<text x='50%' y='64%' text-anchor='middle' fill='{theme.TEXT_FAINT}' font-family='{theme.FONT}' "
            f"font-size='11'>{html.escape(sub)}</text></svg>")


def kv(rows: list[tuple[str, str]]) -> str:
    return "".join(f"<div class='ct-kv'><span>{_md(k)}</span><b>{html.escape(v)}</b></div>" for k, v in rows)


def health(frac: float, center: str, sub: str, color: str, rows: list[tuple[str, str]], title: str,
           right: str = ""):
    card(title, f"<div class='ct-health'>{gauge(frac, center, sub, color)}"
                f"<div class='lines'>{kv(rows)}</div></div>", right)


def status_bar(cells: list[tuple[str, str, str]], brand: str = "Simulated spindle"):
    """Twin status strip. cells: (label, value, tone) with tone in good/warn/bad/accent/''."""
    col = {"good": theme.GOOD, "warn": theme.WARN, "bad": theme.BAD, "accent": theme.ACCENT_SOFT}
    out = [f"<div class='cell'><div class='k'>Digital twin</div><div class='v brand'>"
           f"<span class='dot live' style='background:{theme.GOOD}'></span>{html.escape(brand)}</div></div>"]
    for k, v, tone in cells:
        d = f"<span class='dot' style='background:{col[tone]}'></span>" if tone in col else ""
        out.append(f"<div class='cell'><div class='k'>{html.escape(k)}</div><div class='v'>{d}"
                   f"{html.escape(v)}</div></div>")
    _html(f"<div class='ct-status' role='status'>{''.join(out)}</div>")


def feed(items: list[tuple[str, str, str, str]]) -> str:
    """Alert / event feed. items: (tone good|warn|bad|info, title, detail, when). Returns HTML."""
    sym = {"good": "✓", "warn": "!", "bad": "✕", "info": "i"}
    return "<div class='ct-feed'>" + "".join(
        f"<div class='it'><span class='ic {tone}'>{sym.get(tone, '•')}</span>"
        f"<div><div class='t'>{_md(t)}</div><div class='d'>{_md(d)}</div></div>"
        f"<span class='w'>{html.escape(w)}</span></div>" for tone, t, d, w in items) + "</div>"


def chips(rows: list[tuple[str, str, str, str, str]]) -> str:
    """Cause / symptom chips. rows: (tag class, tag text, name, why, value). Returns HTML."""
    return "<div class='ct-chips'>" + "".join(
        f"<div class='ct-chip'><span class='tag {c}'>{html.escape(tag)}</span>"
        f"<div><div class='nm'>{html.escape(n)}</div><div class='why'>{_md(w)}</div></div>"
        f"<span class='vv'>{html.escape(v)}</span></div>" for c, tag, n, w, v in rows) + "</div>"


def range_bar(lo: float, point: float, hi: float, scale_max: float, target: float | None = None,
              fmt: str = "{:.0f}%") -> str:
    """Horizontal interval bar: band lo..hi with the point estimate, on 0..scale_max."""
    def p(x):
        return 100 * max(0.0, min(1.0, x / scale_max)) if scale_max else 0.0
    tg = f"<div class='tg' style='left:{p(target):.1f}%'></div>" if target is not None else ""
    return (f"<div class='ct-range'><div class='track'></div>"
            f"<div class='band' style='left:{p(lo):.1f}%;width:{max(p(hi) - p(lo), 0.8):.1f}%'></div>"
            f"{tg}<div class='pt' style='left:{p(point):.1f}%'></div></div>"
            f"<div class='ct-range-l'><span>0%</span><span>90% range {fmt.format(lo)}–{fmt.format(hi)}"
            f"</span><span>{fmt.format(scale_max)}</span></div>")


def fix_card(kicker: str, headline: str, sub: str, before: str, after: str, delta: str,
             extra_html: str = ""):
    """The recommended intervention: what to do, risk before -> after, and its uncertainty."""
    _html(f"<div class='ct-fix'><div class='k'>● {html.escape(kicker)}</div>"
          f"<div class='h'>{html.escape(headline)}</div><div class='sub'>{_md(sub)}</div>"
          f"<div class='ct-ba'><div class='side'><div class='k2'>Failure risk now</div>"
          f"<div class='n'>{html.escape(before)}</div></div>"
          f"<div class='arrow'>{html.escape(delta)} →</div>"
          f"<div class='side'><div class='k2'>After the change</div>"
          f"<div class='n' style='color:{theme.GOOD}'>{html.escape(after)}</div></div></div>"
          f"{extra_html}</div>")


def path_row(nodes: list[str], kpi: str, strength: float, max_abs: float) -> str:
    chain = "<span class='ar'>→</span>".join(
        f"<span class='n{' kpi' if n == kpi else ''}'>{html.escape(n.replace('_', ' '))}</span>" for n in nodes)
    w = 100 * abs(strength) / max_abs if max_abs else 0
    col = theme.UP if strength > 0 else theme.DOWN
    return (f"<div style='padding:0.6rem 0;border-bottom:1px solid {theme.BORDER_SOFT}'>"
            f"<div style='display:flex;justify-content:space-between;gap:0.8rem;align-items:center'>"
            f"<div class='ct-path'>{chain}</div><span class='ct-mono' style='font-size:0.78rem;"
            f"color:{theme.TEXT_MUTED}'>{strength:+.2f}</span></div>"
            f"<div class='ct-bar'><i style='width:{w:.0f}%;background:{col}'></i></div></div>")


# ================================================================ causal circuit (interactive)
_GRAPH_TEMPLATE = (Path(__file__).resolve().parent / "graph.html").read_text()


def causal_graph(nodes: list[dict], edges: list[dict], height: int = 520, key: str = "g"):
    """Interactive causal graph: node cards with live values and sparklines, curved arrows.

    nodes: {id, label, role, role_label, value, unit, spark: [floats], col, row, risk?}
    edges: {source, target, lag, weight, confidence}
    Hover a node to trace its causes and effects; hover an arrow for its lag and strength.
    """
    payload = json.dumps({"nodes": nodes, "edges": edges,
                          "colors": {"pos": POS_COLOR, "neg": NEG_COLOR, "roles": ROLE_COLOR,
                                     "text": theme.TEXT, "muted": theme.TEXT_MUTED, "faint": theme.TEXT_FAINT,
                                     "card": theme.CARD, "card2": theme.CARD_HOVER, "border": theme.BORDER,
                                     "bad": theme.BAD, "accent": theme.ACCENT_SOFT}})
    # json.dumps output is inert inside a <script type=application/json>; guard the closing tag anyway
    payload = payload.replace("</", "<\\/")
    # Our own template and our own (JSON-encoded, then HTML-escaped in the page script) data only.
    st.iframe(_GRAPH_TEMPLATE.replace("__DATA__", payload).replace("__H__", str(height)), height=height + 8)
