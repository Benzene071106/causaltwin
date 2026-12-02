"""Reusable page building blocks so every page shares one layout language."""
from __future__ import annotations

import html
import re
import runpy
from pathlib import Path

import streamlit as st

from ctui import theme
from causaltwin.viz import NEG_COLOR, POS_COLOR, ROLE_COLOR

_BOLD = re.compile(r"\*\*(.+?)\*\*")
SECTIONS = Path(__file__).resolve().parents[1] / "views" / "sections"
_embedded = False


def run_section(name: str):
    """Render views/sections/<name>.py inside the current page (e.g. inside a tab). Its page
    header shrinks to an intro line, because the page already has a title."""
    global _embedded
    _embedded = True
    try:
        runpy.run_path(str(SECTIONS / f"{name}.py"), run_name="__section__")
    finally:
        _embedded = False


def _md(text: str) -> str:
    """Escape text for HTML, then allow **bold** only."""
    return _BOLD.sub(r"<b>\1</b>", html.escape(text))


def badge(text: str, tone: str = "") -> str:
    dot = {"good": theme.GOOD, "bad": theme.BAD, "warn": theme.WARN, "accent": theme.ACCENT_SOFT}.get(tone)
    d = f"<span class='dot' style='background:{dot}'></span>" if dot else ""
    return f"<span class='ct-badge {tone}'>{d}{html.escape(text)}</span>"


def page_header(eyebrow: str, title: str, subtitle: str, badges: list[tuple[str, str]] | None = None):
    b = "".join(badge(t, tone) for t, tone in (badges or []))
    if _embedded:
        st.markdown(f"<div class='ct-intro'><div class='ct-sub'>{_md(subtitle)}</div>"
                    f"<div class='ct-badges'>{b}</div></div>", unsafe_allow_html=True)
        return
    st.markdown(
        f"<div class='ct-header'><div class='ct-header-row'><div>"
        f"<div class='ct-eyebrow'>{html.escape(eyebrow)}</div>"
        f"<div class='ct-title'>{html.escape(title)}</div></div>"
        f"<div class='ct-badges'>{b}</div></div>"
        f"<div class='ct-sub'>{_md(subtitle)}</div></div>", unsafe_allow_html=True)


def section(title: str, desc: str | None = None, step: int | None = None):
    d = f"<div class='ct-desc'>{_md(desc)}</div>" if desc else ""
    n = f"<span class='ct-step'>{step}</span>" if step else ""
    st.markdown(f"<div class='ct-section'><div class='ct-h'>{n}{html.escape(title)}</div>{d}</div>",
                unsafe_allow_html=True)


def stat(label: str, value: str, foot: str = "", unit: str = "", tone: str = ""):
    """A KPI tile. Use st.metric when a help tooltip or delta is needed; this is for dense grids."""
    color = {"good": theme.GOOD, "bad": theme.BAD, "warn": theme.WARN}.get(tone)
    style = f" style='color:{color}'" if color else ""
    u = f" <small>{html.escape(unit)}</small>" if unit else ""
    f = f"<div class='foot'>{_md(foot)}</div>" if foot else ""
    st.markdown(f"<div class='ct-stat'><div class='lbl'>{html.escape(label)}</div>"
                f"<div class='val'{style}>{html.escape(value)}{u}</div>{f}</div>",
                unsafe_allow_html=True)


def callout(kicker: str, headline: str, body: str = "", tone: str = ""):
    st.markdown(f"<div class='ct-callout {tone}'><div class='k'>{html.escape(kicker)}</div>"
                f"<div class='h'>{html.escape(headline)}</div>"
                f"<div class='b'>{_md(body)}</div></div>", unsafe_allow_html=True)


def ledger(rows: list[tuple[str, str, str, str]]):
    """rows: (tone, title, detail, value). Tone picks the status icon."""
    icon = {"good": ("●", theme.GOOD), "bad": ("●", theme.BAD), "warn": ("●", theme.WARN),
            "": ("●", theme.ACCENT_SOFT)}
    out = []
    for tone, t, d, v in rows:
        ch, c = icon.get(tone, icon[""])
        out.append(f"<div class='row'><div class='ic' style='color:{c}'>{ch}</div>"
                   f"<div><div class='t'>{_md(t)}</div><div class='d'>{_md(d)}</div></div>"
                   f"<div class='v'>{html.escape(v)}</div></div>")
    st.markdown(f"<div class='ct-ledger'>{''.join(out)}</div>", unsafe_allow_html=True)


def empty(text: str):
    st.markdown(f"<div class='ct-empty'>{_md(text)}</div>", unsafe_allow_html=True)


def chart(fig, height: int | None = None, legend_bottom: bool = False, key: str | None = None):
    theme.style_fig(fig, height=height, legend_bottom=legend_bottom)
    st.plotly_chart(fig, width="stretch", theme=None, key=key,
                    config={"displayModeBar": False})


def graph_legend():
    roles = "".join(f"<span><i style='background:{c}'></i>{r}</span>" for r, c in ROLE_COLOR.items())
    st.markdown(f"<div class='ct-legend'>{roles}"
                f"<span><em style='color:{POS_COLOR}'>→</em> increases</span>"
                f"<span><em style='color:{NEG_COLOR}'>→</em> decreases</span>"
                f"<span>thicker arrow = more confident</span></div>", unsafe_allow_html=True)


def footer():
    st.markdown(
        "<div class='ct-footer'>CausalTwin · SNH’26 AI track · Data: our own simulator (labelled "
        "as simulated everywhere), the AI4I 2020 Predictive Maintenance Dataset (UCI, CC BY 4.0) and "
        "the Tennessee Eastman Process benchmark (Braatz group data). Every number in this app is "
        "read from <code>results/</code> or computed live by the twin; the scripts in the "
        "repository regenerate them.</div>", unsafe_allow_html=True)
