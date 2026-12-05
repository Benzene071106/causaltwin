"""Design system: tokens, global CSS and the Plotly template.

Visual identity "Graphite & Signal": layered graphite surfaces, one brand accent
(signal violet) for what CausalTwin itself says, and colours that keep a single
meaning everywhere:
  raises risk   -> thermal orange (UP)
  lowers risk   -> coolant blue  (DOWN)
  good / caution / bad -> status green / amber / red, always with an icon or a word.
Numbers are set in Geist Mono so tables, tiles and chart ticks line up.
Pages never invent their own colours: they import them from here.
"""
from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

# ---------------------------------------------------------------- tokens
BG = "#08090C"           # page
SIDEBAR = "#0B0D11"
CARD = "#11141B"         # surface 1
CARD_HOVER = "#161A23"   # surface 2
RAISED = "#1A1F2A"       # surface 3 (inputs, chips)
BORDER = "#232835"
BORDER_SOFT = "#1A1E28"
TEXT = "#ECEEF3"
TEXT_MUTED = "#9BA3B4"
TEXT_FAINT = "#646C7D"
ACCENT = "#8B7BF0"       # signal violet: data marks that are "ours"
ACCENT_SOFT = "#B3A8FF"  # accent for text and icons
GOOD = "#34D399"
BAD = "#F2555A"
WARN = "#F5B54A"
UP = "#E8702F"           # raises failure risk
DOWN = "#3F95EE"         # lowers failure risk
BASELINE = "#5B6475"     # comparison methods, "not ours"

# Chart series in a fixed order (validated for the dark surface: CVD and normal-vision separation).
SERIES = [ACCENT, UP, DOWN, "#00A888", "#E24D8B", "#D28E05"]
GRID = "#1A1E27"
FONT = "Geist, Inter, system-ui, -apple-system, Segoe UI, sans-serif"
MONO = "Geist Mono, JetBrains Mono, ui-monospace, SFMono-Regular, Menlo, monospace"

TEMPLATE_NAME = "causaltwin_graphite"


def rgba(hex_color: str, a: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{a})"


def _template() -> go.layout.Template:
    t = go.layout.Template()
    axis = dict(gridcolor=GRID, linecolor=BORDER, zerolinecolor=BORDER, tickcolor="rgba(0,0,0,0)",
                ticklen=4, tickfont=dict(family=MONO, size=11, color=TEXT_FAINT),
                title=dict(font=dict(size=11.5, color=TEXT_MUTED, family=FONT), standoff=10),
                automargin=True, showspikes=False)
    t.layout = go.Layout(
        font=dict(family=FONT, size=12, color=TEXT_MUTED),
        title=dict(font=dict(size=13.5, color=TEXT, family=FONT), x=0, xanchor="left", xref="container",
                   y=1, yref="container", yanchor="top", pad=dict(t=16, l=18)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=SERIES,
        xaxis=axis, yaxis=axis,
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT_MUTED, size=11.5),
                    title=dict(font=dict(color=TEXT_MUTED)), itemsizing="constant"),
        hoverlabel=dict(bgcolor="#1C212C", bordercolor=BORDER, align="left",
                        font=dict(color=TEXT, size=12, family=FONT)),
        margin=dict(l=18, r=18, t=52, b=18),
        transition=dict(duration=350, easing="cubic-in-out"),
        bargap=0.35,
    )
    t.data.bar = [go.Bar(marker=dict(line=dict(width=0), cornerradius=4))]
    t.data.scatter = [go.Scatter(line=dict(width=2), marker=dict(size=8))]
    return t


pio.templates[TEMPLATE_NAME] = _template()
pio.templates.default = TEMPLATE_NAME


def style_fig(fig: go.Figure, height: int | None = None, legend_bottom: bool = False) -> go.Figure:
    """Apply the template to a figure (also for figures built before import)."""
    fig.update_layout(template=TEMPLATE_NAME)
    if height:
        fig.update_layout(height=height)
    if legend_bottom:
        n_items = sum(1 for t in fig.data if t.showlegend is not False)
        rows = 1 + n_items // 4
        fig.update_layout(legend=dict(orientation="h", yref="container", yanchor="bottom", y=0.01, x=0,
                                      title=None),
                          margin=dict(b=56 + 20 * rows))
    # reference lines and their labels in a muted tone unless the page chose a colour
    fig.for_each_shape(lambda sh: sh.update(line_color=TEXT_FAINT) if sh.line.color is None else None)
    fig.for_each_annotation(lambda a: a.update(font_color=TEXT_MUTED) if a.font.color is None else None)
    return fig


# ---------------------------------------------------------------- CSS
FONTS = ("<link rel='preconnect' href='https://fonts.googleapis.com'>"
         "<link href='https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600;700&"
         "family=Geist+Mono:wght@400;500;600&display=swap' rel='stylesheet'>")

CSS = FONTS + f"""
<style>
:root {{
  --ct-bg: {BG}; --ct-card: {CARD}; --ct-card-2: {CARD_HOVER}; --ct-raised: {RAISED};
  --ct-border: {BORDER}; --ct-border-soft: {BORDER_SOFT};
  --ct-text: {TEXT}; --ct-muted: {TEXT_MUTED}; --ct-faint: {TEXT_FAINT};
  --ct-accent: {ACCENT}; --ct-accent-soft: {ACCENT_SOFT};
  --ct-good: {GOOD}; --ct-bad: {BAD}; --ct-warn: {WARN}; --ct-up: {UP}; --ct-down: {DOWN};
  --ct-font: {FONT}; --ct-mono: {MONO};
  --ct-r: 12px; --ct-r-sm: 8px;
  --ct-shadow: 0 1px 0 rgba(255,255,255,0.035) inset, 0 12px 32px -18px rgba(0,0,0,0.7);
}}
html, body, .stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button,
.stApp [data-testid="stMarkdownContainer"] {{font-family: var(--ct-font);}}
.stApp {{background:
  radial-gradient(1200px 520px at 78% -12%, rgba(139,123,240,0.075), transparent 60%),
  radial-gradient(900px 420px at -8% 108%, rgba(63,149,238,0.05), transparent 60%), {BG};}}
.ct-mono, .ct-num {{font-family: var(--ct-mono); font-variant-numeric: tabular-nums;}}
@keyframes ct-rise {{from {{opacity: 0; transform: translateY(6px);}} to {{opacity: 1; transform: none;}}}}
@keyframes ct-pulse {{0%,100% {{opacity: 1;}} 50% {{opacity: 0.35;}}}}
@keyframes ct-draw {{from {{stroke-dashoffset: var(--len, 400);}} to {{stroke-dashoffset: 0;}}}}
@media (prefers-reduced-motion: reduce) {{ * {{animation: none !important; transition: none !important;}} }}

/* ---------- page frame */
.block-container {{padding-top: 1.4rem; padding-bottom: 4rem; max-width: 1400px;}}
header[data-testid="stHeader"] {{background: transparent;}}
h1, h2, h3, h4 {{letter-spacing: -0.02em; font-family: var(--ct-font) !important;}}
hr {{border-color: {BORDER_SOFT} !important; margin: 1.6rem 0 !important;}}
.stApp a {{text-decoration: none;}}
::selection {{background: rgba(139,123,240,0.35);}}

/* ---------- sidebar */
section[data-testid="stSidebar"] {{background: {SIDEBAR}; border-right: 1px solid {BORDER_SOFT};}}
section[data-testid="stSidebar"] [data-testid="stSidebarNavSeparator"] {{display: none;}}
[data-testid="stSidebarNav"] {{padding-top: 0.35rem;}}
[data-testid="stSidebarNavLink"] {{border-radius: 9px; margin: 2px 0.3rem; padding: 0.42rem 0.65rem;
  position: relative; transition: background 140ms ease, color 140ms ease;}}
[data-testid="stSidebarNavLink"] span {{color: {TEXT_MUTED}; font-weight: 500; font-size: 0.9rem;}}
[data-testid="stSidebarNavLink"]:hover {{background: {CARD};}}
[data-testid="stSidebarNavLink"]:hover span {{color: {TEXT};}}
[data-testid="stSidebarNavLink"][aria-current="page"] {{background: linear-gradient(90deg,
  rgba(139,123,240,0.16), rgba(139,123,240,0.04));}}
[data-testid="stSidebarNavLink"][aria-current="page"]::before {{content: ""; position: absolute; left: -0.3rem;
  top: 22%; bottom: 22%; width: 3px; border-radius: 3px; background: {ACCENT_SOFT};}}
[data-testid="stSidebarNavLink"][aria-current="page"] span {{color: {TEXT}; font-weight: 600;}}
[data-testid="stSidebarNavLink"][aria-current="page"] span[data-testid="stIconMaterial"] {{color: {ACCENT_SOFT};}}
[data-testid="stSidebarUserContent"] {{padding-top: 0.4rem;}}

/* ---------- native widgets */
div[data-testid="stVerticalBlockBorderWrapper"] {{border-radius: var(--ct-r);}}
div[data-testid="stMetric"] {{background: {CARD}; border-radius: var(--ct-r); padding: 0.95rem 1.05rem 0.85rem;
  box-shadow: var(--ct-shadow);}}
div[data-testid="stMetric"] label p, div[data-testid="stMetricLabel"] p {{
  color: {TEXT_MUTED}; font-size: 0.78rem; font-weight: 500; white-space: normal; line-height: 1.35;}}
div[data-testid="stMetricLabel"] > div {{overflow: visible;}}
div[data-testid="stMetricValue"] {{color: {TEXT}; letter-spacing: -0.02em; font-family: var(--ct-mono);
  font-weight: 500;}}
div[data-testid="stAlert"] {{border-radius: var(--ct-r);}}
div[data-testid="stDataFrame"] {{border-radius: var(--ct-r); overflow: hidden;}}
div[data-testid="stPlotlyChart"] {{background: linear-gradient(180deg, {CARD_HOVER}, {CARD}); border: 1px solid {BORDER};
  border-radius: var(--ct-r); overflow: hidden; box-shadow: var(--ct-shadow); animation: ct-rise 420ms ease both;}}
div[data-testid="stCaptionContainer"] {{color: {TEXT_FAINT};}}
button[kind="primary"] {{font-weight: 600; background: linear-gradient(180deg, #9A8BFF, {ACCENT}) !important;
  border: 1px solid rgba(255,255,255,0.12) !important; color: #0B0A14 !important;
  box-shadow: 0 6px 18px -8px rgba(139,123,240,0.8); transition: transform 120ms ease, box-shadow 120ms ease;}}
button[kind="primary"]:hover {{transform: translateY(-1px); box-shadow: 0 10px 24px -10px rgba(139,123,240,0.9);}}
button[kind="primary"] p {{color: #0B0A14 !important;}}
button[kind="secondary"] {{transition: border-color 120ms ease, background 120ms ease;}}
button[kind="secondary"]:hover {{border-color: {ACCENT} !important;}}
div[data-testid="stPageLink"] a {{background: {CARD}; border: 1px solid {BORDER}; border-radius: var(--ct-r-sm);
  padding: 0.55rem 0.8rem; transition: border-color 120ms ease, background 120ms ease, transform 120ms ease;}}
div[data-testid="stPageLink"] a:hover {{border-color: {ACCENT}; background: {CARD_HOVER}; transform: translateY(-1px);}}
div[data-testid="stPageLink"] a span {{color: {TEXT}; font-weight: 500;}}
div[data-testid="stExpander"] details {{border-radius: var(--ct-r); background: {CARD}; border-color: {BORDER};}}
div[data-testid="stExpander"] summary:hover {{color: {ACCENT_SOFT};}}
div[data-testid="stSlider"] [data-testid="stThumbValue"] {{font-family: var(--ct-mono); font-size: 0.78rem;}}
div[data-testid="stTabs"] [data-baseweb="tab-list"] {{gap: 0.25rem; border-bottom: 1px solid {BORDER_SOFT};}}
div[data-testid="stTabs"] button[role="tab"] {{padding: 0.5rem 0.8rem; border-radius: 8px 8px 0 0;
  transition: background 120ms ease;}}
div[data-testid="stTabs"] button[role="tab"]:hover {{background: {CARD};}}
div[data-testid="stTabs"] button[role="tab"] p {{font-weight: 500; font-size: 0.9rem;}}
div[data-testid="stTabs"] button[aria-selected="true"] p {{color: {TEXT};}}
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {{background: {RAISED};}}
div[data-baseweb="popover"] ul {{background: {CARD_HOVER};}}
div[role="radiogroup"] label div:first-child {{border-color: #4A5263;}}
div[data-testid="stTooltipContent"] {{background: #1C212C; border: 1px solid {BORDER};}}

/* ---------- headers and sections */
.ct-eyebrow {{font-family: var(--ct-mono); font-size: 0.7rem; font-weight: 500; letter-spacing: 0.12em;
  text-transform: uppercase; color: {ACCENT_SOFT}; margin: 0 0 0.4rem 0; display: flex; align-items: center;
  gap: 0.5rem;}}
.ct-eyebrow::before {{content: ""; width: 14px; height: 1px; background: {ACCENT_SOFT}; opacity: 0.7;}}
.ct-title {{font-size: 1.85rem; font-weight: 650; color: {TEXT}; letter-spacing: -0.03em; margin: 0;
  line-height: 1.15;}}
.ct-sub {{font-size: 0.97rem; color: {TEXT_MUTED}; max-width: 56rem; margin: 0.5rem 0 0 0; line-height: 1.55;}}
.ct-sub b {{color: {TEXT}; font-weight: 600;}}
.ct-header {{padding-bottom: 1.1rem; margin-bottom: 1.2rem; border-bottom: 1px solid {BORDER_SOFT};
  animation: ct-rise 360ms ease both;}}
.ct-header-row {{display: flex; justify-content: space-between; align-items: flex-end; gap: 1rem; flex-wrap: wrap;}}
.ct-intro {{display: flex; justify-content: space-between; gap: 1rem; flex-wrap: wrap; align-items: flex-start;
  margin: 0.5rem 0 1rem;}}
.ct-intro .ct-sub {{margin: 0;}}
.ct-step {{display: inline-flex; align-items: center; justify-content: center; min-width: 1.6rem; height: 1.6rem;
  border-radius: 7px; background: rgba(139,123,240,0.12); border: 1px solid rgba(139,123,240,0.3);
  color: {ACCENT_SOFT}; font-family: var(--ct-mono); font-size: 0.74rem; font-weight: 600; margin-right: 0.6rem;
  padding: 0 0.3rem;}}
.ct-section {{margin: 1.9rem 0 0.8rem 0;}}
.ct-section .ct-h {{font-size: 1.08rem; font-weight: 600; color: {TEXT}; margin: 0; padding: 0;
  letter-spacing: -0.015em; display: flex; align-items: center;}}
.ct-section .ct-desc {{font-size: 0.95rem; color: {TEXT_MUTED}; margin: 0.3rem 0 0 0; max-width: 62rem;
  line-height: 1.5;}}
.ct-section .ct-desc b {{color: {TEXT};}}

/* ---------- badges */
.ct-badge {{display: inline-flex; align-items: center; gap: 0.4rem; font-size: 0.74rem; font-weight: 500;
  padding: 0.22rem 0.6rem; border-radius: 999px; border: 1px solid {BORDER}; color: {TEXT_MUTED};
  background: {CARD}; white-space: nowrap;}}
.ct-badge .dot {{width: 6px; height: 6px; border-radius: 50%; display: inline-block;}}
.ct-badge.good {{color: #8EEBC4; border-color: rgba(52,211,153,0.32); background: rgba(52,211,153,0.07);}}
.ct-badge.bad {{color: #FF9EA1; border-color: rgba(242,85,90,0.35); background: rgba(242,85,90,0.08);}}
.ct-badge.warn {{color: #FBD58E; border-color: rgba(245,181,74,0.35); background: rgba(245,181,74,0.08);}}
.ct-badge.accent {{color: #D4CCFF; border-color: rgba(139,123,240,0.4); background: rgba(139,123,240,0.1);}}
.ct-badge.live .dot {{animation: ct-pulse 1.8s ease-in-out infinite;}}
.ct-badges {{display: flex; gap: 0.4rem; flex-wrap: wrap;}}

/* ---------- cards and tiles */
.ct-card {{background: linear-gradient(180deg, {CARD_HOVER}, {CARD}); border: 1px solid {BORDER};
  border-radius: var(--ct-r); padding: 1.05rem 1.15rem; box-shadow: var(--ct-shadow);
  animation: ct-rise 420ms ease both;}}
.ct-card-h {{font-size: 0.78rem; color: {TEXT_MUTED}; font-weight: 500; display: flex; align-items: center;
  justify-content: space-between; gap: 0.5rem; margin-bottom: 0.55rem;}}
.ct-stat {{background: linear-gradient(180deg, {CARD_HOVER}, {CARD}); border: 1px solid {BORDER};
  border-radius: var(--ct-r); padding: 1rem 1.1rem; min-height: 8.4rem; display: flex; flex-direction: column;
  gap: 0.32rem; box-shadow: var(--ct-shadow); position: relative; overflow: hidden;
  transition: border-color 160ms ease, transform 160ms ease; animation: ct-rise 420ms ease both;}}
.ct-stat:hover {{border-color: #2E3546; transform: translateY(-1px);}}
.ct-stat .lbl {{font-size: 0.77rem; color: {TEXT_MUTED}; font-weight: 500; display: flex; gap: 0.4rem;
  align-items: center;}}
.ct-stat .val {{font-family: var(--ct-mono); font-size: 1.7rem; font-weight: 500; color: {TEXT};
  letter-spacing: -0.03em; line-height: 1.15; font-variant-numeric: tabular-nums;}}
.ct-stat .val small {{font-family: var(--ct-font); font-size: 0.85rem; color: {TEXT_FAINT}; font-weight: 500;
  letter-spacing: 0;}}
.ct-stat .foot {{font-size: 0.77rem; color: {TEXT_FAINT}; line-height: 1.45;}}
.ct-stat .foot b {{color: {TEXT_MUTED}; font-weight: 600;}}
.ct-stat .spark {{margin-top: auto;}}
.ct-stat.good::after, .ct-stat.bad::after, .ct-stat.warn::after {{content: ""; position: absolute; left: 0; top: 0;
  right: 0; height: 2px;}}
.ct-stat.good::after {{background: linear-gradient(90deg, {GOOD}, transparent);}}
.ct-stat.bad::after {{background: linear-gradient(90deg, {BAD}, transparent);}}
.ct-stat.warn::after {{background: linear-gradient(90deg, {WARN}, transparent);}}

.ct-callout {{border: 1px solid {BORDER}; background: linear-gradient(180deg, {CARD_HOVER}, {CARD});
  border-radius: var(--ct-r); padding: 1rem 1.15rem 1rem 1.25rem; margin: 0.2rem 0 0.7rem; position: relative;
  overflow: hidden; box-shadow: var(--ct-shadow); animation: ct-rise 420ms ease both;}}
.ct-callout::before {{content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 3px; background: {ACCENT};}}
.ct-callout.good::before {{background: {GOOD};}}
.ct-callout.bad::before {{background: {BAD};}}
.ct-callout.warn::before {{background: {WARN};}}
.ct-callout .k {{font-family: var(--ct-mono); font-size: 0.68rem; font-weight: 500; letter-spacing: 0.1em;
  text-transform: uppercase; color: {TEXT_FAINT}; margin-bottom: 0.35rem;}}
.ct-callout .h {{font-size: 1.12rem; font-weight: 650; color: {TEXT}; margin-bottom: 0.3rem; letter-spacing: -0.015em;}}
.ct-callout .b {{font-size: 0.95rem; color: {TEXT_MUTED}; line-height: 1.55;}}
.ct-callout .b b, .ct-callout .b strong {{color: {TEXT};}}

.ct-legend {{font-size: 0.78rem; color: {TEXT_MUTED}; display: flex; gap: 1rem; flex-wrap: wrap;
  margin: 0.4rem 0 0.4rem;}}
.ct-legend span {{display: inline-flex; align-items: center; gap: 0.4rem;}}
.ct-legend i {{width: 9px; height: 9px; border-radius: 3px; display: inline-block;}}
.ct-legend em {{font-style: normal; font-weight: 700;}}

.ct-ledger {{border: 1px solid {BORDER}; border-radius: var(--ct-r); background: {CARD}; overflow: hidden;
  box-shadow: var(--ct-shadow);}}
.ct-ledger .row {{display: grid; grid-template-columns: 1.4rem 1fr auto; gap: 0.7rem; align-items: start;
  padding: 0.72rem 1rem; border-bottom: 1px solid {BORDER_SOFT}; transition: background 120ms ease;}}
.ct-ledger .row:hover {{background: {CARD_HOVER};}}
.ct-ledger .row:last-child {{border-bottom: none;}}
.ct-ledger .ic {{font-size: 0.95rem; line-height: 1.3rem;}}
.ct-ledger .t {{font-size: 0.92rem; color: {TEXT}; font-weight: 500;}}
.ct-ledger .d {{font-size: 0.84rem; color: {TEXT_FAINT}; margin-top: 0.12rem;}}
.ct-ledger .v {{font-family: var(--ct-mono); font-size: 0.78rem; color: {TEXT_MUTED}; font-weight: 500;
  white-space: nowrap; font-variant-numeric: tabular-nums;}}
.ct-empty {{border: 1px dashed {BORDER}; border-radius: var(--ct-r); padding: 1.6rem; text-align: center;
  color: {TEXT_FAINT}; font-size: 0.88rem;}}
.ct-footer {{margin-top: 3rem; padding-top: 1rem; border-top: 1px solid {BORDER_SOFT};
  font-size: 0.74rem; color: {TEXT_FAINT}; line-height: 1.6;}}
.ct-footer code {{font-size: 0.72rem;}}

/* ---------- twin status bar (top of every page) */
.ct-status {{display: flex; align-items: stretch; gap: 0; border: 1px solid {BORDER}; border-radius: var(--ct-r);
  background: rgba(17,20,27,0.72); backdrop-filter: blur(8px); margin: 0 0 1.4rem; overflow-x: auto;
  box-shadow: var(--ct-shadow); scrollbar-width: none;}}
.ct-status::-webkit-scrollbar {{display: none;}}
.ct-status .cell {{padding: 0.5rem 0.85rem; flex: 1 1 auto; border-right: 1px solid {BORDER_SOFT}; display: flex; flex-direction: column;
  gap: 0.12rem; min-width: max-content; justify-content: center;}}
.ct-status .cell:last-child {{border-right: none;}}
.ct-status .k {{font-family: var(--ct-mono); font-size: 0.62rem; letter-spacing: 0.12em; text-transform: uppercase;
  color: {TEXT_FAINT};}}
.ct-status .v {{font-family: var(--ct-mono); font-size: 0.86rem; color: {TEXT}; font-weight: 500;
  display: flex; align-items: center; gap: 0.4rem; font-variant-numeric: tabular-nums;}}
.ct-status .v .dot {{width: 7px; height: 7px; border-radius: 50%; display: inline-block;}}
.ct-status .v .dot.live {{animation: ct-pulse 1.8s ease-in-out infinite;}}
.ct-status .brand {{font-family: var(--ct-font); font-weight: 600; letter-spacing: -0.01em;}}

/* ---------- health gauge + risk card */
.ct-health {{display: grid; grid-template-columns: auto 1fr; gap: 1.1rem; align-items: center;}}
.ct-kv b {{white-space: nowrap;}}
.ct-health svg .arc {{stroke-dasharray: var(--len); animation: ct-draw 900ms cubic-bezier(.2,.7,.2,1) both;}}
.ct-health .lines {{display: flex; flex-direction: column; gap: 0.55rem;}}
.ct-kv {{display: flex; justify-content: space-between; gap: 1rem; font-size: 0.82rem; color: {TEXT_MUTED};
  border-bottom: 1px dashed {BORDER_SOFT}; padding-bottom: 0.45rem;}}
.ct-kv:last-child {{border-bottom: none; padding-bottom: 0;}}
.ct-kv b {{font-family: var(--ct-mono); color: {TEXT}; font-weight: 500; text-align: right;}}

.ct-big {{display: flex; flex-direction: column; gap: 0.9rem;}}
.ct-big .n {{font-family: var(--ct-mono); font-size: 3.4rem; font-weight: 600; letter-spacing: -0.04em; line-height: 1;
  font-variant-numeric: tabular-nums;}}
.ct-big .n small {{font-size: 1rem; color: {TEXT_MUTED}; font-weight: 400; letter-spacing: 0; margin-left: 0.5rem;}}
.ct-big .lines {{display: flex; flex-direction: column; gap: 0.55rem;}}
/* ---------- the fix: before -> after */
.ct-fix {{border: 1px solid rgba(52,211,153,0.28); border-radius: 14px; padding: 1.25rem 1.35rem;
  background: radial-gradient(600px 200px at 0% 0%, rgba(52,211,153,0.09), transparent 70%),
  linear-gradient(180deg, {CARD_HOVER}, {CARD}); box-shadow: var(--ct-shadow); animation: ct-rise 420ms ease both;}}
.ct-fix .k {{font-family: var(--ct-mono); font-size: 0.68rem; letter-spacing: 0.12em; text-transform: uppercase;
  color: {GOOD}; display: flex; align-items: center; gap: 0.45rem;}}
.ct-fix .h {{font-size: 2.15rem; font-weight: 650; color: {TEXT}; letter-spacing: -0.025em; margin: 0.35rem 0 0.2rem;
  line-height: 1.2;}}
.ct-fix .sub {{font-size: 0.98rem; color: {TEXT_MUTED}; line-height: 1.5;}}
.ct-fix .sub b {{color: {TEXT};}}
.ct-ba {{display: grid; grid-template-columns: 1fr auto 1fr; gap: 0.9rem; align-items: center; margin: 1.05rem 0 0.9rem;}}
.ct-ba .side {{background: {BG}; border: 1px solid {BORDER_SOFT}; border-radius: 10px; padding: 0.7rem 0.85rem;}}
.ct-ba .side .k2 {{font-size: 0.82rem; color: {TEXT_FAINT};}}
.ct-ba .side .n {{font-family: var(--ct-mono); font-size: 2.5rem; color: {TEXT}; letter-spacing: -0.03em;}}
.ct-ba .arrow {{font-family: var(--ct-mono); color: {GOOD}; font-size: 0.95rem; text-align: center;
  background: rgba(52,211,153,0.08); border: 1px solid rgba(52,211,153,0.3); border-radius: 999px;
  padding: 0.3rem 0.65rem; white-space: nowrap;}}
.ct-range {{position: relative; height: 26px; margin: 0.3rem 0 0.2rem;}}
.ct-range .track {{position: absolute; left: 0; right: 0; top: 11px; height: 4px; border-radius: 4px; background: {RAISED};}}
.ct-range .band {{position: absolute; top: 8px; height: 10px; border-radius: 6px; background: rgba(52,211,153,0.28);
  border: 1px solid rgba(52,211,153,0.55);}}
.ct-range .pt {{position: absolute; top: 4px; width: 3px; height: 18px; border-radius: 2px; background: {TEXT};
  transform: translateX(-1px);}}
.ct-range .tg {{position: absolute; top: 0; bottom: 0; width: 0; border-left: 1px dashed {TEXT_FAINT};}}
.ct-range-l {{display: flex; justify-content: space-between; font-family: var(--ct-mono); font-size: 0.68rem;
  color: {TEXT_FAINT};}}

/* ---------- alerts and events */
.ct-feed {{display: flex; flex-direction: column;}}
.ct-feed .it {{display: grid; grid-template-columns: 1.25rem 1fr auto; gap: 0.65rem; padding: 0.62rem 0;
  border-bottom: 1px solid {BORDER_SOFT}; align-items: start;}}
.ct-feed .it:last-child {{border-bottom: none; padding-bottom: 0;}}
.ct-feed .it:first-child {{padding-top: 0;}}
.ct-feed .ic {{width: 1.25rem; height: 1.25rem; border-radius: 6px; display: inline-flex; align-items: center;
  justify-content: center; font-size: 0.7rem; font-weight: 700; margin-top: 0.05rem;}}
.ct-feed .ic.bad {{background: rgba(242,85,90,0.14); color: {BAD};}}
.ct-feed .ic.warn {{background: rgba(245,181,74,0.14); color: {WARN};}}
.ct-feed .ic.good {{background: rgba(52,211,153,0.14); color: {GOOD};}}
.ct-feed .ic.info {{background: rgba(139,123,240,0.14); color: {ACCENT_SOFT};}}
.ct-feed .t {{font-size: 0.85rem; color: {TEXT}; font-weight: 500; line-height: 1.35;}}
.ct-feed .d {{font-size: 0.77rem; color: {TEXT_FAINT}; margin-top: 0.12rem; line-height: 1.45;}}
.ct-feed .w {{font-family: var(--ct-mono); font-size: 0.72rem; color: {TEXT_FAINT}; white-space: nowrap;}}

/* ---------- cause vs symptom chips */
.ct-chips {{display: flex; flex-direction: column; gap: 0.5rem;}}
.ct-chip {{display: grid; grid-template-columns: auto 1fr auto; gap: 0.75rem; align-items: center;
  border: 1px solid {BORDER}; border-radius: 10px; padding: 0.6rem 0.8rem; background: {CARD};
  transition: border-color 140ms ease, background 140ms ease;}}
.ct-chip:hover {{background: {CARD_HOVER}; border-color: #2E3546;}}
.ct-chip .tag {{min-width: 6.4rem; text-align: center; font-family: var(--ct-mono); font-size: 0.64rem; letter-spacing: 0.08em; text-transform: uppercase;
  padding: 0.15rem 0.45rem; border-radius: 5px; font-weight: 600;}}
.ct-chip .tag.cause {{background: rgba(232,112,47,0.15); color: #FFB089;}}
.ct-chip .tag.symptom {{background: rgba(245,181,74,0.14); color: {WARN};}}
.ct-chip .tag.none {{background: rgba(100,108,125,0.18); color: {TEXT_MUTED};}}
.ct-chip .tag.lever {{background: rgba(52,211,153,0.13); color: {GOOD};}}
.ct-chip .nm {{font-size: 0.86rem; color: {TEXT}; font-weight: 500;}}
.ct-chip .why {{font-size: 0.76rem; color: {TEXT_FAINT}; margin-top: 0.1rem; line-height: 1.4;}}
.ct-chip .vv {{font-family: var(--ct-mono); font-size: 0.78rem; color: {TEXT_MUTED}; white-space: nowrap; text-align: right;}}

/* ---------- plant schematic */
.ct-plant {{background: radial-gradient(700px 260px at 60% 45%, rgba(139,123,240,0.06), transparent 70%), {CARD}; border: 1px solid {BORDER};
  border-radius: var(--ct-r); padding: 0.4rem 0.6rem; box-shadow: var(--ct-shadow); overflow-x: auto; animation: ct-rise 420ms ease both;}}
.ct-plant svg {{min-width: 680px; display: block;}}
/* ---------- path list */
.ct-path {{display: flex; align-items: center; flex-wrap: wrap; gap: 0.35rem; font-size: 0.82rem; color: {TEXT};}}
.ct-path .n {{background: {RAISED}; border: 1px solid {BORDER}; border-radius: 6px; padding: 0.12rem 0.45rem;}}
.ct-path .n.kpi {{border-color: rgba(242,85,90,0.5); color: #FFB3B5;}}
.ct-path .ar {{color: {TEXT_FAINT}; font-family: var(--ct-mono); font-size: 0.72rem;}}
.ct-bar {{height: 6px; border-radius: 6px; background: {RAISED}; overflow: hidden; margin-top: 0.4rem;}}
.ct-bar i {{display: block; height: 100%; border-radius: 6px;}}

/* ---------- responsive */
/* metric values and deltas wrap at word boundaries instead of ending in "…" */
[data-testid="stMetricValue"], [data-testid="stMetricValue"] *, [data-testid="stMetricDelta"],
[data-testid="stMetricDelta"] * {{white-space: normal !important; overflow: visible !important;
  text-overflow: clip !important; word-break: normal !important; overflow-wrap: normal !important;}}
@media (max-width: 1200px) {{
  .ct-health {{grid-template-columns: 1fr; justify-items: center;}}
  .ct-health .lines {{width: 100%;}}
  /* about 1024 px with the sidebar open: the main column is ~600 px wide */
  .ct-status {{flex-wrap: wrap; overflow-x: visible;}}
  .ct-status .cell {{min-width: 0; flex: 1 1 8.5rem; border-bottom: 1px solid {BORDER_SOFT};}}
  .ct-kv b {{white-space: normal;}}
  [data-testid="stMetricValue"] {{font-size: 1.2rem;}}
  [data-testid="stMetricValue"], [data-testid="stMetricValue"] *, [data-testid="stMetricLabel"] p {{
    white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
    word-break: normal !important; overflow-wrap: normal !important;}}
  [data-testid="stWidgetLabel"] p, [data-testid="stCheckbox"] label p, .stCheckbox label p,
  .stButton button p {{white-space: normal; overflow: visible; text-overflow: clip;}}
  [data-testid="stMetric"] {{padding-left: 0.6rem; padding-right: 0.6rem;}}
  [data-testid="stMetricLabel"] p {{font-size: 0.74rem; overflow-wrap: normal; word-break: normal; hyphens: auto;}}
  [data-testid="stMetricDelta"], [data-testid="stMetricDelta"] * {{white-space: normal !important;
    overflow: visible !important; text-overflow: clip !important; max-width: 100%;
    word-break: normal !important; overflow-wrap: normal !important; height: auto !important;}}
}}
@media (min-width: 701px) and (max-width: 1400px) {{
  .ct-plant svg {{min-width: 0;}}  /* scale the schematic to the column instead of clipping it */
}}
@media (max-width: 900px) {{
  .block-container {{padding-left: 1rem; padding-right: 1rem; padding-top: 3.4rem;}}
  .ct-title {{font-size: 1.45rem;}}
  .ct-stat {{min-height: 0;}}
  .ct-stat .val {{font-size: 1.4rem;}}
  .ct-fix .h {{font-size: 1.6rem;}}
  .ct-ba {{grid-template-columns: 1fr 1fr; }}
  .ct-ba .arrow {{grid-column: 1 / -1; grid-row: 2;}}
  .ct-ba .side .n {{font-size: 1.9rem;}}
  .ct-big .n {{font-size: 2.6rem;}}
  .ct-health {{grid-template-columns: 1fr; justify-items: center;}}
  .ct-health .lines {{width: 100%;}}
}}
</style>
"""

# Icon-only sidebar: shrink to a rail, keep the nav icons, hide labels and the workspace panel.
COMPACT_CSS = f"""
<style>
section[data-testid="stSidebar"] {{width: 76px !important; min-width: 76px !important;}}
section[data-testid="stSidebar"] > div {{width: 76px !important;}}
[data-testid="stSidebarNavLink"] {{justify-content: center; padding: 0.55rem 0;}}
[data-testid="stSidebarNavLink"] > span[label] {{display: none;}}
[data-testid="stNavSectionHeader"] {{visibility: hidden; height: 0.6rem; margin-top: 0.5rem;}}
[data-testid="stSidebarNavViewButton"] {{display: none;}}
[data-testid="stSidebarHeader"] {{padding-left: 0; padding-right: 0; justify-content: center;}}
[data-testid="stSidebarHeader"] img {{width: 32px !important; height: 32px !important; max-width: 32px;
  object-fit: cover; object-position: left center;}}
[data-testid="stSidebarCollapseButton"] {{display: none;}}
[data-testid="stSidebarUserContent"] {{padding-left: 0.5rem; padding-right: 0.5rem;}}
</style>
"""

# Markdown ends an HTML block at a blank line, so the CSS must not contain any.
CSS = "\n".join(line for line in CSS.splitlines() if line.strip())
COMPACT_CSS = "\n".join(line for line in COMPACT_CSS.splitlines() if line.strip())
