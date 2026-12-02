"""Design tokens, global CSS and the Plotly template for the dark UI.

One place for every colour so pages never invent their own. Status colours
(green / red / amber) are reserved for meaning: good, bad, caution.
"""
from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

# ---------------------------------------------------------------- tokens
BG = "#0B0F19"
SIDEBAR = "#111827"
CARD = "#161E2D"
CARD_HOVER = "#1B2536"
BORDER = "#232D3F"
BORDER_SOFT = "#1C2535"
TEXT = "#E5E7EB"
TEXT_MUTED = "#94A3B8"
TEXT_FAINT = "#64748B"
ACCENT = "#6366F1"
ACCENT_SOFT = "#818CF8"
GOOD = "#22C55E"
BAD = "#EF4444"
WARN = "#F59E0B"

# Chart series: indigo is "ours", slate is a baseline, status colours keep their meaning.
SERIES = ["#818CF8", "#38BDF8", "#F472B6", "#2DD4BF", "#A78BFA", "#94A3B8"]
GRID = "#1F2937"

TEMPLATE_NAME = "causaltwin_dark"


def _template() -> go.layout.Template:
    t = go.layout.Template()
    t.layout = go.Layout(
        font=dict(family="Inter, system-ui, sans-serif", size=12.5, color=TEXT_MUTED),
        title=dict(font=dict(size=14, color=TEXT), x=0, xanchor="left", xref="paper",
                   y=1, yref="container", yanchor="top", pad=dict(t=14, l=2)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=SERIES,
        xaxis=dict(gridcolor=GRID, linecolor=BORDER, zerolinecolor=BORDER, tickcolor=BORDER,
                   title=dict(font=dict(size=12, color=TEXT_MUTED)), automargin=True),
        yaxis=dict(gridcolor=GRID, linecolor=BORDER, zerolinecolor=BORDER, tickcolor=BORDER,
                   title=dict(font=dict(size=12, color=TEXT_MUTED)), automargin=True),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT_MUTED, size=12),
                    title=dict(font=dict(color=TEXT_MUTED))),
        hoverlabel=dict(bgcolor=CARD, bordercolor=BORDER, font=dict(color=TEXT, size=12,
                                                                    family="Inter, sans-serif")),
        margin=dict(l=16, r=16, t=48, b=16),
    )
    t.data.bar = [go.Bar(marker=dict(line=dict(width=0)))]
    t.data.scatter = [go.Scatter(line=dict(width=2.2), marker=dict(size=6))]
    return t


pio.templates[TEMPLATE_NAME] = _template()
pio.templates.default = TEMPLATE_NAME


def style_fig(fig: go.Figure, height: int | None = None, legend_bottom: bool = False) -> go.Figure:
    """Apply the dark template to a figure (also for figures built before import)."""
    fig.update_layout(template=TEMPLATE_NAME)
    if height:
        fig.update_layout(height=height)
    if legend_bottom:
        n_items = sum(1 for t in fig.data if t.showlegend is not False)
        rows = 1 + n_items // 4
        fig.update_layout(legend=dict(orientation="h", yref="container", yanchor="bottom", y=0.01, x=0,
                                      title=None),
                          margin=dict(b=56 + 20 * rows))
    # dashed reference lines and their labels in a muted tone
    fig.for_each_shape(lambda sh: sh.update(line_color=TEXT_FAINT) if sh.line.color is None else None)
    fig.for_each_annotation(lambda a: a.update(font_color=TEXT_MUTED) if a.font.color is None else None)
    return fig


# ---------------------------------------------------------------- CSS
CSS = f"""
<style>
:root {{
  --ct-bg: {BG}; --ct-card: {CARD}; --ct-card-hover: {CARD_HOVER}; --ct-border: {BORDER};
  --ct-text: {TEXT}; --ct-muted: {TEXT_MUTED}; --ct-faint: {TEXT_FAINT};
  --ct-accent: {ACCENT}; --ct-accent-soft: {ACCENT_SOFT};
  --ct-good: {GOOD}; --ct-bad: {BAD}; --ct-warn: {WARN};
}}
/* ---------- page frame */
.block-container {{padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1360px;}}
header[data-testid="stHeader"] {{background: transparent;}}
h1, h2, h3, h4 {{letter-spacing: -0.015em;}}
hr {{border-color: {BORDER_SOFT} !important; margin: 1.6rem 0 !important;}}
.stApp a {{text-decoration: none;}}

/* ---------- sidebar */
section[data-testid="stSidebar"] {{border-right: 1px solid {BORDER_SOFT};}}
section[data-testid="stSidebar"] [data-testid="stSidebarNavSeparator"] {{display: none;}}
[data-testid="stSidebarNav"] {{padding-top: 0.25rem;}}
[data-testid="stNavSectionHeader"] {{
  font-size: 0.68rem !important; font-weight: 600; letter-spacing: 0.09em; text-transform: uppercase;
  color: {TEXT_FAINT} !important; margin-top: 1.1rem; padding-left: 0.6rem;}}
[data-testid="stSidebarNavLink"] {{border-radius: 0.5rem; margin: 1px 0.25rem; padding: 0.35rem 0.6rem;
  transition: background 120ms ease, color 120ms ease;}}
[data-testid="stSidebarNavLink"] span {{color: {TEXT_MUTED}; font-weight: 500; font-size: 0.9rem;}}
[data-testid="stSidebarNavLink"]:hover {{background: {CARD};}}
[data-testid="stSidebarNavLink"]:hover span {{color: {TEXT};}}
[data-testid="stSidebarNavLink"][aria-current="page"] {{background: rgba(99,102,241,0.14);}}
[data-testid="stSidebarNavLink"][aria-current="page"] span {{color: {TEXT}; font-weight: 600;}}
[data-testid="stSidebarNavLink"][aria-current="page"] span[data-testid="stIconMaterial"] {{color: {ACCENT_SOFT};}}
[data-testid="stSidebarUserContent"] {{padding-top: 0.5rem;}}

/* ---------- cards and native containers */
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div > .ct-card-marker) {{background: {CARD};}}
div[data-testid="stMetric"] {{background: {CARD}; border-radius: 0.6rem; padding: 0.9rem 1rem 0.8rem;}}
div[data-testid="stMetric"] label p, div[data-testid="stMetricLabel"] p {{
  color: {TEXT_MUTED}; font-size: 0.8rem; font-weight: 500; white-space: normal; line-height: 1.35;}}
div[data-testid="stMetricLabel"] > div {{overflow: visible;}}
div[data-testid="stMetricValue"] {{color: {TEXT}; letter-spacing: -0.02em;}}
div[data-testid="stAlert"] {{border-radius: 0.6rem;}}
div[data-testid="stDataFrame"] {{border-radius: 0.6rem;}}
div[data-testid="stPlotlyChart"] {{background: {CARD}; border: 1px solid {BORDER}; border-radius: 0.6rem;
  overflow: hidden;}}
div[data-testid="stCaptionContainer"] {{color: {TEXT_MUTED};}}
button[kind="primary"] {{font-weight: 600;}}
div[data-testid="stPageLink"] a {{background: {CARD}; border: 1px solid {BORDER}; border-radius: 0.6rem;
  padding: 0.55rem 0.8rem; transition: border-color 120ms ease, background 120ms ease;}}
div[data-testid="stPageLink"] a:hover {{border-color: {ACCENT}; background: {CARD_HOVER};}}
div[data-testid="stPageLink"] a span {{color: {TEXT}; font-weight: 500;}}

/* ---------- custom components */
.ct-eyebrow {{font-size: 0.72rem; font-weight: 600; letter-spacing: 0.1em; text-transform: uppercase;
  color: {ACCENT_SOFT}; margin: 0 0 0.35rem 0;}}
.ct-title {{font-size: 1.75rem; font-weight: 650; color: {TEXT}; letter-spacing: -0.02em; margin: 0;
  line-height: 1.2;}}
.ct-sub {{font-size: 0.98rem; color: {TEXT_MUTED}; max-width: 54rem; margin: 0.45rem 0 0 0; line-height: 1.55;}}
.ct-header {{padding-bottom: 1.1rem; margin-bottom: 1.3rem; border-bottom: 1px solid {BORDER_SOFT};}}
.ct-header-row {{display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem;
  flex-wrap: wrap;}}
.ct-intro {{display: flex; justify-content: space-between; gap: 1rem; flex-wrap: wrap; align-items: flex-start;
  margin: 0.4rem 0 1rem;}}
.ct-intro .ct-sub {{margin: 0;}}
.ct-step {{display: inline-flex; align-items: center; justify-content: center; width: 1.5rem; height: 1.5rem;
  border-radius: 50%; background: rgba(99,102,241,0.16); color: {ACCENT_SOFT}; font-size: 0.8rem;
  font-weight: 700; margin-right: 0.55rem; vertical-align: 1px;}}
div[data-testid="stTabs"] button[role="tab"] p {{font-weight: 500;}}
.ct-section {{margin: 1.6rem 0 0.7rem 0;}}
.ct-section .ct-h {{font-size: 1.05rem; font-weight: 600; color: {TEXT}; margin: 0; padding: 0;
  letter-spacing: -0.01em;}}
.ct-section .ct-desc {{font-size: 0.88rem; color: {TEXT_MUTED}; margin: 0.25rem 0 0 0; max-width: 60rem;
  line-height: 1.5;}}
.ct-badge {{display: inline-flex; align-items: center; gap: 0.35rem; font-size: 0.75rem; font-weight: 500;
  padding: 0.2rem 0.55rem; border-radius: 999px; border: 1px solid {BORDER}; color: {TEXT_MUTED};
  background: {CARD}; white-space: nowrap;}}
.ct-badge .dot {{width: 6px; height: 6px; border-radius: 50%; display: inline-block;}}
.ct-badge.good {{color: #86EFAC; border-color: rgba(34,197,94,0.35); background: rgba(34,197,94,0.08);}}
.ct-badge.bad {{color: #FCA5A5; border-color: rgba(239,68,68,0.35); background: rgba(239,68,68,0.08);}}
.ct-badge.warn {{color: #FCD34D; border-color: rgba(245,158,11,0.35); background: rgba(245,158,11,0.08);}}
.ct-badge.accent {{color: #C7D2FE; border-color: rgba(99,102,241,0.4); background: rgba(99,102,241,0.1);}}
.ct-badges {{display: flex; gap: 0.4rem; flex-wrap: wrap;}}
.ct-stat {{background: {CARD}; border: 1px solid {BORDER}; border-radius: 0.6rem; padding: 1rem 1.1rem;
  min-height: 8.2rem; display: flex; flex-direction: column; gap: 0.3rem;}}
.ct-stat .lbl {{font-size: 0.78rem; color: {TEXT_MUTED}; font-weight: 500; display: flex; gap: 0.4rem;
  align-items: center;}}
.ct-stat .val {{font-size: 1.65rem; font-weight: 650; color: {TEXT}; letter-spacing: -0.02em; line-height: 1.15;}}
.ct-stat .val small {{font-size: 0.95rem; color: {TEXT_FAINT}; font-weight: 500;}}
.ct-stat .foot {{font-size: 0.78rem; color: {TEXT_FAINT}; line-height: 1.45;}}
.ct-stat .foot b {{color: {TEXT_MUTED}; font-weight: 600;}}
.ct-callout {{border: 1px solid {BORDER}; border-left: 3px solid {ACCENT}; background: {CARD};
  border-radius: 0.6rem; padding: 1rem 1.15rem; margin: 0.2rem 0 0.6rem;}}
.ct-callout.good {{border-left-color: {GOOD};}}
.ct-callout.bad {{border-left-color: {BAD};}}
.ct-callout.warn {{border-left-color: {WARN};}}
.ct-callout .k {{font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
  color: {TEXT_FAINT}; margin-bottom: 0.3rem;}}
.ct-callout .h {{font-size: 1.15rem; font-weight: 650; color: {TEXT}; margin-bottom: 0.3rem; letter-spacing: -0.01em;}}
.ct-callout .b {{font-size: 0.9rem; color: {TEXT_MUTED}; line-height: 1.55;}}
.ct-callout .b b, .ct-callout .b strong {{color: {TEXT};}}
.ct-legend {{font-size: 0.8rem; color: {TEXT_MUTED}; display: flex; gap: 0.9rem; flex-wrap: wrap;
  margin: 0.3rem 0 0.4rem;}}
.ct-legend span {{display: inline-flex; align-items: center; gap: 0.35rem;}}
.ct-legend i {{width: 9px; height: 9px; border-radius: 50%; display: inline-block;}}
.ct-legend em {{font-style: normal; font-weight: 700;}}
.ct-ledger {{border: 1px solid {BORDER}; border-radius: 0.6rem; background: {CARD}; overflow: hidden;}}
.ct-ledger .row {{display: grid; grid-template-columns: 1.4rem 1fr auto; gap: 0.7rem; align-items: start;
  padding: 0.7rem 1rem; border-bottom: 1px solid {BORDER_SOFT};}}
.ct-ledger .row:last-child {{border-bottom: none;}}
.ct-ledger .ic {{font-size: 0.95rem; line-height: 1.3rem;}}
.ct-ledger .t {{font-size: 0.86rem; color: {TEXT}; font-weight: 500;}}
.ct-ledger .d {{font-size: 0.78rem; color: {TEXT_FAINT}; margin-top: 0.1rem;}}
.ct-ledger .v {{font-size: 0.82rem; color: {TEXT_MUTED}; font-weight: 600; white-space: nowrap;
  font-variant-numeric: tabular-nums;}}
.ct-empty {{border: 1px dashed {BORDER}; border-radius: 0.6rem; padding: 1.6rem; text-align: center;
  color: {TEXT_FAINT}; font-size: 0.88rem;}}
.ct-footer {{margin-top: 2.5rem; padding-top: 1rem; border-top: 1px solid {BORDER_SOFT};
  font-size: 0.76rem; color: {TEXT_FAINT}; line-height: 1.6;}}
.ct-side-card {{border: 1px solid {BORDER}; border-radius: 0.6rem; padding: 0.7rem 0.8rem; background: {BG};
  font-size: 0.78rem; color: {TEXT_MUTED}; line-height: 1.5;}}
.ct-side-card b {{color: {TEXT};}}

/* ---------- responsive */
@media (max-width: 900px) {{
  .block-container {{padding-left: 1rem; padding-right: 1rem; padding-top: 3.2rem;}}
  .ct-title {{font-size: 1.4rem;}}
  .ct-stat .val {{font-size: 1.35rem;}}
}}
</style>
"""

# Icon-only sidebar: shrink to a rail, keep the nav icons, hide labels and the workspace panel.
COMPACT_CSS = f"""
<style>
section[data-testid="stSidebar"] {{width: 76px !important; min-width: 76px !important;}}
section[data-testid="stSidebar"] > div {{width: 76px !important;}}
[data-testid="stSidebarNavLink"] {{justify-content: center; padding: 0.5rem 0;}}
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

# Unselected radio circles are near-invisible on the dark sidebar without this.
CSS = CSS.replace("</style>", """
div[role="radiogroup"] label div:first-child {border-color: #475569;}
</style>""", 1)
