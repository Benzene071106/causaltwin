"""CausalTwin Streamlit app: entrypoint, theme and sidebar navigation.

Five pages in views/ (Diagnosis is the main page); their tabs render views/sections/. Shared data access and the live
twin computations are in ctui/data.py; the design system is in ctui/theme.py and
ctui/components.py. Heavy work (PCMCI, bootstrap, sliding windows) is precomputed
by scripts/ into results/. The app fits the small linear twin and answers what-if
questions live.
"""
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="CausalTwin · causal digital twin", page_icon=str(ROOT / "assets" / "mark.svg"),
                   layout="wide", initial_sidebar_state="auto",
                   menu_items={"About": "CausalTwin: SNH'26 AI track, problem SNH-AI-01."})

from ctui import components as C  # noqa: E402
from ctui import data as D  # noqa: E402
from ctui import theme  # noqa: E402
from ctui import assistant_ui  # noqa: E402

st.markdown(theme.CSS, unsafe_allow_html=True)

# The operating regime is chosen once in the sidebar and shared by every page. Re-assigning
# the key keeps the choice alive while the widget is hidden (icon-only sidebar).
st.session_state["regime"] = st.session_state.get("regime", 0)
st.session_state["compact"] = st.session_state.get("compact", False)
if st.session_state["compact"]:
    st.markdown(theme.COMPACT_CSS, unsafe_allow_html=True)

st.logo(str(ROOT / "assets" / "logo.svg"), icon_image=str(ROOT / "assets" / "mark.svg"), size="large")


def page(path, title, icon, default=False):
    return st.Page(str(ROOT / "views" / path), title=title, icon=f":material/{icon}:", default=default)


# Five pages. Diagnosis (problem -> why -> how to fix) is the main page; everything else sits
# in tabs inside the other four.
PAGES = [
    page("diagnosis.py", "Diagnosis", "stethoscope", default=True),
    page("causes.py", "Causes", "hub"),
    page("simulate.py", "Simulate & fix", "tune"),
    page("evidence.py", "Evidence", "verified"),
    page("data.py", "Data", "database"),
]
nav = st.navigation(PAGES, position="sidebar", expanded=True)

with st.sidebar:
    if st.session_state["compact"]:
        if st.button(":material/left_panel_open:", help="Show labels and workspace",
                     key="expand_sidebar"):
            st.session_state["compact"] = False
            st.rerun()
    else:
        st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown("<div class='ct-eyebrow' style='margin-bottom:0.1rem'>Workspace</div>",
                        unsafe_allow_html=True)
            st.radio("Operating regime", [0, 1], format_func=lambda i: D.REGIME_SHORT[i], key="regime",
                     help="Every page on the simulated machine uses this regime. At t = 2000 the coolant "
                          "loses half its effect and spindle speed starts heating the motor.")
            with st.popover("Method & data", icon=":material/info:", width="stretch"):
                st.markdown("**Method**")
                st.caption("PCMCI with partial-correlation tests (tigramite), max lag 3, α = 0.01; 100 "
                           "block-bootstrap resamples; linear structural causal model; smallest-fix "
                           "search over ±30%. The causal engine runs on a CPU with no LLM. "
                           "The optional Twin Analyst assistant uses a language model (Gemini or Claude) only to choose which twin "
                           "computations to run and to word the answer; every number it gives is checked "
                           "against those results.")
                st.markdown("**Data**")
                st.caption("Simulated machine (ground truth known), AI4I 2020 (UCI, CC BY 4.0), "
                           "Tennessee Eastman Process benchmark (Braatz group data).")
                st.caption("Built from scratch for SNH’26, 1–6 Dec 2026.")
        c1, c2 = st.columns([4, 1], vertical_alignment="center")
        c1.markdown("<span style='font-size:0.78rem;color:#646C7D'>"
                    "<a href='https://github.com/Benzene071106/causaltwin' target='_blank'>"
                    "Source code ↗</a></span>", unsafe_allow_html=True)
        if c2.button(":material/left_panel_close:", help="Icon-only sidebar",
                     key="collapse_sidebar"):
            st.session_state["compact"] = True
            st.rerun()


def _status():
    """Twin status strip on every page: live numbers for the selected regime, nothing hard-coded."""
    R = D.regime()
    _, truth, disc, _, _ = D.load()
    _, _, seg = D.fitted_twin(R)
    p = D.baseline_risk(R)
    n_fail = int(seg["failure"].sum())
    trusted = sum(1 for e in disc["regimes"][R]["bootstrap_confidence"]
                  if e["confidence"] >= 0.9 and not e["self_lag"])
    H = D.headline()
    C.status_bar(brand="Simulated spindle", cells=[
                ("Regime", D.REGIME_SHORT[R].split(" · ")[1], "warn" if R else "good"),
        ("Failure risk", f"{100 * p:.1f}% / step", "bad" if p >= 0.1 else "warn"),
        ("Failures", f"{n_fail:,} in period", ""),
        ("Causal links", f"{trusted} trusted", "accent"),
        ("Twin vs plant", f"±{H['max_err_pts']:.1f} pts max", "good"),
        ("Change alarm", "fired at t≈2000" if R else "quiet", "warn" if R else "good"),
    ])


_status()
nav.run()
assistant_ui.floating_button()
C.footer()
