"""CausalTwin Streamlit app: entrypoint, theme and sidebar navigation.

Each feature lives on its own page in views/. Shared data access and the live
twin computations are in ctui/data.py; the design system is in ctui/theme.py and
ctui/components.py. Heavy work (PCMCI, bootstrap, sliding windows) is precomputed
by scripts/ into results/. The app fits the small linear twin and answers what-if
questions live.
"""
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="CausalTwin · causal digital twin", page_icon=str(ROOT / "assets" / "mark.svg"),
                   layout="wide", initial_sidebar_state="expanded",
                   menu_items={"About": "CausalTwin: SNH'26 AI track, problem SNH-AI-01."})

from ctui import components as C  # noqa: E402
from ctui import data as D  # noqa: E402
from ctui import theme  # noqa: E402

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


PAGES = {
    "Overview": [
        page("dashboard.py", "Dashboard", "space_dashboard", default=True),
        page("action_plan.py", "Action plan", "task_alt"),
    ],
    "Causal engine": [
        page("discovery.py", "Causal discovery", "hub"),
        page("dynamic.py", "Dynamic graph & alarm", "timeline"),
    ],
    "Decide": [
        page("what_if.py", "What-if simulator", "tune"),
        page("recommendation.py", "Smallest fix", "recommend"),
    ],
    "Trust": [
        page("explain.py", "Explain a failure", "manage_search"),
        page("experiment.py", "Next experiment", "science"),
    ],
    "Data": [
        page("data_sim.py", "Simulated machine", "precision_manufacturing"),
        page("data_ai4i.py", "AI4I 2020 · real", "database"),
        page("data_tep.py", "Tennessee Eastman", "factory"),
    ],
}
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
                           "search over ±30%. Everything runs on a CPU, no LLM.")
                st.markdown("**Data**")
                st.caption("Simulated machine (ground truth known), AI4I 2020 (UCI, CC BY 4.0), "
                           "Tennessee Eastman Process benchmark (Braatz group data).")
                st.caption("Built from scratch for SNH’26, 1–6 Dec 2026.")
        c1, c2 = st.columns([4, 1], vertical_alignment="center")
        c1.markdown("<span style='font-size:0.78rem;color:#64748B'>"
                    "<a href='https://github.com/Benzene071106/causaltwin' target='_blank'>"
                    "Source code ↗</a></span>", unsafe_allow_html=True)
        if c2.button(":material/left_panel_close:", help="Icon-only sidebar",
                     key="collapse_sidebar"):
            st.session_state["compact"] = True
            st.rerun()

nav.run()
C.footer()
