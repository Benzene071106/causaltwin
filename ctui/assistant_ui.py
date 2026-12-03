"""Twin Analyst chat panel: a dialog opened from the sidebar on every page.

The engine is ctui/assistant.py. This file only renders the chat, the per-answer trace
("How I got this") and the number check, using the existing theme tokens."""
from __future__ import annotations

import html

import streamlit as st

from ctui import assistant as A
from ctui import data as D
from ctui import theme

_TOOL_LABEL = {
    "get_risk_overview": "Read current failure risk",
    "get_causes": "Ranked the causes",
    "simulate_change": "Simulated the change",
    "find_smallest_fix": "Searched for the smallest fix",
    "get_drift_status": "Checked the change alarm",
    "get_next_experiment": "Read the experiment results",
    "explain_recent_failure": "Explained the last failure",
}

CSS = f"""
<style>
.ct-ask-mode {{display:flex; gap:0.5rem; align-items:center; flex-wrap:wrap; font-size:0.8rem;
  color:{theme.TEXT_MUTED}; margin:-0.4rem 0 0.6rem;}}
.ct-ask-meta {{display:flex; gap:0.4rem; flex-wrap:wrap; margin:0.35rem 0 0.1rem;}}
.ct-ask-note {{font-size:0.78rem; color:{theme.WARN}; margin-top:0.3rem; line-height:1.45;}}
.ct-ask-step {{font-size:0.8rem; color:{theme.TEXT_MUTED}; margin:0.2rem 0 0.1rem;}}
.ct-ask-step b {{color:{theme.TEXT}; font-weight:600;}}
.ct-ask-step code {{font-size:0.74rem;}}
div[data-testid="stDialog"] div[data-testid="stChatMessage"] {{background:{theme.CARD};
  border:1px solid {theme.BORDER}; border-radius:0.6rem; padding:0.7rem 0.9rem;}}
div[data-testid="stDialog"] div[data-testid="stChatMessage"]:has(.ct-ask-u) {{background:transparent;
  border-color:transparent; padding-top:0.2rem; padding-bottom:0.2rem;}}
.ct-ask-u {{color:{theme.TEXT}; font-weight:500;}}
</style>
"""


@st.cache_resource
def _limiter() -> A.RateLimiter:
    return A.RateLimiter()


@st.cache_resource
def _shared_cache() -> dict:
    """First-turn answers reused across sessions (the suggested questions cost one API call each)."""
    return {}


def _badge(text: str, tone: str = "") -> str:
    return f"<span class='ct-badge {tone}'>{html.escape(text)}</span>"


def _user(text: str):
    st.markdown(f"<span class='ct-ask-u'>{html.escape(text)}</span>", unsafe_allow_html=True)


def _render_answer(m: dict):
    st.markdown(m["text"])
    meta = [_badge(f"AI answer · {_model_label(m.get('model', ''))}" if m["mode"] == "ai" else "Template answer",
                   "accent" if m["mode"] == "ai" else "")]
    n = len(m["trace"])
    if m["checked"]:
        if m["unverified"]:
            meta.append(_badge(f"{len(m['unverified'])} of {m['checked']} numbers not found in the twin's results",
                               "warn"))
        elif not m.get("on_topic", True):
            meta.append(_badge("Numbers are the twin's, but this may not answer your question", "warn"))
        else:
            meta.append(_badge(f"All {m['checked']} numbers checked against the twin", "good"))
    meta.append(_badge(D.REGIME_SHORT[m["regime"]]))
    st.markdown(f"<div class='ct-ask-meta'>{''.join(meta)}</div>", unsafe_allow_html=True)
    if m["unverified"]:
        st.markdown(f"<div class='ct-ask-note'>Not found in any tool result: "
                    f"{html.escape(', '.join(m['unverified']))}. Treat these as unverified.</div>",
                    unsafe_allow_html=True)
    if m.get("note"):
        st.markdown(f"<div class='ct-ask-note'>{html.escape(m['note'])}</div>", unsafe_allow_html=True)
    if n:
        with st.expander(f"How I got this ({n} tool call{'s' if n != 1 else ''})", icon=":material/account_tree:"):
            for i, step in enumerate(m["trace"], 1):
                args = ", ".join(f"{k}={v}" for k, v in (step["input"] or {}).items())
                st.markdown(f"<div class='ct-ask-step'>{i}. <b>{_TOOL_LABEL.get(step['tool'], step['tool'])}</b> "
                            f"<code>{html.escape(step['tool'])}({html.escape(args)})</code></div>",
                            unsafe_allow_html=True)
                st.json(step["output"], expanded=False)
            st.caption("Each tool calls the fitted causal twin or reads results/ in the repository. "
                       "Nothing in the answer comes from anywhere else.")


def _model_label(model: str) -> str:
    if model.startswith("gemini"):
        return f"Gemini ({model})"
    return "Claude" if model.startswith("claude") or not model else model


@st.dialog("Twin Analyst", width="large")
def ask_dialog():
    st.markdown(CSS, unsafe_allow_html=True)
    ai = A.api_key() is not None
    who = A.provider_label()
    mode = (_badge(f"{who} + 7 twin tools", "accent") if ai else _badge("Template mode", "warn"))
    privacy = (" Free-tier Gemini: Google may use questions to improve its products, so don't type anything "
               "private." if A.provider() == "gemini" else "")
    expl = (f"{who} chooses which twin computations to run and writes the answer from their results.{privacy}"
            if ai else "No language model is configured on this server, so answers use fixed templates. "
                       "The numbers still come from the twin.")
    st.markdown(f"<div class='ct-ask-mode'>{mode}<span>{html.escape(expl)} Every number is checked against "
                f"the tool results.</span></div>", unsafe_allow_html=True)

    hist = st.session_state.setdefault("ask_history", [])
    box = st.container()
    with box:
        for m in hist:
            with st.chat_message("user" if m["role"] == "user" else "assistant",
                                 avatar=":material/person:" if m["role"] == "user" else ":material/hub:"):
                if m["role"] == "user":
                    _user(m["text"])
                else:
                    _render_answer(m)

    q, preset = None, False
    if not hist:
        st.caption("Try one of these (instant answers from fixed templates), or type your own question below.")
        cols = st.columns(2)
        for i, s in enumerate(A.SUGGESTIONS):
            if cols[i % 2].button(s, key=f"ask_sugg_{i}", width="stretch"):
                q, preset = s, True
    typed = st.chat_input("Ask about risk, causes, a what-if (e.g. “What if I cut load by 10%?”)",
                          max_chars=A.MAX_QUESTION_CHARS, key="ask_input")
    if typed:
        q, preset = typed, False
    if hist and st.button("Clear chat", icon=":material/delete_sweep:", key="ask_clear", type="tertiary"):
        st.session_state["ask_history"] = []
        st.rerun(scope="fragment")
    if not q:
        return

    regime = D.regime()
    with box:
        with st.chat_message("user", avatar=":material/person:"):
            _user(q)
        with st.chat_message("assistant", avatar=":material/hub:"):
            with st.status("Asking the twin…", expanded=False) as status:
                def on_tool(name, _inp):
                    status.update(label=f"{_TOOL_LABEL.get(name, name)}…")
                past = [{"q": hist[i]["text"], "a": hist[i + 1]["text"]}
                        for i in range(0, len(hist) - 1, 2) if hist[i + 1].get("mode") == "ai"]
                # suggested questions answer instantly from the template: no model call, nothing to time out
                a = (A.template_answer(q, regime, note=A.PRESET_NOTE) if preset else
                     A.answer(q, regime, st.session_state, _limiter(), history=past, on_tool=on_tool,
                              cache=_shared_cache()))
                status.update(label="Done", state="complete")
    hist.append({"role": "user", "text": q})
    hist.append({"role": "assistant", "regime": regime, **a.to_dict()})
    st.rerun(scope="fragment")


FAB_CSS = f"""
<style>
.st-key-ask_fab {{position: fixed; right: 1.6rem; bottom: 1.4rem; z-index: 1000; width: auto !important;}}
.st-key-ask_fab button {{border-radius: 999px; padding: 0.6rem 1.15rem; font-weight: 600;
  box-shadow: 0 8px 28px rgba(99,102,241,0.45), 0 0 0 1px rgba(129,140,248,0.5);}}
.st-key-ask_fab button:hover {{transform: translateY(-1px);}}
@media (max-width: 900px) {{.st-key-ask_fab {{right: 1rem; bottom: 1rem;}}}}
</style>
"""


def floating_button():
    """A floating 'Twin Analyst' button at the bottom right of every page (desktop and phone)."""
    st.markdown(FAB_CSS, unsafe_allow_html=True)
    if st.button("Twin Analyst", icon=":material/forum:", type="primary", key="ask_fab"):
        ask_dialog()
