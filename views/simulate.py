"""Simulate & fix: try any setpoint change, or let the engine find the smallest fix for a target."""
import streamlit as st

from ctui import components as C
from ctui import data as D

C.page_header("Simulate & fix", "Simulate & fix",
              "Test a change on the causal twin before touching the machine, or set a target and let the "
              "engine find the smallest change that reaches it.",
              badges=[(D.REGIME_SHORT[D.regime()], "accent")])
t1, t2 = st.tabs([":material/tune: What-if", ":material/recommend: Smallest fix for a target"])
with t1:
    C.run_section("what_if")
with t2:
    C.run_section("recommendation")
