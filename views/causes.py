"""Causes: the causal graph, how it changes over time, and single failures explained."""
import streamlit as st

from ctui import components as C
from ctui import data as D

C.page_header("Causes", "Root causes",
              "The cause-and-effect graph the engine learned from the sensor data, how it changes when the "
              "machine changes, and why each individual failure happened.",
              badges=[(D.REGIME_SHORT[D.regime()], "accent")])
t1, t2, t3 = st.tabs([":material/hub: Causal graph", ":material/manage_search: Explain a failure",
                      ":material/timeline: Changes over time"])
with t1:
    C.run_section("discovery")
with t2:
    C.run_section("explain")
with t3:
    C.run_section("dynamic")
