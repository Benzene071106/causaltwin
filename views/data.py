"""Data: the datasets the twin is learned from."""
import streamlit as st

from ctui import components as C

C.page_header("Data", "Data",
              "The data behind every page: a simulated machine whose true causes are known, and the real "
              "AI4I 2020 dataset.")
t1, t2 = st.tabs([":material/precision_manufacturing: Simulated machine", ":material/database: AI4I 2020 · real"])
with t1:
    C.run_section("data_sim")
with t2:
    C.run_section("data_ai4i")
