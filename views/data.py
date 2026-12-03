"""Data: the datasets the twin is learned from."""
import streamlit as st

from ctui import components as C

C.page_header("Data", "Data",
              "Bring your own sensors and event log, watch the twin update live, or explore the data behind "
              "every page: a simulated machine whose true causes are known, and the synthetic AI4I 2020 dataset.")
t0, tl, t1, t2 = st.tabs([":material/upload_file: Your data & events", ":material/monitor_heart: Live monitor",
                          ":material/precision_manufacturing: Simulated machine",
                          ":material/database: AI4I 2020 · synthetic"])
with t0:
    C.run_section("your_data")
with tl:
    C.run_section("live")
with t1:
    C.run_section("data_sim")
with t2:
    C.run_section("data_ai4i")
