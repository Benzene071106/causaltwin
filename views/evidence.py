"""Evidence: how well the method works, measured against baselines and benchmarks."""
import streamlit as st

from ctui import components as C

C.page_header("Evidence", "Evidence",
              "How far the diagnosis can be trusted: head-to-head tests against the usual methods, the "
              "experiment planner for when the data cannot decide, and an industrial benchmark.")
t1, t2, t3 = st.tabs([":material/leaderboard: Benchmark", ":material/science: Next experiment",
                      ":material/factory: Tennessee Eastman"])
with t1:
    C.run_section("benchmark")
with t2:
    C.run_section("experiment")
with t3:
    C.run_section("data_tep")
