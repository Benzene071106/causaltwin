# CausalTwin

**SNH'26 · AI track · SNH-AI-01 (CausalTwin).** Built from scratch during the hackathon window, starting 1 Dec 2026 (see the first commit).

Predictive models say *"this machine will fail, 82%"*. CausalTwin answers the next two questions: **why**, and **what is the smallest change that stops it**. Correlated sensors are not causes, so it learns a causal graph from time-series data, separates real causes from look-alikes, simulates interventions, and recommends the smallest fix.

> Example output (target format from the problem statement): *"Reducing parameter X by 7% is predicted to reduce failure probability by Y%, while changing parameter Z produces negligible improvement."*

## Expected outputs (named after the problem statement)

| # | Output | Status |
|---|--------|--------|
| 1 | Causal AI engine | done: PCMCI + ParCorr, scored vs. truth, beats correlation and Granger |
| 2 | Dynamic causal graph | done: 13 sliding windows, catches the new link at the regime change |
| 3 | What-if simulator | done: live, with a one-click check in the simulator |
| 4 | Intervention recommendation engine | done: smallest % setpoint change for a target risk cut |
| 5 | Confidence / explanation layer | done: bootstrap link confidence, causal-path explanations |
| 6 | Demo data | done (simulator with ground truth) |

## Data

- **Simulated machine (`data/`)**: **SIMULATED** data from `causaltwin/simulator.py`, with its true causal graph in `data/truth.json`. It has an observed confounder (`ambient_temp`), a decoy sensor (`fan_current`, correlated with the KPI but with no causal effect), an unrelated sensor, and a regime change at t = 2000.
- **AI4I 2020 Predictive Maintenance** (real, UCI, CC BY 4.0, `data/ai4i2020.csv`): it has no time axis, so it is used as a non-temporal **rule twin**. Its documented generator says which physical thresholds cause each failure mode, so it gives real data with a known mechanism. Row and failure-mode counts are checked against the published ones on load.

## Results on real data (AI4I 2020)

`python scripts/ai4i_twin.py` writes `results/ai4i.json`.

- Learned failure thresholds vs. the published mechanism: heat dissipation 8.60 K / 1380 rpm (exact), power 3496 / 9001 W (published 3500 / 9000), overstrain L 10,999 (11,000), M 12,129 (12,000), H 12,554 (13,000; only 2 failures). The thresholds are learned with each failure mode's label, on physically meaningful features (temperature difference, power, wear × torque).
- 287 machines sit inside a learned failure region, and all 287 actually failed.
- Smallest fix within ±30% speed/torque found for 282 of 287. Checked against the **published** rules, all 282 fixes work. Median total change: 5%.
- 144 of those fixes need speed or torque to go **up**. A correlation-driven rule ("torque correlates with failure, so reduce torque 10%") fixes only 109 of 287, and 0 of the 31 low-power machines.

## Run

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements-pipeline.txt -r requirements-dev.txt   # app only: requirements.txt
python scripts/day1_generate.py      # simulated data + naive baseline
python scripts/day2_discovery.py 100 # PCMCI + bootstrap (about 2.5 min)
python scripts/day3_twin.py          # twin, what-if, smallest fix, simulator check
python scripts/day4_dynamic.py       # sliding-window dynamic graph (about 20 s)
python scripts/ai4i_twin.py          # real data: learned rules + smallest fixes (< 1 s)
streamlit run app.py                 # the app reads results/ precomputed above
pytest -q
```

## Disclosure

- Libraries: numpy, pandas, scipy, tigramite, statsmodels, streamlit, plotly, matplotlib, joblib, numba, pytest.
- Datasets: own simulator (simulated, labelled as such); AI4I 2020 (UCI, CC BY 4.0).
- AI coding assistants: Claude (Anthropic) was used to help write code and documentation.

## License

MIT
