# CausalTwin

**SNH'26 · AI track · SNH-AI-01 (CausalTwin).** Built from scratch during the hackathon window, starting 1 Dec 2026 (see the first commit).

Predictive models say *"this machine will fail, 82%"*. CausalTwin answers the next two questions: **why**, and **what is the smallest change that stops it**. Correlated sensors are not causes, so it learns a causal graph from time-series data, separates real causes from look-alikes, simulates interventions, and recommends the smallest fix.

> Example output (target format from the problem statement): *"Reducing parameter X by 7% is predicted to reduce failure probability by Y%, while changing parameter Z produces negligible improvement."*

## Expected outputs (named after the problem statement)

| # | Output | Status |
|---|--------|--------|
| 1 | Causal AI engine | in progress (PCMCI + ParCorr) |
| 2 | Dynamic causal graph | planned |
| 3 | What-if simulator | planned |
| 4 | Intervention recommendation engine | planned |
| 5 | Confidence / explanation layer | planned |
| 6 | Demo data | done (simulator with ground truth) |

## Data

- **Simulated machine (`data/`)**: **SIMULATED** data from `causaltwin/simulator.py`, with its true causal graph in `data/truth.json`. It has an observed confounder (`ambient_temp`), a decoy sensor (`fan_current`, correlated with the KPI but with no causal effect), an unrelated sensor, and a regime change at t = 2000.
- **AI4I 2020 Predictive Maintenance** (UCI, CC BY 4.0): planned, used as a non-temporal rule twin.

## Run

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
python scripts/day1_generate.py   # data + naive baseline
pytest -q
```

## Disclosure

- Libraries: numpy, pandas, scipy, tigramite, statsmodels, streamlit, plotly, networkx, matplotlib, joblib, numba, pytest.
- Datasets: own simulator (simulated, labelled as such); AI4I 2020 (UCI, CC BY 4.0).
- AI coding assistants: Claude (Anthropic) was used to help write code and documentation.

## License

MIT
