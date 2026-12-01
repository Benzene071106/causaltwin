# CausalTwin

**Live demo:** https://causaltwin.onrender.com (free hosting: after 15 idle minutes the first load takes about 1–2 minutes while it wakes up)

**SNH'26 · AI track · Problem SNH-AI-01 (CausalTwin).** Built from scratch during the hackathon, starting 1 Dec 2026. The repository history starts on that date.

Predictive-maintenance models say *"this machine will fail, 82%"*. Operators then ask two more questions: **why**, and **what is the smallest change that stops it?** A sensor that rises with failures is not necessarily a cause, and "fixing" it does nothing. CausalTwin learns a cause-and-effect graph from sensor time series, separates real causes from look-alikes, simulates interventions, and recommends the smallest fix in the format the problem statement asks for:

> *"Reducing load by 10.0% is predicted to reduce failure probability by 50% (18.9% → 9.4%), while changing fan current produces negligible improvement."*
> (actual output on the simulated machine, regime 1)

## Headline results

| | Correlation | Granger | **CausalTwin** |
|---|---|---|---|
| Flags the decoy sensor as a cause of the KPI (simulated, both regimes) | yes | yes | **no** |
| Causal graph vs. ground truth, bootstrap-stable links (regime 1 / regime 2) | n/a | n/a | **precision 1.00 / 1.00, recall 1.00 / 1.00** |
| Recommended fix, predicted vs. actually simulated failure reduction | n/a | n/a | **within 3 points** |
| AI4I 2020 (real): at-risk machines fixed, checked on the published failure rules | 109 / 287 ("reduce torque 10%") | n/a | **282 / 287** |

Every number in this README comes from `results/*.json`, which the scripts below regenerate.

## The six expected outputs

Each output in the problem statement has its own tab in the app and its own module.

| # | Output (problem statement) | App tab | Code |
|---|---|---|---|
| 1 | Causal AI engine | 1 · Causal AI engine | `causaltwin/discovery.py`, `causaltwin/baselines.py` |
| 2 | Dynamic causal graph | 2 · Dynamic causal graph | `causaltwin/dynamic.py` |
| 3 | What-if simulator | 3 · What-if simulator | `causaltwin/twin.py` (`what_if`) |
| 4 | Intervention recommendation engine | 4 · Intervention recommendation engine | `causaltwin/twin.py` (`smallest_fix`) |
| 5 | Confidence / explanation layer | 5 · Confidence & explanation | `discovery.bootstrap_confidence`, `twin.explain` |
| 6 | Demo data | 6 · Demo data | `causaltwin/simulator.py`, `causaltwin/ai4i.py` |

## Architecture

```mermaid
flowchart LR
    subgraph offline["Offline (scripts/)"]
        S["Simulator<br/>known causal graph<br/>confounder, decoy, regime change"] --> D["PCMCI + ParCorr<br/>lagged discovery"]
        D --> B["Block bootstrap ×100<br/>link confidence"]
        D --> W["Sliding windows ×13<br/>dynamic graph"]
        S --> BL["Baselines<br/>lagged correlation, Granger"]
        A["AI4I 2020 (real)"] --> R["Learn failure thresholds<br/>check vs published rules"]
    end
    subgraph twin["Causal twin (live in the app)"]
        B --> F["Fit linear SCM<br/>on stable graph"]
        F --> L["Logistic failure model"]
        L --> WI["What-if:<br/>shift a setpoint"]
        WI --> SF["Smallest-fix search"]
        SF --> X["Explanation:<br/>causal paths"]
    end
    SF --> V["Verify: re-run the simulator<br/>with the same noise"]
    R --> RF["Smallest fix per machine<br/>verified on published rules"]
```

## How it works

1. **Simulated machine with a known answer.** `causaltwin/simulator.py` generates 3,000 steps of 9 sensors from a linear lagged structural causal model that we wrote ourselves, saved in `data/truth.json`. It contains traps: `ambient_temp` drives both the motor (a real path to failure) and `fan_current` (a **decoy** that correlates with the KPI and even moves before it, but has no effect). `lube_pressure` is pure noise. At t = 2000 the coolant loses half its effect and a new link, `spindle_speed → motor_temp`, appears.
2. **Causal discovery.** PCMCI with partial-correlation tests (tigramite), max lag 3, α = 0.01. It tests whether each lagged link survives conditioning on the other variables' pasts, so the confounder explains the decoy away. One piece of background knowledge is given: ambient temperature and the three operator setpoints are *exogenous* (set by the weather or the operator), so they may depend only on their own past. The stress test below shows why this matters.
3. **Confidence.** 100 block-bootstrap resamples (block length 10). A link is trusted when it appears in at least 90% of them. The 90% threshold was fixed in advance; it is tigramite's default confidence level.
4. **Dynamic graph.** PCMCI on 13 windows of 600 steps (step 200). A link is shown only if it also appears in a neighbouring window, which filters out one-off flickers.
5. **Twin.** An ordinary-least-squares linear SCM is fitted on the trusted graph, plus a logistic model of P(failure | KPI) learned from the data. A setpoint change is a sustained *shift* of its level. Its long-run effect on the KPI comes from the steady state of the fitted lag system, (I − A)⁻¹.
6. **Smallest fix.** For each actionable setpoint, the search finds the smallest % change of its physical value that reaches the target cut in failure probability. Changing the decoy is reported as negligible.
7. **Verification.** Every recommendation is applied to the simulator itself, with the same random noise, and the real change in failure probability is compared with the prediction.
8. **Real data.** AI4I 2020 has no time axis, so it is used as a non-temporal *rule twin* (details below).

## Results: simulated machine (ground truth known)

Discovery, `python scripts/day2_discovery.py 100` → `results/discovery.json`:

| Regime | Single PCMCI run (P / R / F1) | Bootstrap-stable graph (P / R / SHD) | KPI parents found | Decoy flagged by correlation / Granger / PCMCI |
|---|---|---|---|---|
| 1: healthy coolant (t 0–2000) | 0.80 / 1.00 / 0.89 | 1.00 / 1.00 / 0 | motor_temp, vibration (= truth) | yes / yes / **no** |
| 2: degraded coolant (t 2000–3000) | 0.90 / 1.00 / 0.95 | 1.00 / 1.00 / 0 | motor_temp, vibration (= truth) | yes / yes / **no** |

Recommendations, `python scripts/day3_twin.py` → `results/recommendations.json` (target: halve failure probability):

| Regime | Setpoint | Smallest change | Predicted cut | Cut when re-run in simulator |
|---|---|---|---|---|
| 1 | load | −10.0% | 50.3% | 52.3% |
| 1 | coolant_flow | +12.0% | 50.1% | 50.7% |
| 1 | spindle_speed | −13.5% | 50.1% | 50.0% |
| 1 | fan_current (decoy) | +30% (max) | 0.0% | 0.0% |
| 2 | spindle_speed | −9.5% | 51.2% | 53.7% |
| 2 | load | −13.0% | 50.6% | 50.3% |
| 2 | coolant_flow | +30% (max, target not reached) | 44.9% | 47.3% |
| 2 | fan_current (decoy) | +30% (max) | 0.0% | 0.0% |

After the regime change the best lever switches from load to spindle speed, and coolant can no longer reach the target. The twin picks this up from the data alone.

Dynamic graph, `python scripts/day4_dynamic.py` → `results/dynamic.json`: recall 1.00 in every window inside a single regime (precision 0.80–1.00). The new `spindle_speed → motor_temp` link appears in the first window that overlaps regime 2 and in none before it.

## Results: real data (AI4I 2020)

AI4I 2020 Predictive Maintenance (UCI, CC BY 4.0): 10,000 machines, 339 failures. Its documented generator states which physical thresholds cause each failure mode, so the true mechanism is known. Row and failure-mode counts are checked against the published ones on load. `python scripts/ai4i_twin.py` → `results/ai4i.json`.

| Failure rule | Published | Learned from data |
|---|---|---|
| Heat dissipation: temperature difference (K) | 8.6 | 8.60 |
| Heat dissipation: rotational speed (rpm) | 1380 | 1380 |
| Power too low / too high (W) | 3500 / 9000 | 3496 / 9001 |
| Overstrain, type L / M / H (min·Nm) | 11000 / 12000 / 13000 | 10,999 / 12,129 / 12,554 |

- 287 machines sit inside a learned failure region, and all 287 actually failed.
- A smallest speed/torque fix within ±30% exists for 282 of them. All 282 clear the **published** rules, not just the learned ones. Median total change: 5%.
- 144 of the fixes need speed or torque to go **up**. Torque has the highest correlation with failure, so a correlation-driven rule says "reduce torque". Applied as "reduce torque 10%", it fixes 109 of 287, and none of the 31 low-power machines.

## Stress tests

`python scripts/stress_method.py` → `results/stress_method.json` reruns the whole method on fresh simulated machines: 20 random seeds with 2,000 steps, 10 seeds each with only 500 and 300 steps, and 10 seeds with double sensor noise. Each recommended fix is applied to that simulator and the real cut in failure probability is compared with the predicted one.

| Setting | Decoy rejected | True causes found | Correlation flags decoy | Fix error, mean / max (pts) |
|---|---|---|---|---|
| 2,000 steps | 19 / 20 | 20 / 20 | 20 / 20 | 0.9 / 3.0 |
| 500 steps | 10 / 10 | 10 / 10 | 10 / 10 | 2.9 / 5.9 |
| 300 steps | 10 / 10 | 10 / 10 | 10 / 10 | 3.5 / 8.3 |
| 2,000 steps, double noise | 9 / 10 | 10 / 10 | 10 / 10 | 1.3 / 2.7 |

**Bug the stress test found, and the fix.** The first version had no background knowledge. On short data it sometimes found a false link *into* ambient temperature (for example `load → ambient_temp`). Ambient temperature is very persistent, so the fitted twin amplified that small false link, and for seed 5 with 500 steps it recommended *raising* load by 12%. Applied to the simulator, that would have made failures 55% more likely. Before the fix the fix error with 500 / 300 steps was 17.1 / 18.8 pts on average and up to 106 / 121 pts. Declaring the exogenous variables removed every wrong-direction recommendation (0 of 50 runs now). `tests/test_regressions.py` locks this in.

When the decoy is accepted (1 run at 2,000 steps, 1 with double noise), its fitted effect on the KPI is at most 0.02, so the twin still reports changing it as negligible.

**App.** Every control was driven through Streamlit's test runner: every window, 81 what-if combinations per regime, the simulator check, every target from 10% to 80%, and all 282 AI4I machines (about 540 reruns, 0 errors, about 0.2 s each). A load test with 30 browser sessions at once on a 4-core machine also finished with 0 errors.

## Limits (read before judging)

- **Linear and lagged only.** ParCorr assumes linear dependence. Non-linear effects would need a different test (for example CMIknn), which is much slower.
- **Hidden confounders.** PCMCI assumes all common causes are measured. The confounder here is observed on purpose. An unmeasured one could still create a false link.
- **The decoy is not fully dead in regime 2.** With only 1,000 steps, `fan_current → bearing_stress` (lag 2) appears in 57% of bootstrap resamples. That is below the 90% trust threshold, so it is excluded, but it is not zero. In regime 1 its highest frequency is 23%.
- **The simulator is ours.** It shows the method recovers a known graph. It does not show the method works on every plant.
- **AI4I thresholds are learned with each failure mode's label,** on physically meaningful features (temperature difference, power, wear × torque). This recovers the mechanism from labelled data; it is not unsupervised discovery. Tool-wear failure is random within 200–240 min in the generator, so it has no single threshold. Overstrain for type H rests on only 2 failures.
- **Short data costs accuracy.** With 300 steps the fix error reaches 8 pts (table above). The trusted bootstrap graph needs more data than a single run.
- **Exogenous variables are declared by hand.** That is domain knowledge (an operator sets the load; the weather sets ambient temperature). A wrong declaration would hide real links into those variables.
- **Free hosting is slow.** The live demo runs on a free instance with a fraction of a CPU, so the first load after idle takes 1–2 minutes and many simultaneous visitors will queue.
- **Shift interventions.** A setpoint change moves the level and keeps the setpoint's natural fluctuation. A hard clamp would also remove that variance.

## Run it

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements-pipeline.txt -r requirements-dev.txt   # the app alone needs only requirements.txt
python scripts/day1_generate.py      # simulated data + naive baseline
python scripts/day2_discovery.py 100 # PCMCI + bootstrap (about 2.5 min on a laptop CPU)
python scripts/day3_twin.py          # twin, what-if, smallest fix, simulator check
python scripts/day4_dynamic.py       # sliding-window dynamic graph (about 20 s)
python scripts/ai4i_twin.py          # real data: learned rules + smallest fixes (< 1 s)
streamlit run app.py                 # the app reads the precomputed results/
python scripts/stress_method.py     # stress test, 50 simulated machines (about 80 s)
pytest -q                            # 10 tests
```

No GPU, no LLM, no external API. Everything runs on a CPU.

## Repository layout

```
app.py                     Streamlit app, one tab per expected output
causaltwin/simulator.py    simulated machine + ground truth
causaltwin/baselines.py    lagged correlation, pairwise Granger
causaltwin/discovery.py    PCMCI, bootstrap confidence, scoring vs truth
causaltwin/dynamic.py      sliding-window graph
causaltwin/twin.py         SCM fit, what-if, smallest fix, explanations
causaltwin/ai4i.py         AI4I rule twin
causaltwin/viz.py          graph drawing (colour-blind-safe palette)
scripts/                   reproducible pipeline that writes results/
data/                      simulated data, truth.json, ai4i2020.csv
results/                   every number shown in the app and this README
CHECKPOINTS.md             known-good states and how to roll back
```

## Disclosure

- **Libraries:** numpy, pandas, scipy, tigramite, statsmodels, streamlit, plotly, matplotlib, joblib, numba, pytest.
- **Datasets:** our own simulator (simulated data, labelled as such everywhere); AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, CC BY 4.0.
- **AI assistance:** Claude (Anthropic) was used as a coding assistant to help write code and documentation.

## License

MIT
