# Checkpoints

Each checkpoint is a pushed branch named `checkpoint/...` on a state that was run and verified.
Never commit to a checkpoint branch; it only marks a known-good commit. If later
work breaks, go back to the nearest checkpoint instead of debugging under time pressure.

| Tag | Date (IST) | What works at this tag | Verified by |
|-----|-----------|------------------------|-------------|
| `checkpoint/day1-simulator` | 1 Dec | Simulator with ground truth (`data/truth.json`), naive lagged-correlation baseline flags the decoy | `python scripts/day1_generate.py`, `pytest` |
| `checkpoint/day2-discovery` | 1 Dec | PCMCI per regime scored vs truth; bootstrap B=100: edges with confidence >= 0.9 equal the true graph in both regimes; Granger + correlation flag the decoy, PCMCI does not | `python scripts/day2_discovery.py 100` |
| `checkpoint/day3-core-loop` | 1 Dec | End to end: data -> graph -> fitted twin -> what-if -> smallest fix -> problem-statement sentence; each fix re-run in the simulator, predicted vs simulated within ~3 pts | `python scripts/day3_twin.py`, `pytest` (4 pass) |
| `checkpoint/day4-app` | 1 Dec | Sliding-window dynamic graph (new link caught at the change); Streamlit app with the 6 output tabs, no errors in either regime | `python scripts/day4_dynamic.py`, `streamlit run app.py`, `pytest` (5 pass) |
| `checkpoint/day4b-ai4i` | 1 Dec | AI4I 2020 real data: learned failure rules match the published ones; 282/287 at-risk machines get a verified smallest fix; shown in the Demo data tab | `python scripts/ai4i_twin.py`, `pytest` (6 pass) |
| `checkpoint/day4c-stress-ui` | 1 Dec | Stress-tested: exogenous background knowledge fixes wrong-direction fixes on short data (0 / 50 runs now); professional UI theme and headline strip; 30-session load test, 0 errors | `python scripts/stress_method.py`, `pytest` (10 pass) |
| `checkpoint/day4d-tep-uncertainty` | 1 Dec | Tennessee Eastman root-cause benchmark (pre-registered ground truth); 90% ranges on every prediction | `python scripts/tep_rca.py`, `pytest` (12 pass) |
| `checkpoint/day4e-experiment` | 1 Dec | Hidden confounder + next-best experiment: real cut 37% → 52% | `python scripts/experiment_demo.py`, `pytest` (13 pass) |
| `checkpoint/day4f-counterfactual` | 1 Dec | Single-failure explanation (abduction-action-prediction), calibrated on 334 simulated failures | `python scripts/counterfactual_eval.py`, `pytest` (14 pass) |
| `checkpoint/day4g-operator-view` | 1 Dec | Operator view first screen + user-entered cost panel; keep-alive workflow for judging week; 597 app interactions, 0 errors | `streamlit run app.py`, `pytest` (14 pass) |
| `checkpoint/day4h-stress2` | 1 Dec | Stress round 2: next-best experiment on 10 fresh machines (decoy refuted 8/10, never confirmed; avg real cut only 36%→40%, claims corrected), counterfactuals hold on regime 2, TEP window sensitivity, 30-user load test, explanation time-step fix | `pytest` (14 pass), `scripts/stress_experiment.py` |
| `checkpoint/day5a-head-to-head` | 1 Dec | Head-to-head on 600 simulated machines vs correlation, Granger, SHAP (XGBoost), random, oracle, incl. held-out regime and hidden confounder; pitch reframed around it | `python scripts/head_to_head.py`, `pytest` (24 pass) |
| `checkpoint/day5b-experiment-alarm-scaling` | 1 Dec | Decision-focused next experiment (50 machines), plant-change alarm (200 machines), scaling to 100 sensors with FDR control | `python scripts/experiment_curve.py`, `scripts/stale_fix.py`, `scripts/scaling.py`, `pytest` (39 pass) |
| `checkpoint/day5c-stress3` | 2 Dec | Stress round 3: head-to-head holds on short/noisy/non-linear plants; experiment-loop crash fixed; alarm weak on half-size change (CUSUM option 69/100); app 337 interactions 0 errors; 30-session load test | `scripts/stress_round3.py`, `scripts/drive_app.py`, `pytest` (42 pass) |
| `checkpoint/day5d-events-live` | 2 Dec | Event-log ingestion + CSV upload (maintenance found 20/20, fan alarm rejected 20/20), live monitor that alarms, re-learns and re-plans; both as Data tabs on the 5-page UI | `scripts/events_demo.py`, `scripts/drive_app.py`, `pytest` (62 pass) |

Planned next checkpoints:

| Tag | Gate |
|-----|------|
| `checkpoint/day5-submittable` | README, deck, form texts done; links tested in incognito. Nothing new after this |
| `v1.0-submission` (tag, pushed from your laptop) | Final, submitted |

## Rolling back

Look at a checkpoint without losing anything:

```bash
git fetch origin
git switch -c try-cp origin/checkpoint/day3-core-loop
```

Make `main` go back to a checkpoint (keeps the abandoned work on a branch):

```bash
git branch abandoned-$(date +%m%d-%H%M) main
git switch main
git reset --hard origin/checkpoint/day3-core-loop
git push --force-with-lease origin main
```
