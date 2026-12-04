# CausalTwin

**Live demo:** https://causaltwin.onrender.com (free hosting: after 15 idle minutes the first load takes about 1–2 minutes while it wakes up)

**SNH'26 · AI track · Problem SNH-AI-01 (CausalTwin).** Built from scratch during the hackathon, starting 1 Dec 2026. The repository history starts on that date.

> **Who built this, and how.** This is an individual entry. Commits appear under two names, **HarshitTiwari7116** and **Benzene071106**: both belong to the same participant (one person, two git identities); there is no teammate.
>
> **AI-use disclosure.** Most of the code, tests and documentation were written with Claude Code (Anthropic) as an AI coding assistant, working from my instructions: the commits authored "Claude" in the history are its work, and many of mine were made with it. I chose the problem, the methods and the evaluation rules, and decided what the app and this README may claim. The running app uses no language model for its causal results; only the optional Twin Analyst chat calls Gemini or Claude (see [Twin Analyst](#twin-analyst-plain-english-questions-answered-from-the-twin)).
>
> **History note.** A commit from an unrelated side project ("Drone week 1") was merged here by mistake on 3 Dec (PR #23) and reverted the same day (PR #24). It is not part of CausalTwin.

Predictive-maintenance models say *"this machine will fail, 82%"*. Operators then ask two more questions: **which change actually prevents it, and how sure are you?** A sensor that rises with failures is not necessarily a cause, and "fixing" it does nothing. CausalTwin learns a cause-and-effect graph from sensor time series, simulates interventions and recommends the smallest fix in the format the problem statement asks for:

> *"Reducing load by 10.0% is predicted to reduce failure probability by 50% (18.9% → 9.4%), while changing fan current produces negligible improvement."*
> (actual output on the simulated machine, regime 1)

> **How to read "machines" in this README.** A simulated "machine" is one random seed of **the same simulated plant**: same equations, same coefficients, only the noise differs. So "200 machines" means 200 noise replicates of one plant, not 200 different plants. The lever-picking test was therefore re-run on **200 different plants** (coefficients drawn per seed, rules written down before the run): CausalTwin picked the best lever on **196 / 200** ([details](#different-plants-not-noise-replicates)). **AI4I 2020 is a synthetic dataset** (UCI describes it as synthetic data that reflects real predictive maintenance), and its 10,000 entries are rows, not machines. **NASA C-MAPSS and Tennessee Eastman are external simulated benchmarks**: we did not write them, but they are simulators, not plant data. **Our only real-hardware tests are two Causal Chambers lab rigs (a wind tunnel and a light tunnel)**, small physical rigs, not industrial plants, and on both CausalTwin loses to simple baselines ([wind tunnel](#real-hardware-causal-chambers-wind-tunnel), [light tunnel](#real-hardware-causal-chambers-light-tunnel)).

## What CausalTwin does that a failure predictor cannot

Most causal-twin demos stop at "we found the cause and the fix". CausalTwin's focus is what happens **after** the fix: the plant changes, the fix goes stale, and the data alone cannot settle every doubt.

1. **It notices when the plant changes, and says where.** Each twin equation checks its own one-step predictions. On 100 noise replicates of our simulated plant in which the plant changes, the alarm caught 99 (median 149 steps later) and named the changed mechanism in 98. A monitor of every sensor's level, calibrated the same way, caught 8 (33 with its own threshold per sensor, but then with 29 false alarms in 100 unchanged machines against our 5); a KPI-only monitor caught 2. That is on our own simulator, where the change alters a relationship rather than the sensor levels. **On simulated engine wear (NASA C-MAPSS) it does not beat a monitor of raw sensor levels** (75 vs 83 and 76 vs 77 engines on two sealed sets; a split result on six-condition data); see [Where CausalTwin wins, ties and loses](#where-causaltwin-wins-ties-and-loses). After re-learning, the twin knows which old fixes went stale: a coolant fix that promised 51% now delivers 27%, and the re-learned twin says 28%. [Details.](#plant-change-alarm-is-yesterdays-fix-still-good)
2. **When the data cannot decide, it chooses the next experiment.** With a hidden confounder, a short switchback test refuted the look-alike sensor on 8 of 10 machines and never confirmed it. For sizing the fix, CausalTwin spends plant time on the lever the decision depends on: after 6,000 test steps its fix is 4.9 points from target, against 7.1 for testing every lever in turn and 8.8 for random tests (50 machines; the advantage held on 50 new machines and with other prior settings). [Details.](#which-test-next-decision-focused-experiments)
3. **It picks the lever that actually works, and we measured it.** On 200 noise replicates of our simulated plant, each method picked one change of 10% and the simulator judged it. CausalTwin picked the best possible change on 200 / 200 machines (average real cut in failure probability **46%**). A SHAP explanation of an XGBoost failure model picked it on 60 / 200 (**21%**), and made failures *worse* on 24. Correlation picked the look-alike sensor every time (**0%**). On **200 different plants**, where the best lever itself varies (load on 128, coolant on 40, spindle speed on 32), CausalTwin picked it on **196 / 200** (46% average cut), SHAP on 65 and Granger on 96. [Details and the cases where a baseline ties us.](#head-to-head-200-machines-per-condition)
4. **It tries to break its own recommendation before you trust it.** Three refutation checks run live on every recommended lever: a placebo (the lever's history shifted in time must lose its effect), a random common cause (pure noise added as a parent of everything must not move the effect) and a split-half refit. Real causes pass all three; a fluke link fitted on a short window fails the placebo. The checks cannot catch a hidden confounder, so the app says so and points to item 2.
5. **It knows when no setpoint will do.** If one setpoint cannot reach the target, it tries two or three together (each moving the same smallest %). If nothing allowed reaches the target, it says **call maintenance** and names the causes the operator cannot set. When a combination needs smaller moves than the single fix (for example 3.9% on each of three setpoints instead of 10% on one), it shows that as a gentler alternative.
6. **It says how sure it is, and when that range cannot be trusted.** Every prediction has a 90% range; the simulator outcome fell inside it on 47 of 49 checked stress-test runs. That range only covers noise in the data: on a plant whose structure differs from the twin's it can be tight and wrong. So **structure checks** run with every answer (feedback loop, curved effect, same-step link, hidden-cause robustness) and mark the answer unconfirmed when one fires; for a closed loop the twin now models the loop. They catch the red-team breaks but **not** a slow hidden confounder. [Details.](#structure-checks-when-the-90-range-cannot-be-trusted)
7. **It is checked beyond our own simulator, including where it loses.** AI4I 2020 (synthetic, 10,000 rows, generator rules published), the Tennessee Eastman process benchmark (simulated chemical plant, 52 variables, 12 faults; widely used, with known fault causes) and NASA C-MAPSS (simulated turbofan engines, four subsets, pre-registered, sealed test sets). Tennessee Eastman is a tie with a first-alarm rule; C-MAPSS is a loss or a split against a level monitor. On real lab hardware (the Causal Chambers wind tunnel, pre-registered, run once) the graph ties Granger and the lever choice loses to plain correlation. On the light tunnel the app's twin finds almost nothing (graph F1 0.03), because the light responds within one sample and the app learns only delayed links.
8. **It hands the engineer a report.** One click on the Diagnosis page downloads an incident report (Markdown): risk, causal paths, the fix with its 90% range and simulator check, the refutation results, the look-alike warning and a sign-off block.

The foundation under all of this (PCMCI discovery, a decoy sensor in the simulator, what-if and smallest fix) is described in [How it works](#how-it-works).

## Headline results

| | Naive baseline | Granger | SHAP | **CausalTwin** |
|---|---|---|---|---|
| Head-to-head, 200 noise replicates of one simulated plant (naive = lagged correlation): best possible lever picked (regime 1 / held-out regime 2) | 0 / 27 | 10 / 200 | 60 / 83 | **200 / 200** |
| Flags the decoy sensor as a cause of the KPI (simulated, both regimes) | yes | yes | n/a | **no** |
| Causal graph vs. ground truth, bootstrap-stable links (regime 1 / regime 2) | n/a | n/a | n/a | **precision 1.00 / 1.00, recall 1.00 / 1.00** |
| Recommended fix, predicted vs. actually simulated failure reduction | n/a | n/a | n/a | **within 3 points** |
| AI4I 2020 (synthetic, generator rules published): at-risk rows fixed, checked on the published rules | 109 / 287 ("reduce torque 10%") | n/a | n/a | **282 / 287** |
| Tennessee Eastman (simulated plant, 52 variables, 12 faults): true root cause ranked in top 3 | 4 / 12 (loudest symptom) | n/a | n/a | **7 / 12** (ties a first-alarm rule) |
| Simulator outcome inside the twin's 90% range (49 checked stress-test runs) | n/a | n/a | n/a | **47 / 49** |
| Confounder hidden: decoy caught by the twin's own experiment (10 noise replicates) | n/a | n/a | n/a | **8 / 10** refuted, **0 / 10** wrongly confirmed |
| Confounder hidden: average real cut from the recommendation (target 50%, 10 machines) | n/a | n/a | n/a | 36% → 40% after the experiments (modest, see below) |
| Scaling, 100 sensors: live what-if / smallest fix / discovery (one core) | n/a | n/a | n/a | 0.5 ms / 65 ms / 19 min; precision 0.97 with FDR control |
| Plant change caught / mechanism named (100 **simulated** machines; a per-sensor level monitor catches 8, a KPI-only monitor 2) | n/a | n/a | n/a | **99 / 98**, median 149 steps |
| Confounder hidden: gap to target after 6,000 test steps, decision-focused vs. round-robin vs. random tests (50 machines) | n/a | n/a | n/a | **4.9** vs. 7.1 vs. 8.8 pts (from 12.8) |
| **Different plants**: 200 plants with coefficients drawn per seed (pre-registered, run once); best lever picked (regime 1 / regime 2) | 37 / 81 | 96 / 171 | 65 / 73 | **196 / 195** |
| **Sealed re-run**: method frozen (commit `421f126`), run once on 200 unseen noise seeds of the same plant; best lever picked (regime 1 / regime 2) | 0 / 12 | 8 / 200 | 50 / 79 | **200 / 200** |
| Refutation checks on the recommended lever: real setpoints that pass all 3 / fluke links caught (50 noise replicates) | n/a | n/a | n/a | **150 / 150**, **49 / 50** |
| Combined fix, 3 setpoints together (50 noise replicates): largest single move vs. single-lever fix; predicted vs. simulated cut | n/a | n/a | n/a | **4.6%** vs. 11.7%; 50% vs. 51% |
| Single-failure explanation: "would load −10% have avoided it?" vs. the simulator (334 failures) | n/a | n/a | n/a | **predicted 48%, actual 49%** |
| Same, on regime 2 (not used to build the method): "spindle speed −10%" (188 failures) | n/a | n/a | n/a | **predicted 52%, actual 54%** |
| **NASA C-MAPSS (external simulated benchmark), engine wear: engines caught, CausalTwin / raw sensor-level monitor, sealed sets** | n/a | n/a | n/a | FD003 75 / **83**, FD001 test 76 / **77** (we lose); FD004 **241** / 208, FD002 test 152 / **173** (split, no win) |
| **Causal Chambers wind tunnel (real lab hardware, not a plant)**, pre-registered, run once on 16 real runs: best lever vs. the real randomised experiments / graph F1 vs. published truth (naive = correlation) | **79%** / 0.24 | n/a / 0.29 | 70% (all-sensor regression) / n/a | 59% / 0.29 (we lose on levers; graph ties Granger, and both lose to "every lever affects every sensor", 0.64) |
| **Causal Chambers light tunnel (real lab hardware, not a plant)**, pre-registered, run once on 10 blocks: best lever vs. real interventions / graph F1 (naive = correlation, same step) | **98%** / **0.35** | n/a / 0.02 | 73% (all-sensor regression) / n/a | 0% / 0.03 (app twin, **we lose**); a declared same-step variant, not in the app: 81% / 0.32 (still loses) |

Naive baseline: lagged correlation for the simulator rows, the rule "reduce torque 10%" for AI4I, the loudest symptom for Tennessee Eastman.

Every number in this README comes from `results/*.json`, which the scripts below regenerate. Exception, marked where it appears: app and load tests (script output, `docs/QA-REPORT.md`).

## Where CausalTwin wins, ties and loses

One table, so nobody has to dig. "Our simulator" means data we generated with a known answer; it shows the method does what it claims when its assumptions hold, not that it works on every plant.

| | Data | CausalTwin | Comparison | Verdict |
|---|---|---|---|---|
| Pick the setpoint change that actually cuts failures | Our simulator: 200 noise replicates of one plant, plus a sealed re-run on 200 unseen noise seeds | best lever 200 / 200 (sealed: 200 / 200) | SHAP 60, Granger 10, correlation 0 (sealed: 50, 8, 0) | **Win** |
| Same, on 200 different plants (coefficients drawn per seed) | Our simulator's structure, 200 plants, pre-registered, run once | 196 / 200; with the confounder hidden 152 / 200 | SHAP 65, Granger 96, correlation 37 (hidden: 55, 96, 37) | **Win**, not perfect |
| Same, held-out regime 2, one plant | Our simulator | 200 / 200 | Granger 200 / 200 | **Tie** |
| Same, regime 2, 200 different plants | Our simulator's structure | 195 / 200 | Granger 171 / 200 | **Win**, narrow |
| Graph score comes from timing between sensors, not each sensor's own shape (scrambled-clock control) | Our simulator, both regimes, 50 scrambled copies each, pre-registered, run once | real link F1 0.89 / 0.95 | same engine on scrambled copies: mean F1 0.03 / 0.04, best draw 0.22 / 0.20 | **Pass** (a sanity check on our own data, not a real-plant result) |
| Notice a changed mechanism (coolant degrades) | Our simulator, 100 noise replicates | 99 caught, mechanism named on 98; 5 false alarms in 100 unchanged machines | per-sensor level monitor 8 (post-hoc, own threshold per sensor: 33, with 29 false alarms); KPI-only 2 | **Win** (the change alters a relationship, not the levels) |
| Notice a change half that size | Our simulator | 37 / 100; cumulative option 72 / 100 | level monitor 3 / 100, KPI monitor 4 / 100 | **Weak** window alarm, even though it beats the baselines |
| Failure mechanism recovered and fixed | AI4I 2020 (synthetic; its generator's rules are published) | 282 / 287 at-risk rows fixed on the published rules | "reduce torque 10%": 109 / 287 | **Win**, but this recovers a known generator's thresholds from labelled data, not a real plant |
| Root cause of a plant fault, top 3 of 52 variables | Tennessee Eastman (external simulator), 12 faults | 7 / 12 (5 ranked first) | first alarm 7 / 12 (5 first); loudest symptom 4 / 12 | **Tie** with first alarm, behind it at 6–10 h windows; **win** over loudest symptom |
| Spend test time where the fix depends on it | Our simulator, 50 machines, confounder hidden | 4.9 pts from target after 6,000 steps | round-robin 7.1, random 8.8 | **Win** |
| Size the fix when a confounder is hidden | Our simulator, 10 machines | real cut 36% → 40% after experiments (target 50%) | | **Weak**: the experiments rule out the decoy (8 / 10, never wrongly confirmed) but barely improve the size |
| Detect engine wear before failure, v1 | NASA C-MAPSS FD001 (external simulator), engines 51–100 | 41 / 50 caught | raw sensor-level monitor 46 / 50 | **Loss** |
| Same after an honest fix, sealed sets run once | C-MAPSS FD003 (100) and FD001 test (100) | 75 and 76 caught | level monitor given the same upgrade: 83 and 77 | **Loss** (narrow on FD001 test) |
| Same with six flight conditions, sealed sets run once | C-MAPSS FD004 (249) and FD002 test (259) | 241 (8 false alarms) and 152 | per-condition level monitor: 208 (41 false alarms) and 173 | **Split**, no win by the rule written before the run |
| Recover the causal graph | **Real hardware**: Causal Chambers wind tunnel, 16 runs, published ground truth | F1 0.29 (precision 0.25, recall 0.36) | Granger 0.29 (better on 10 of 16 runs), lagged correlation 0.24; "every lever affects every sensor", no data: 0.64 | **Tie** with Granger; **loss** to the no-data rule |
| Pick the lever that moves each sensor most, checked against real randomised experiments | Same rig, 5 real single-lever experiments | 59% | plain correlation 79%, all-sensor regression 70% | **Loss** |
| Get the direction of a real effect right / say "no effect" when there is none | Same rig, 12 real experiments, 62 real effects and 61 real nulls | 59% / 53% | correlation 43% / 92%; all-sensor regression 57% / 41% | **Mixed**: best on direction, worst-but-one on nulls |
| Recover the causal graph | **Real hardware**: Causal Chambers light tunnel, 10 blocks of 2,000 rows, published ground truth | app twin F1 0.03; same-step variant (not in the app) 0.32 | same-step correlation 0.35, Granger 0.02; "every lever affects every sensor": 0.57 | **Loss** (app twin finds almost nothing); variant also loses |
| Pick the lever that moves each sensor most, checked against real interventions | Same rig, 9 sensors, 11 real interventions | app twin 0%; variant 81% | correlation 98%, all-sensor regression 73% | **Loss** (variant beats all-sensor regression only) |

**Bottom line.** CausalTwin's clear wins are about *which change to make* and *which test to run next*, and they are on data where the answer is known: our own simulator (one plant, many noise draws) and the synthetic AI4I set. None of our evidence is real plant data. The two tests on real hardware, a lab wind tunnel and a lab light tunnel, are losses (below). On NASA's simulated engine wear a plain level monitor is as good or better at raising the alarm: wear moves the sensors along the relationships the twin learned, so the equations keep fitting. Its equation alarm is built for a mechanism that changes, which we have shown only on our simulator. Every C-MAPSS comparison was pre-registered and its sealed sets were run once (`docs/cmapss-alarm-preregistration.md`, `docs/cmapss-multicondition-preregistration.md`).

Hard questions we expect, answered with pointers to the evidence: [`docs/judge-questions.md`](docs/judge-questions.md). The 90-second live demo path: [`docs/demo-90-seconds.md`](docs/demo-90-seconds.md).

## Start here: the operator view

The app opens on one screen for the person running the machine: the failure risk, **one action** ("Reduce load by 10.0%", with its 90% range and the simulator check), the causal path that explains why, a warning **not** to touch the look-alike sensor, and a cost panel where you enter your own cost per failure and cost per % of setpoint change (the defaults are labelled placeholders). The four pages behind it (Causes, Simulate & fix, Evidence, Data) cover the six expected outputs below.

## The six expected outputs

Each output in the problem statement maps to a page and tab of the app and to its module.

| # | Output (problem statement) | Where in the app | Code |
|---|---|---|---|
| 1 | Causal AI engine | Causes → Causal graph; Evidence → Benchmark | `causaltwin/discovery.py`, `causaltwin/baselines.py` |
| 2 | Dynamic causal graph | Causes → Changes over time; Data → Live monitor | `causaltwin/dynamic.py`, `causaltwin/drift.py`, `causaltwin/live.py` |
| 3 | What-if simulator | Simulate & fix → What-if | `causaltwin/twin.py` (`what_if`) |
| 4 | Intervention recommendation engine | Diagnosis; Simulate & fix → Smallest fix for a target | `causaltwin/twin.py` (`smallest_fix`, `combined_fix`, `fix_plan`) |
| 5 | Confidence / explanation layer | Diagnosis (90% range, refutation checks, incident report); Causes → Explain a failure; Evidence → Next experiment | `discovery.bootstrap_confidence`, `twin.effect_interval`, `causaltwin/refute.py`, `causaltwin/counterfactual.py`, `causaltwin/experiment.py`, `causaltwin/report.py` |
| 6 | Demo data | Data (simulated machine, AI4I 2020, your own CSV and event log); Evidence → Tennessee Eastman | `causaltwin/simulator.py`, `causaltwin/ai4i.py`, `causaltwin/events.py`, `causaltwin/tep.py` |

## Architecture

```mermaid
flowchart LR
    subgraph offline["Offline (scripts/)"]
        S["Simulator<br/>known causal graph<br/>confounder, decoy, regime change"] --> D["PCMCI + ParCorr<br/>lagged discovery"]
        D --> B["Block bootstrap ×100<br/>link confidence"]
        D --> W["Sliding windows ×13<br/>dynamic graph"]
        S --> BL["Baselines<br/>lagged correlation, Granger"]
        A["AI4I 2020 (synthetic)"] --> R["Learn failure thresholds<br/>check vs published rules"]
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
7. **Uncertainty.** Every prediction comes with a 90% range: the twin (equations and failure model) is refitted on 200 moving-block bootstrap resamples of the data and the predicted cut is recomputed.
8. **Verification.** Every recommendation is applied to the simulator itself, with the same random noise, and the real change in failure probability is compared with the prediction.
9. **External data.** AI4I 2020 (synthetic) has no time axis, so it is used as a non-temporal *rule twin* (details below).

## Structure checks: when the 90% range cannot be trusted

Added 4 Dec after a red-team review. The 90% range refits the **same** structure on resampled data, so it covers noise, not a wrong structure. On test plants with a known answer, each built to break one assumption, the old twin gave confident wrong answers that passed all three refutation checks: a closed-loop plant (an operator lowers the lever when the KPI runs hot) got a predicted 52% cut and a 90% range of 50–53% against a real 21%. `causaltwin/assumptions.py` now tests four assumptions on every answer, in milliseconds (plain OLS tests, α = 0.01):

| Check | What it looks for | What the app does | Status |
|---|---|---|---|
| Feedback | The lever's past moves are predicted by variables it causes | Adds the loop to the twin and predicts the effect of moving the lever's **target** with the loop still acting | **Fixed** when the loop is visible in the logs: on the closed-loop red-team plant the prediction is within 1 point of the real cut on 5/5 seeds (before: 51–53% predicted, 21–22% real) |
| Curvature | A squared lever term improves the KPI equation | Caps moves to the range the lever covered in the data (5th–95th percentile) and at the turning point, and sizes the fix with the **more cautious** of a quadratic model and the straight line | **Fixed for overpromising, conservative on size**: no more "a larger move makes failures worse" (before: an 80% target raised real risk by 53–76%) and no more 50% promised for a real 33%. On the U-shaped red-team plant the best reachable cut is now predicted at 16–21% where the plant gives 23–30% (5/5 seeds), so it errs low. The cautious rule matters: on a linear event-demo machine with a false curvature flag, the quadratic model alone promised 51% for a real 34% |
| Same-step link | Lever and KPI residuals correlate within one sample | Verdict **"Cannot tell from this data"** instead of a fix or "Call maintenance" | **Detected only**: the twin still cannot model same-step effects (5/5 coarse-logging and 5/5 same-step plants flagged) |
| Hidden cause | Robustness value (Cinelli & Hazlett 2020) of the weakest link on the lever's path | Shows how strong an unlogged cause would have to be to erase the link | **Quantified only**: logs cannot rule a hidden cause out |

How often they fire (`scripts/structure_checks_eval.py`, `results/structure_checks.json`, all simulated):

- **False alarms.** On 100 of the benchmark's different plants (open loop, linear, lagged: every flag is false), 9 plants got at least one flag (7 feedback and 2 curvature flags in 300 lever checks). The flag on the lever the twin recommends: 1 of 100.
- **Red-team plants.** Every broken plant was flagged on 5/5 seeds (closed loop, hidden confounder acting within one sample, U-shaped effect, coarse logging, same-step effect); the five well-behaved control plants got no flag and unchanged answers.
- **What they miss.** With the slow ambient-temperature confounder hidden, the twin's pick was wrong on 26 of 100 plants and **no check fired on any of them**. A hidden cause that acts with a delay looks exactly like a real lagged effect in logs; only an experiment (Evidence → Next experiment) can expose it.

The checks run on the *Your data* page (section 4, with the verdict in section 5) and on Diagnosis (a "Structure checks" row under the fix; all pass on the demo plant in both regimes, so the demo numbers are unchanged). The headline benchmark numbers above do not use the checks and are unchanged; the event demo's mean error moved from 1.7 to 1.6 points because the maintenance schedule is flagged as following the plant (closed-loop and open-loop effects differ by 0.5%).

### Uploads: units, zero-centred columns and KPI direction

Four more red-team findings were on the *Your data* page and are fixed there (the simulated plant's pages keep their fixed physical units and are unchanged):

- **Which values are bad.** Without failure events, failure is the KPI's worst 10%, and the user now says whether high or low values are bad. Before, it was always the top 10%, so on a yield-like KPI every recommendation pointed the wrong way. The "several levers together" fix also assumed failures rise with the KPI; with real failure events at low KPI values it moved the levers the wrong way (+261% risk in the test). Both now follow the failure model's direction.
- **Zero-centred columns** (z-scored exports, signals that cross zero) have no meaningful "%". Their moves are now in standard deviations; before, such a file got "Call maintenance" although its levers worked.
- **Failures that follow another sensor.** The twin models failure only through the chosen KPI. With failure events given, the page now compares how well each column tells failure steps apart (AUC) and warns when another column beats the KPI by 0.05 or more. On the red-team plant (failures driven by vibration, KPI = temperature) it flagged vibration on 5/5 seeds (AUC 0.94–0.95 vs 0.51–0.52); with vibration as the KPI the twin names the right lever. It did not fire on the control plants or the event demo.
- **Units.** "Smallest % change" depends on where a unit puts its zero: the same lever logged in kelvin instead of °C moves by a tiny % and wins. This cannot be fixed from data, because only the user knows whether a unit's zero is a true zero. The page now also ranks levers by how far they must move relative to their normal variation (SDs, which no unit changes), and when the two rankings disagree it shows both and says to choose by cost. Every move is shown with its size in SDs.

## Results: simulated machine (ground truth known)

Discovery, `python scripts/day2_discovery.py 100` → `results/discovery.json`:

| Regime | Single PCMCI run (P / R / F1) | Bootstrap-stable graph (P / R / SHD) | KPI parents found | Decoy flagged by correlation / Granger / PCMCI |
|---|---|---|---|---|
| 1: healthy coolant (t 0–2000) | 0.80 / 1.00 / 0.89 | 1.00 / 1.00 / 0 | motor_temp, vibration (= truth) | yes / yes / **no** |
| 2: degraded coolant (t 2000–3000) | 0.90 / 1.00 / 0.95 | 1.00 / 1.00 / 0 | motor_temp, vibration (= truth) | yes / yes / **no** |

Recommendations, `python scripts/day3_twin.py` → `results/recommendations.json` (target: halve failure probability):

| Regime | Setpoint | Smallest change | Predicted cut (90% range) | Cut when re-run in simulator |
|---|---|---|---|---|
| 1 | load | −10.0% | 50.3% (40.9–52.9) | 52.3% |
| 1 | coolant_flow | +12.0% | 50.1% (41.4–52.0) | 50.7% |
| 1 | spindle_speed | −13.5% | 50.1% (42.8–54.1) | 50.0% |
| 1 | fan_current (decoy) | +30% (max) | 0.0% | 0.0% |
| 2 | spindle_speed | −9.5% | 51.2% (39.8–63.2) | 53.7% |
| 2 | load | −13.0% | 50.6% (38.1–61.6) | 50.3% |
| 2 | coolant_flow | +30% (max, target not reached) | 44.9% (31.5–57.7) | 47.3% |
| 2 | fan_current (decoy) | +30% (max) | 0.0% | 0.0% |

After the regime change the best lever switches from load to spindle speed, and coolant can no longer reach the target. The twin picks this up from the data alone.

Dynamic graph, `python scripts/day4_dynamic.py` → `results/dynamic.json`: recall 1.00 in every window inside a single regime (precision 0.80–1.00). The new `spindle_speed → motor_temp` link appears in the first window that overlaps regime 2 and in none before it.

## Head-to-head: 200 machines per condition

`python scripts/head_to_head.py` → `results/head_to_head.json` (simulated, about 5 minutes on 4 cores).

**Question:** if an operator follows each method's advice, do failures actually go down? Explaining which sensor *predicts* failure is not the same as knowing which change *prevents* it, so we measured the second one.

**Protocol, fixed before the run.** 200 new noise seeds of the same simulated plant (seeds 1000–1199, never used before; the plant's coefficients are the same in every seed), 2,000 steps of observational data each. Every method sees the same data and picks one lever and a direction among load, coolant flow, spindle speed and the look-alike fan current. The change size is fixed at 10% of nominal, so methods differ only in *which* lever and *which way*. The change is applied in the simulator with the same random noise, and the real relative cut in failure probability is measured.

- **Correlation:** strongest lagged correlation with bearing stress, moved against its sign.
- **Granger:** smallest pairwise Granger p-value, direction from a lagged regression.
- **SHAP:** an XGBoost failure classifier on 1–3-step-lagged sensors, explained with TreeSHAP. The lever with the highest mean |SHAP| is moved in the direction its SHAP values say lowers risk. This is the usual "explainable predictive maintenance" recipe.
- **CausalTwin:** one PCMCI run (no bootstrap, for speed), the linear twin, and the lever with the largest predicted cut.
- **Random:** the average over every lever and direction. **Oracle:** the best lever, read from the simulator (upper bound).

Average real cut in failure probability (median in brackets), and how often the method picked the best possible lever:

| Condition | Correlation | Granger | SHAP | **CausalTwin** | Random | Oracle |
|---|---|---|---|---|---|---|
| Regime 1 (method built here) | 0% (0%) · 0 / 200 | 33% (38%) · 10 / 200 | 21% (37%) · 60 / 200 | **46% (46%) · 200 / 200** | −5% | 46% |
| Regime 2, held out | 8% (0%) · 27 / 200 | **60% (60%) · 200 / 200** | 29% (44%) · 83 / 200 | **60% (60%) · 200 / 200** | −6% | 60% |
| Regime 1, confounder hidden from every method | 0% (0%) · 0 / 200 | 33% (38%) · 10 / 200 | 18% (33%) · 48 / 200 | **45% (45%) · 165 / 200** | −5% | 46% |

| | Correlation | Granger | SHAP |
|---|---|---|---|
| Picked the look-alike sensor (regime 1 / 2 / hidden) | 200 / 173 / 200 | 29 / 0 / 29 | 45 / 28 / 68 |
| Made failures *more* likely (regime 1 / 2 / hidden) | 0 / 0 / 0 | 0 / 0 / 0 | 24 / 23 / 19 |
| CausalTwin better / worse / tied, regime 1 | 200 / 0 / 0 | 190 / 0 / 10 | 140 / 0 / 60 |
| CausalTwin better / worse / tied, regime 2 | 173 / 0 / 27 | **0 / 0 / 200** | 117 / 0 / 83 |
| CausalTwin better / worse / tied, hidden confounder | 200 / 0 / 0 | 164 / 3 / 33 | 148 / 11 / 41 |
| Paired Wilcoxon p, CausalTwin vs. this (worst of the three conditions) | < 10⁻²⁹ | < 10⁻²⁶ (regime 2: identical) | < 10⁻²⁰ |

CausalTwin never made failures worse in any of the 600 episodes. Its predicted cut was within 1.0 point of the real one on average in regimes 1 and 2.

**Read these limits before quoting the numbers:**
- **This is our simulator, and it is linear, which is exactly what the twin assumes.** Picking the best lever 200 / 200 times shows the method does what it claims when its assumptions hold. It does not show it would on every plant. The AI4I and Tennessee Eastman sections are the checks outside our simulator.
- **Granger ties us completely in regime 2.** There one lever (spindle speed) dominates so clearly that a pairwise test finds it every time.
- **Hiding the confounder hurts the size, not the choice.** CausalTwin still chose a lever that helped on 200 / 200 machines (best one on 165), but its predicted cut was off by **17 points** on average, against 1 point when the confounder is measured. That is why the next-best experiment below exists.
- **SHAP is one reasonable configuration** (200 trees, depth 3, direction from summed SHAP over a lever's lags), not a tuned one. Its failures come from two places: the look-alike sensor predicts failure well (45 / 200 picks in regime 1), and in 24 / 200 machines the SHAP direction pointed the wrong way, so following it raised the failure risk.
- **Fixed change size.** Every method moves its lever by 10%. The smallest-fix search, which sizes the change, is checked separately in the stress tests below.

### Sealed re-run: was the method tuned until it won?

Every number above was produced while the method was being built, on seeds 1000–1199. To answer the obvious question, the method was frozen first (the run used `causaltwin/` exactly as at commit `421f126`, committed 2026-12-03 03:08 IST), the script `scripts/head_to_head_sealed.py` was committed next, and only then was the unchanged protocol run **once** on 200 seeds no script had used (20000–20199). Results are in `results/head_to_head_sealed.json` and were not re-run.

| Condition (sealed seeds) | Correlation | Granger | SHAP | **CausalTwin** | Oracle |
|---|---|---|---|---|---|
| Regime 1 | 0% · best 0/200 | 31% · 8/200 | 20% · 50/200, worse than nothing on 20 | **45% · 200/200** | 45% |
| Regime 2 (held out) | 4% · 12/200 | 59% · 200/200 | 25% · 79/200, worse on 34 | **59% · 200/200** | 59% |
| Regime 1, confounder hidden | 0% · 0/200 | 31% · 8/200 | 14% · 41/200, worse on 24 | **44% · 168/200** | 45% |

The original claims hold on unseen noise seeds of the same plant. The weak spots also repeat: Granger still ties CausalTwin in the held-out regime, and with the confounder hidden the predicted size is still off by 17 points on average.

### Different plants, not noise replicates

The runs above use one plant: every seed has the same coefficients and only the noise differs. A review pointed this out, so the test was repeated on **200 different plants** (`python scripts/head_to_head_plants.py` → `results/head_to_head_plants.json`, protocol committed before the run in `docs/review-reruns-preregistration.md`, run once). Each plant keeps the demo plant's causal structure (so the look-alike sensor and the hidden-confounder path stay), but every cross link is scaled by its own random factor between 0.5 and 1.5, the memory terms vary by ±20%, and the failure threshold is set per plant the same way as in the demo. Methods, conditions and scoring are unchanged. Seeds 30000–30199. The best lever now differs between plants: load on 128, coolant flow on 40, spindle speed on 32.

| Condition (200 plants) | Correlation | Granger | SHAP | **CausalTwin** | Oracle |
|---|---|---|---|---|---|
| Regime 1 | 15% · 37 | 36% · 96 | 25% · 65, worse than nothing on 17 | **46% · 196** | 46% |
| Regime 2 | 26% · 81 | 52% · 171 | 24% · 73, worse on 27 | **55% · 195** | 55% |
| Regime 1, confounder hidden | 15% · 37 | 36% · 96 | 21% · 55, worse on 15 | **43% · 152** | 46% |

Average real cut · plants where the best possible lever was picked. CausalTwin dropped from 200 / 200 to **196 / 200** (195 in regime 2) and never made failures worse; its predicted cut was within 0.9 points of the real one on average (15 points with the confounder hidden). The baselines did better than on the single plant, because on some plants the lever they favour happens to be the best one. Granger no longer ties CausalTwin in regime 2 (171 against 195). **Limit:** every plant has the same causal structure as the demo plant; only the strengths change.

## Trying to break the recommendation

A recommendation an operator acts on should survive attempts to break it. Three safeguards run live in the app, checked on 50 noise replicates of the simulated plant with a discovered graph (`scripts/fix_checks.py`, `results/fix_checks.json`):

- **Refutation checks** (`causaltwin/refute.py`). For the recommended lever: a *placebo* (its history shifted far in time; a real effect must collapse, here to about 5% of its size), a *random common cause* (pure noise added as a parent of every variable; a real effect must not move) and a *split-half* refit (both halves must agree). All 150 real setpoint tests passed. Negative control: the distractor sensor, which has no effect, was forced into the KPI equation on a 300-step window. The placebo flagged it on 49 of 50 machines. **What these checks cannot do:** catch a hidden common cause. A confounded link survives them, which is why the switchback experiment exists.
- **Scrambled-clock control for the whole graph** (`causaltwin/nullcheck.py`, protocol committed before the one run in `docs/scrambled-clock-preregistration.md`, `python scripts/scrambled_clock_eval.py` → `results/scrambled_clock.json`). The placebo above tests one lever; this tests the graph. Every sensor is rotated in time by its own random offset (20% to 80% of the window), so each keeps its values and its memory but the timing between sensors is gone. The app's engine, unchanged, then claims on average 1.3 links (regime 1) and 1.5 (regime 2) instead of the 10 it finds on the real data, with mean link F1 **0.03 / 0.04** against **0.89 / 0.95** unscrambled; the best of 50 scrambled draws reached 0.22 / 0.20. Both regimes pass the rule written in advance (mean F1 at most 0.10 and the real F1 above every draw). **What it shows:** the graph is earned by cross-sensor timing, not by each sensor's own shape. **What it does not:** it is still our own simulator.
- **Combined fix and "call maintenance"** (`twin.combined_fix`, `twin.fix_plan`). Two or three setpoints move together by the same smallest %, each in its helpful direction. For a 50% cut, the largest single move fell from 11.7% (one setpoint) to 4.6% (three together), and the simulator gave 51% against a predicted 50% (mean error 0.8 pts, worst 3.5). When no allowed change reaches the target (95% cut with moves capped at 3%), the twin said "call maintenance" on 50 of 50 machines and named ambient temperature, which the operator cannot set. In a linear twin one setpoint is always cheapest in *total* % moved, so the combination is offered as a gentler alternative, not as the default.
- **Incident report** (`causaltwin/report.py`). One click on the Diagnosis page downloads the diagnosis as Markdown, with a sign-off block, built from the same numbers the screen shows.

## Beyond the simulator: four more ways to trust a fix

App: Evidence → Beyond the simulator. Each feature is something other causal-twin projects also offer; each adds a twist that ties into CausalTwin's plant-change alarm and next-experiment planner.

**1. Worst-10% rule (`causaltwin/robust.py`, `scripts/robust_eval.py`).** The twin is refitted on 100 block-bootstrap resamples; the robust fix is the smallest change whose *mean over the worst 10%* of those twins (CVaR) still reaches the target. On 50 noise replicates (50% target, simulator as judge) the plain fix reached the target on 36, the robust fix on **50 / 50** (worst machine 56%), for 3.2 more points of setpoint change. *Twist:* after the plant change the old robust fix still worked (50/50) but its margin shrank (61% → 58% average cut); the re-learned twin flagged it as no longer guaranteed on 39 machines and the re-planned fix reached the target on 50/50.

**2. Checking a fix on logged data, without the simulator (`causaltwin/logcheck.py`, `scripts/logcheck_eval.py`).** Each logged setpoint move is a natural experiment: KPI after minus before, regressed on the size of the move, adjusted for the other setpoints and ambient temperature, compared with the twin within their combined uncertainty. 50 noise replicates, three levers each:

| Situation | verified | logs disagree | logs cannot tell |
|---|---|---|---|
| Operators moved setpoints (logged history) | 110 | 5 | 35 |
| Setpoints never moved on purpose | 0 | 0 | 150 |
| Twin learned before the plant change, logs from after | 41 | 74 | 35 |

The log estimate is unbiased (median ratio to the true effect 1.01, 1.02, 1.01). *Twist:* it never pretends. With no deliberate moves, all 150 checks said "logs cannot tell" and came with a switchback test sized for 90% power; with a stale twin, it refused to verify every lever whose effect had changed (100/100).

**3. Nonlinear option (`causaltwin/nonlinear.py`, `scripts/nonlinear_eval.py`).** Each equation is fitted straight and cubic; a nested F-test (p < 0.001) keeps the curve only where needed, and what-if answers come from a counterfactual rollout. On a plant whose causes saturate, the error of a 20% change fell from 5.5 to **2.7 points** (90th percentile 11.0 → 5.7); on the straight plant it changed nothing (1.3 vs 1.4). *Twist:* it names where the plant bends: the bearing-stress equation on 50/50 bending machines, 1 false bend in 50 straight ones.

**4. Second domain: NASA C-MAPSS FD001 turbofan engines (`causaltwin/cmapss.py`, `scripts/cmapss_alarm.py`).** An external simulated benchmark we did not generate: NASA's C-MAPSS engine simulator run to failure (Saxena et al. 2008; file `data/cmapss/train_FD001.txt`). PCMCI+ learned 47 links between 14 sensors from the healthy first 30% of engines 1–50; the plant-change alarm then watched engines 51–100 wear out. Both monitors were set to the same false-alarm rate on the learning engines.

| Engines 51–100 | caught before failure | median cycles ahead | early alarms | missed |
|---|---|---|---|---|
| Plant-change alarm (sensor equations) | 41 | 76 | 7 | 2 |
| Raw sensor-level monitor | 46 | 117 | 4 | 0 |

**Honest result: on engine wear the simple level monitor is earlier.** FD001 has one slow fault that moves all sensors together along their normal relationships, so the equations keep fitting for longer. The equation alarm is built for a mechanism that changes (the degraded coolant: 99/100 caught vs 2/100 for a KPI monitor). Use both. The first equation to break was a compressor-outlet sensor on only 10 of 41 engines, so we do not claim it localises the HPC fault.

**Round 2 (3 Dec): honest attempt to close the gap (`scripts/cmapss_alarm_v2.py`, protocol committed before the run in `docs/cmapss-alarm-preregistration.md`).** v1 judged each equation on its own, so many small breaks never added up. v2 offers a menu of window statistics (per-sensor mean of squares, per-sensor drift, pooled drift, pooled Mahalanobis drift) to **both** monitors, picks each one's best on engines 51–100 only (the v1 test set, now only a validation set), keeps both at ≤ 2/50 healthy false alarms on the learning engines, then runs **once** on two sealed sets never touched before: FD003 train (100 engines, compressor + fan wear) and FD001 test + RUL (100 engines, records stop before failure).

| Sealed set | CausalTwin v2 (equations + levels) | Level monitor, same upgrade | CausalTwin v1 | Level monitor v1 |
|---|---|---|---|---|
| A: FD003, caught / false / median lead | 75 / 25 / 121 | **83** / 17 / 126 | 58 / 42 / 73 | 58 / 42 / 114 |
| B: FD001 test, caught / false / median lead | 76 / 2 / 121 | **77** / 1 / 120 | 35 / 22 / 105 | 65 / 18 / 114 |

**Honest result: gap mostly closed, still narrowly behind.** Our alarm improved a lot (35 → 76 and 58 → 75 caught) and beats the *old* level monitor, but the level monitor given the same upgrade still catches more, because our extra sensitivity also fires more often in the healthy part. It never alarmed later than the level monitor on an engine both caught (by construction, since it contains it). The reason is structural: re-learning the graph from each engine's own healthy cycles, offsets removed, leaves 3 directed links instead of 47 (`results/cmapss_v2_links.json`), so most of the 47 describe how engines differ from each other, which is largely wear. Wear therefore looks normal to the equations. For slow wear, watch levels; the equations earn their keep when a mechanism changes.

**Round 3 (3 Dec): six operating conditions, data never used before (`scripts/cmapss_multi.py`, protocol committed first in `docs/cmapss-multicondition-preregistration.md`).** In FD002/FD004 the engines fly 6 conditions and sensor levels jump with each one. The twin treats the condition as a cause of every sensor (per-condition main effect, sensor links learned by PCMCI+ from each engine's own healthy cycles, coefficients per condition). Learning = FD002 engines 1–130, validation = 131–260, false-alarm budget ≤ 5/130 for every monitor; sealed sets run once. A "win" was defined in advance as catching more engines than the per-condition level monitor on **both** sealed sets.

| Sealed set: caught / false / median lead | CausalTwin (condition-aware equations) | Level monitor, per condition (headline) | Level monitor, one normalisation |
|---|---|---|---|
| C: FD004 train, 249 engines | **241** / 8 / 113 | 208 / 41 / 123 | 236 / 13 / 103 |
| D: FD002 test + RUL, 259 engines | 152 / 5 / 105 | **173** / 5 / 119 | 162 / 11 / 110 |

**Honest result: split decision, so no win by our own rule.** Ahead on FD004 (mostly because the per-condition level monitor fires early on 41 healthy engines), behind on the FD002 test records. Where both alarm, the level monitor is usually earlier (165 vs 30 engines on FD004, 113 vs 21 on FD002 test). Only 2 sensors got a learned equation here, so the twin is a quieter monitor rather than a better one.

## Real hardware: Causal Chambers wind tunnel

**What the data is.** Causal Chambers (Gamella, Peters and Bühlmann, *Nature Machine Intelligence* 2025; data CC BY 4.0, https://causalchamber.org) is a small **physical lab rig**, not an industrial plant: a wind tunnel with two fans, a motorised hatch, barometers, fan-speed and current sensors, a microphone and two potentiometers. The authors publish its causal graph and real experiments where one actuator is switched at random and everything else is held fixed. This is our only test on real measurements with a known answer.

**Protocol**, committed before the one run (`docs/causal-chambers-preregistration.md`): app defaults (lag 1-3, alpha 0.01, no FDR), nothing tuned. The twin learns from each of the 16 real runs where all five actuators wander at random (about 1,000 rows, one every 0.3 s), then is scored on the published graph (26 actuator → sensor links among 16 variables) and on 12 real randomised experiments (132 actuator-sensor pairs: 62 real effects, 61 real nulls, 9 unclear). `scripts/chambers_eval.py` → `results/chambers.json`.

| Mean over 16 runs | CausalTwin (actuators marked as operator inputs) | Plain correlation | Granger | All-sensor regression (what SHAP on a linear model reads) | Every lever → every sensor (no data) |
|---|---|---|---|---|---|
| Graph F1 (precision / recall) | 0.29 (0.25 / 0.36) | 0.24 (0.18 / 0.38) | 0.29 (0.18 / 0.66) | n/a | **0.64** (0.47 / 1.00) |
| Best lever per sensor, vs. real experiments | 59% | **79%** | n/a | 70% | n/a |
| Direction of a real effect right | **59%** | 43% | n/a | 57% | n/a |
| Says "no effect" where there is none | 53% | **92%** | n/a | 41% | n/a |
| Size within 2x of the real effect (right-direction cases) | 62% | **90%** | n/a | 33% | n/a |

**Verdict: mostly a loss.** By the rule written before the run the twin "beats" both data-driven graph baselines, but its margin over Granger is 0.001 and Granger is better on 10 of 16 runs, so we call it a tie. All three methods lose badly to simply assuming every lever affects every sensor. On the lever question, plain correlation wins.

**Why, as far as we can tell** (diagnosis after the run, not tested): the experimenters moved the five actuators as independent random walks, so the training data is itself a randomised experiment, and in that setting the correlation between a lever and a sensor *is* the causal effect. Correlation's usual failure (a look-alike sensor) cannot happen between a randomised lever and a sensor. The twin, in contrast, only learns links with a delay of at least one sample (0.3 s), while the fans respond within one sample, so it routes effects through sensor-to-sensor links instead (for example current_in → pressure_upwind, found in all 16 runs; the published graph treats these sensors as readings, not causes, although a fan's speed does physically drive pressure). It also fits straight lines to a rig where pressure goes roughly with fan speed squared. What this says about CausalTwin: its edge is in observational plant data with look-alike sensors and slow dynamics (our simulator), not in fast, already-randomised lab data.

## Real hardware: Causal Chambers light tunnel

**What the data is.** The second Causal Chambers rig from the same lab: a **physical light tunnel**, not an industrial plant. An RGB light source, two motorised polarisers and six LEDs shine on infrared and visible-light sensors; angle encoders and the light source's current draw are also measured. The authors publish its causal graph (39 actuator → sensor links among the 20 variables we use) and real interventions where one actuator's range is shifted.

**Protocol**, committed before the one run (`docs/causal-chambers-light-tunnel-preregistration.md`). Before writing it we checked the design (not the scores) and wrote down our prediction: in the training file every actuator gets a fresh random value at every step and the light responds within the same step, so the app's twin, which only learns links with a delay of at least one step, should find almost nothing. We ran the app's twin unchanged anyway, plus one **declared variant that is not in the app**: PCMCI+ allowed to learn same-step links. Training: `actuators_white.csv` in 10 blocks of 2,000 rows. Effects: 16 real intervention files x 9 sensors = 144 pairs (55 real effects, 82 real nulls). `scripts/chambers_lt_eval.py` → `results/chambers_lt.json`.

| Mean over 10 blocks | App twin | Same-step variant (not in the app) | Same-step correlation | Granger | All-sensor regression | Every lever → every sensor (no data) |
|---|---|---|---|---|---|---|
| Graph F1 (precision / recall) | 0.03 (0.16 / 0.02) | 0.32 (**0.55** / 0.23) | 0.35 (0.29 / 0.44) | 0.02 | n/a | **0.57** (0.39 / 1.00) |
| Best lever per sensor, vs. real interventions | 0% | 81% | **98%** | n/a | 73% | n/a |
| Direction of a real effect right | 1% | 51% | **62%** | n/a | 57% | n/a |
| Says "no effect" where there is none | 97% (it claims almost nothing) | **100%** | **100%** | n/a | 97% | n/a |
| Size within 2x (right-direction cases) | n/a (no hits) | 72% | **81%** | n/a | 63% | n/a |

**Verdict: a loss, as predicted.** The app's twin is the wrong tool for a system with no delays: it found under one correct link per block. Allowing same-step links fixes most of that (graph F1 0.03 → 0.32, best lever 0% → 81%, and the highest graph precision of any data-driven method), but it still loses to plain correlation, for the same reason as in the wind tunnel: the actuators are randomised, so correlation is already causal. The variant is a finding about what the app would need, not something the app does.

## Plant-change alarm: is yesterday's fix still good?

`python scripts/stale_fix.py` → `results/stale_fix.json` (simulated, about 2 minutes). Code: `causaltwin/drift.py`.

Every equation of the twin predicts its variable one step ahead. While the plant is unchanged, the standardised prediction errors have a mean square of about 1. When a mechanism changes, only the equations that changed start to miss; downstream variables still follow their own equations. So the alarm says **that** the plant changed and **where**. After an alarm, the twin re-learns from the next 800 steps and re-checks every fix it had offered.

**Protocol, fixed before the run.** Twin learned on steps 0–1,500, monitoring from 1,500, and the plant changes at 2,000 (coolant loses half its effect, spindle speed starts heating the motor). Window 200 steps, checked every 25. The threshold is the largest statistic seen on 50 machines that never change (seeds 4000–4049). It was then evaluated on 100 new changing machines (3000–3099) and 100 new unchanged ones (5000–5099). Baseline: the same monitor on the KPI alone, calibrated the same way.

| | **CausalTwin equation monitor** | KPI monitor |
|---|---|---|
| Change caught (100 machines) | **99** | 2 |
| Median / 90th-percentile delay | **149 / 249 steps** | 1,199 steps (2 caught) |
| False alarm on 100 machines that never change (2,000 steps each) | 5 | 1 |
| False alarm before the change on the 100 changing machines | 1 | 0 |
| Changed mechanism named (motor temperature equation) | **98 / 100** | n/a |

Every fix the old twin had offered, re-checked after the change (99 machines):

| Fix offered before the change | Old twin promised | Real cut after the change | Re-learned twin says |
|---|---|---|---|
| load −11.8% (average) | 51% | 49% | 50% |
| coolant flow +14.7% | 51% | **27%** (stale) | **28%** |
| spindle speed −16.8% | 51% | 81% | 81% |

The re-learned twin's error on these fixes is **5.8 points**, against 19.2 for the old twin. It flags 98 of the 99 stale coolant fixes (real cut below 40%), and wrongly flags 13 of 198 fixes that were still fine.

**Limits.** The fix that was actually deployed, load, stayed valid in this simulator: 49% real cut after the change. So the alarm's value here is knowing *which* options went stale and *why*, not rescuing the deployed fix. The re-planned fix (spindle speed, a smaller change: 8.2% against 11.7%) is learned from only 800 steps and lands further from the 50% target on average (6.5 against 3.5 points). The monitor watches the twin's equations, so a change in a mechanism the twin never learned (for example a link it missed) shows up only through its effects. The false-alarm rate (5 in 100 machines per 2,000 steps) is set by one threshold; a stricter threshold trades it for delay.

## Event data and live updating

The challenge asks the twin to ingest **event data** as well as time series, and to keep **updating continuously**. Both are in the app under Data.

**Your data & events.** Upload a sensor CSV (a time column such as `timestamp`, `Time` or `date`, plus numeric columns) and, optionally, an event log (`timestamp`, `event`). Text columns (machine id, product type) and row numbers are left out and listed; yes/no failure flags are read as 0/1. Uploads are analysed live on a small free server, so at most 2,000 rows and 10 columns are used (a 6,000 × 16 upload took 304 CPU-seconds in the red-team test). Each event is aligned to the first sensor sample at or after it, and each event type becomes an *event intensity*: it jumps by 1 when the event happens and fades with a chosen half-life. "Maintenance 20% more often" is then a 20% higher mean intensity, which the twin simulates like any setpoint. Events named `failure` become the failure label. The page then runs the same engine (PCMCI, twin, smallest fix) and labels every input as direct cause, indirect cause, look-alike or no link. Code: `causaltwin/events.py`, `causaltwin/pipeline.py`.

The demo machine (SIMULATED, `scripts/events_demo.py`, seeds 11–30) logs three event types, each a different trap:

| Event | Truth | Result on 20 machines |
|---|---|---|
| maintenance | lowers bearing stress for a while (real cause) | found as a cause 20/20, right direction 20/20 |
| fan alarm | fires on high fan current, a symptom of heat | rejected 20/20 (correlation calls it a cause on 16) |
| shift change | every 8 hours, does nothing | rejected 18/20 |

"Maintenance 30% more often": the twin predicts a 5.2% cut in failure probability on average, the re-simulated machine gives 6.0% (mean error 1.6 points, max 4.5). False causes seen across the 20: shift change 2, lube pressure 2, fan current 1. The demo shown in the app is a typical machine (seed 13), not the best one.

**Live monitor.** The twin is learned from the first 1,500 steps, then follows the stream. Each step it tracks failure risk and runs the plant-change alarm above on every equation. After an alarm it collects 800 new steps, re-learns the graph and the twin, re-plans the smallest fix, and reports which links appeared or vanished and what the old fix is now predicted to do. On the simulated machine the alarm fires after the change at t = 2000 on the motor temperature equation, and the re-plan switches from load to spindle speed. Code: `causaltwin/live.py`. Limits: the 800-step refit is a fixed wait, and the alarm misses most half-size changes (see stress round 3).

## Results: AI4I 2020 (synthetic data with published rules)

AI4I 2020 Predictive Maintenance (UCI, CC BY 4.0): a **synthetic** dataset (UCI: synthetic data that reflects real predictive maintenance), 10,000 rows, 339 failures. Each row is one data point, not a separate machine; below, "machines" means rows. Its documented generator states which physical thresholds cause each failure mode, so the true mechanism is known. Row and failure-mode counts are checked against the published ones on load. `python scripts/ai4i_twin.py` → `results/ai4i.json`.

| Failure rule | Published | Learned from data |
|---|---|---|
| Heat dissipation: temperature difference (K) | 8.6 | 8.60 |
| Heat dissipation: rotational speed (rpm) | 1380 | 1380 |
| Power too low / too high (W) | 3500 / 9000 | 3496 / 9001 |
| Overstrain, type L / M / H (min·Nm) | 11000 / 12000 / 13000 | 10,999 / 12,129 / 12,554 |

- 287 rows sit inside a learned failure region, and all 287 actually failed.
- A smallest speed/torque fix within ±30% exists for 282 of them. All 282 clear the **published** rules, not just the learned ones. Median total change: 5%.
- 144 of the fixes need speed or torque to go **up**. Torque has the highest correlation with failure, so a correlation-driven rule says "reduce torque". Applied as "reduce torque 10%", it fixes 109 of 287, and none of the 31 low-power machines.

## Explaining one failure after the fact

`python scripts/counterfactual_eval.py` → `results/counterfactual.json` (simulated).

For any single failure, CausalTwin answers two questions with Pearl's three counterfactual steps on the fitted twin: recover each variable's noise from the data (abduction), change the equations (action), replay the same noise (prediction).
- **Why did it happen?** Remove one variable's surprises in the 20 steps before the failure and see how much lower bearing stress would have been.
- **What would have prevented it?** Apply a 10% setpoint change 20 steps earlier. Failure happened because a random draw fell below P(failure | KPI), so the chance it would *not* have happened is (p_observed − p_counterfactual) / p_observed.

**Checked against the simulator** on all 334 failures in regime 1, by replaying history with the same change and the same random draws:

| Change 20 steps earlier | Twin: mean chance avoided | Simulator: actually avoided | Brier score, twin / constant guess |
|---|---|---|---|
| load −10% | 48% | 49% | 0.166 / 0.250 |
| coolant_flow +10% | 41% | 40% | 0.177 / 0.240 |
| spindle_speed −10% | 38% | 36% | 0.176 / 0.229 |
| fan_current (decoy) +10% | 0% | 0% | 0 / 0 |

Calibration for load −10%: when the twin said 0–20%, 10% were avoided; 40–60% → 50%; 80–100% → 82%. These are probabilities, so a single case can still go the other way.

**Out-of-sample check on regime 2** (`python scripts/counterfactual_eval.py 1` → `results/counterfactual_regime2.json`). The method was built and checked on regime 1 only. On the 188 failures after the coolant degrades, with a twin fitted to regime 2:

| Change 20 steps earlier | Twin | Simulator | Brier, twin / constant |
|---|---|---|---|
| spindle_speed −10% | 52% | 54% | 0.089 / 0.248 |
| load −10% | 40% | 40% | |
| coolant_flow +10% | 18% | 20% | |
| fan_current (decoy) | 0% | 0% | |

Calibration for spindle_speed −10% (stored under `calibration_load`, see `calibration_variable`): one bin is off, when the twin said 20–40% (13 failures) 46% were avoided.

## Hidden confounders and the next-best experiment

`python scripts/experiment_demo.py` → `results/experiment.json` (simulated).

Observational data cannot always separate a cause from a look-alike. If ambient temperature is **hidden** from the engine, PCMCI finds `fan_current → motor_temp`, the twin believes the fan matters, and it overestimates the effect of load. Its recommendation (reduce load 6.5%) gives a real cut of only 37%. A latent-confounder method (LPCMCI) did not fix this here: it also oriented the fan link as causal.

CausalTwin instead **designs the smallest safe test** for each lever (`causaltwin/experiment.py`):
- **Switchback design.** The change is switched on and off in blocks of 30 steps, in alternating order (on-off, off-on, ...), so slow drifts such as the weather cancel out. The first 15 steps of each block are skipped while the process responds.
- **Sized from data.** The per-cycle noise is measured on past data with a placebo split. The number of cycles gives 90% power to detect an effect two thirds as large as the twin predicts, because a twin with a hidden confounder can overestimate.
- **Safe direction.** Each lever is moved in the direction the twin says lowers risk.

Each test is run on the simulated plant with fresh noise:

| Lever | Test | Twin predicted | Measured (95% interval) | Verdict | Same verdict in 50 reruns |
|---|---|---|---|---|---|
| load | −15%, 32 cycles (1,920 steps) | −3.43 | −2.27 (−3.32 to −1.23) | confirmed | 47 / 50 |
| coolant_flow | +15%, 47 cycles (2,820 steps) | −2.82 | −1.80 (−2.66 to −0.95) | confirmed | 47 / 50 |
| fan_current | −30%, 44 cycles (2,640 steps) | −2.92 | +0.04 (−1.21 to +1.29) | **no effect** | 44 / 50 |
| spindle_speed | needs more than 3,000 steps | | | not tested | |

Dropping the refuted fan link raises the real cut from 37% to 42%. Using the measured effect sizes for the confirmed levers moves the recommendation to "reduce load 10%", the same fix the full twin finds, with a real cut of **52%**. In the 50 reruns the fan test wrongly reported an effect 5 times (4 confirmed, 1 opposite sign), and each real lever was wrongly reported as having no effect once.

**Stress test on 10 noise replicates: the 37% → 52% above is a favourable case.** `python scripts/stress_experiment.py` → `results/stress_experiment.json` repeats the whole loop (hide the confounder, learn the twin, test every lever, update, recommend) on 10 new noise seeds of the plant and applies each recommendation to that machine's simulator.

| | Result |
|---|---|
| Decoy looks causal to the twin when the confounder is hidden | 10 / 10 machines |
| Decoy test verdict | **no effect 8**, inconclusive 2, **confirmed 0** |
| Real-lever test verdicts (30 lever tests) | confirmed 22, inconclusive 2, not tested 2 (over budget), **wrong 4** (3 "no effect", 1 opposite sign) |
| Average real cut, before → after the experiments (target 50%) | **36% → 40%**; closer to target on 4 / 10 machines, further on 4 / 10 |
| Variant: use every measured effect, even unconfirmed | 38% average, one machine at **−71%** (more failures). Not shipped. |

What this means: a test sized to *detect* an effect reliably separates a cause from a look-alike, and it never confirmed the decoy. It does not measure the *size* of the effect precisely (in the demo above the 95% interval is about ±45% of the effect), so the corrected recommendation improves only modestly on average. Halving that uncertainty needs 4× longer tests. The app shows the experiment as a way to **rule out a false lever**, not as a guaranteed better fix.

### Which test next? Decision-focused experiments

`python scripts/experiment_curve.py` → `results/experiment_curve.json` (simulated, about 40 s).

The screening tests above answer "is this lever real?". The next question is how to spend a limited test budget so that the **fix** gets right. The recommended fix is sized from one lever's effect, so that effect decides whether the fix hits its target. CausalTwin therefore tests the lever its current fix is built on, combines the measurement with the twin's belief (precision-weighted, `experiment.posterior_effect`), re-plans, and moves to the runner-up once the effect is known to within 10% (`experiment.next_lever`).

**Protocol, fixed before the run.** 50 noise replicates of the simulated plant (seeds 2000–2049), confounder hidden, so the twin overestimates the effect of load and coolant by about 38% on average and its fix undershoots. Rounds of 600 plant steps (10 switchback cycles), 10 rounds. Every policy gets the same noise in each round. Prior uncertainty of every effect: 50% of the twin's estimate. After each round the fix is re-planned and applied to the machine's simulator.

| Plant steps spent on tests | 0 | 1,200 | 3,000 | 6,000 |
|---|---|---|---|---|
| **Decision-focused (CausalTwin)**: average gap to the 50% target | 12.8 pts | **8.2** | **6.7** | **4.9** |
| Round-robin over all four levers | 12.8 | 10.7 | 8.2 | 7.1 |
| Random lever each round | 12.8 | 11.5 | 9.4 | 8.8 |
| No experiments | 12.8 | 12.8 | 12.8 | 12.8 |
| Decision-focused: machines within 5 pts of target | 4 / 50 | 18 / 50 | 25 / 50 | 27 / 50 |

Averaged over rounds 1–10, decision-focused is closer to target than round-robin on 35 of 50 machines (Wilcoxon p = 0.0006) and than random on 37 (p = 0.00007). Average real cut after 6,000 steps: 47% against 44% (round-robin), 43% (random) and 37% (no experiments). No policy ever produced a fix that made failures worse.

**Limits.** The curve is not smooth: an unlucky round can move the fix away from target before the next one corrects it. 23 of 50 machines are still not within 5 points after 6,000 steps. The policy almost never spends a round on the decoy (0.04 rounds per machine), because the decoy never carries the fix; refuting it is what the screening tests above are for. The 50% prior uncertainty was set from the head-to-head result, not tuned on this run.

## Industrial benchmark: Tennessee Eastman Process

The Tennessee Eastman Process (TEP) is the standard benchmark for fault diagnosis in process plants: a simulator of a real chemical plant written by Eastman Chemical (Downs & Vogel 1993), here with the closed-loop data of Russell, Chiang & Braatz (2000). 52 sensors and valves, one sample every 3 minutes. **It is not our simulator, and it is not real plant data.** `python scripts/tep_rca.py` → `results/tep.json` (downloads the files if missing).

**Task:** a fault starts; which of the 52 variables is the root cause? CausalTwin learns the graph from 500 samples of normal operation with PCMCI+ (lagged and same-sample links, about 12 s), fits one equation per variable, and ranks variables by how much *their own* equation breaks after the fault. Downstream symptoms still follow their equations, because their causes explain them.

**Protocol, fixed before the test run:**
1. The ground truth (`ROOT_SITES` in `causaltwin/tep.py`: the variables at the equipment where each disturbance enters, from the Downs & Vogel disturbance table) was committed to git before any diagnosis was run. Faults with no measured variable at their location (3, 9, 10, 13) or an undocumented location (16–20) were excluded up front.
2. The method was chosen on the training fault files (`dXX.dat`) and run once on the test files (`dXX_te.dat`), first 3 hours after the fault.

| Method (test files, 12 faults) | True root cause ranked #1 | In top 3 |
|---|---|---|
| Loudest symptom (largest deviation from normal) | 3 | 4 |
| First alarm (first variable outside its normal 99.9% band) | 5 | 7 |
| **CausalTwin** (largest mechanism break) | **5** | **7** |

CausalTwin beats the loudest-symptom rule and **ties** the first-alarm rule; it does not beat it.

**Sensitivity to the 3-hour window** (`python scripts/tep_window_sensitivity.py` → `results/tep_window_sensitivity.json`; reported only, not used to choose). Test files, top 1 / top 3 out of 12:

| Window after the fault | Loudest symptom | First alarm | CausalTwin |
|---|---|---|---|
| 1 h (20 samples) | 4 / 6 | 5 / 7 | 4 / 7 |
| **3 h (60, the chosen window)** | 3 / 4 | 5 / 7 | **5 / 7** |
| 6 h (120) | 3 / 4 | 5 / 6 | 4 / 6 |
| 10 h (200) | 3 / 4 | 5 / 6 | 3 / 6 |

The first-alarm rule is steadier than CausalTwin across windows. With longer windows, faults spread through the control loops and CausalTwin's top 1 drops; it matches first alarm only at 3 h. The honest claim is: comparable to first alarm on root-cause ranking, clearly better than the loudest symptom, with the added benefit that it also explains *which equation* broke. Misses are listed per fault in the app: faults 15 and 21 (a sticking or frozen valve) barely move the process in 3 hours, and no method ranks their cause in its top 10.

Full disclosure of how the method was reached: a first version with lagged links only was run on both the training and test files and tied the baselines on both (test: 4 / 12 top 1). Same-sample links were then added for a physical reason (at 3-minute sampling a valve changes its flow within one sample), checked on the training files (7 / 12 top 1 there), and run once more on the test files. The test files had therefore been seen once before the final run.

## Scaling: more sensors

`python scripts/scaling.py` → `results/scaling.json` (simulated random sparse lagged models, 2,000 steps, one seed per size, one CPU core).

| Sensors | PCMCI discovery | Links found / true (α = 0.01) | Precision | **With false-discovery-rate control** | Twin fit | Smallest-fix search | Change monitor, 2,000 steps |
|---|---|---|---|---|---|---|---|
| 9 | 2.4 s | 15 / 13 | 0.87 | **13 / 13, precision 1.00** | 4 ms | 22 ms | 7 ms |
| 20 | 15.5 s | 39 / 27 | 0.69 | **27 / 27, precision 1.00** | 10 ms | 29 ms | 8 ms |
| 52 | 164 s | 152 / 75 | 0.49 | **75 / 75, precision 1.00** | 33 ms | 27 ms | 9 ms |
| 100 | 1,148 s (19 min) | 444 / 148 | 0.33 | **152 found, 148 true, precision 0.97** | 67 ms | 65 ms | 14 ms |

Peak memory of the whole run: 807 MB.

Recall was 1.00 at every size.

What this shows:
- **The live parts do not grow with the plant.** What-if, smallest fix and the change monitor stay in milliseconds at 52+ sensors, so the app stays interactive. Only discovery is heavy, and it runs offline (once per plant, then again after a change alarm).
- **Discovery is the bottleneck.** PCMCI time grows roughly with the cube of the number of sensors on one core. Each target variable's parent search is independent, so it parallelises across cores and machines; that is not implemented here.
- **Many sensors means many tests, so false links appear by chance.** At α = 0.01 without correction, half the links found at 52 sensors were false. Benjamini–Hochberg false-discovery-rate control on the same run removed every false link up to 52 sensors and left 4 false links among 152 at 100 sensors, while keeping every true link. `run_pcmci(..., fdr_method="fdr_bh")` turns it on. The 9-sensor demo machine keeps the uncorrected setting its published results were produced with; on that machine both settings give the same causes of the KPI (`tests/test_core.py`).
- **Limits.** One seed per size, random sparse linear graphs with 1–2 parents per variable. Dense or non-linear plants will be slower and harder.

## Stress tests

`python scripts/stress_method.py` → `results/stress_method.json` reruns the whole method on fresh noise seeds of the simulated plant: 20 seeds with 2,000 steps, 10 seeds each with only 500 and 300 steps, and 10 seeds with double sensor noise. Each recommended fix is applied to that simulator and the real cut in failure probability is compared with the predicted one.

| Setting | Decoy rejected | True causes found | Correlation flags decoy | Fix error, mean / max (pts) | Simulator inside 90% range |
|---|---|---|---|---|---|
| 2,000 steps | 19 / 20 | 20 / 20 | 20 / 20 | 0.9 / 3.0 | 19 / 20 |
| 500 steps | 10 / 10 | 10 / 10 | 10 / 10 | 2.9 / 5.9 | 10 / 10 |
| 300 steps | 10 / 10 | 10 / 10 | 10 / 10 | 3.5 / 8.3 | 9 / 10 |
| 2,000 steps, double noise | 9 / 10 | 10 / 10 | 10 / 10 | 1.3 / 2.7 | 9 / 9 |

**Bug the stress test found, and the fix.** The first version had no background knowledge. On short data it sometimes found a false link *into* ambient temperature (for example `load → ambient_temp`). Ambient temperature is very persistent, so the fitted twin amplified that small false link, and for seed 5 with 500 steps it recommended *raising* load by 12%. Applied to the simulator, that would have made failures 55% more likely. Before the fix the fix error with 500 / 300 steps was 17.1 / 18.8 pts on average and up to 106 / 121 pts. Declaring the exogenous variables removed every wrong-direction recommendation (0 of 50 runs now). `tests/test_regressions.py` locks this in.

When the decoy is accepted (1 run at 2,000 steps, 1 with double noise), its fitted effect on the KPI is at most 0.02, so the twin still reports changing it as negligible.

**App.** Current state (3 Dec, script output and `docs/QA-REPORT.md`, not `results/`): `python scripts/drive_app.py` drives every control in both regimes through Streamlit's test runner, 109 interactions, 0 errors. The QA report covers 6 browser viewports, upload fuzzing and a load ramp: memory reaches about 490 MB at 25 concurrent sessions, so the free Render plan holds about 20. Earlier versions of the app (1–2 Dec, before the 5-page redesign) were driven with 337–540 interactions and a 30-session load test, all with 0 errors; those runs are superseded.

## Stress test round 3: the newest claims under harder conditions

`python scripts/stress_round3.py` → `results/stress_round3.json` (simulated, new seeds, about 10 minutes). Each claim above was re-run outside the conditions it was measured in.

**Head-to-head, 100 new machines per variant** (average real cut · best lever picked · made failures worse):

| Variant | Correlation | Granger | SHAP | **CausalTwin** | Oracle |
|---|---|---|---|---|---|
| 500 steps of data | 4% · 2 · 0 | 31% · 11 · 0 | 19% · 18 · 17 | **47% · 99 · 0** | 47% |
| Double sensor noise | 0% · 0 · 0 | 14% · 5 · 0 | 10% · 22 · 13 | **21% · 100 · 0** | 21% |
| 5% change instead of 10% | 0% · 0 · 0 | 16% · 5 · 0 | 10% · 17 · 11 | **25% · 100 · 0** | 25% |
| 20% change | 1% · 0 · 0 | 52% · 5 · 0 | 28% · 17 · 11 | **74% · 100 · 0** | 74% |
| **Non-linear plant** (causes act through a saturating curve) | 0% · 0 · 0 | 5% · 1 · 0 | 12% · 17 · 23 | **42% · 89 · 0** | 42% |

On the non-linear plant, which breaks the twin's linear assumption, CausalTwin picked the best lever on 89 of 100 machines and never made failures worse, but its predicted cut was off by 6.4 points on average (1 point on the linear plant). This answers the obvious objection to the head-to-head, partly: one kind of non-linearity, not all.

**Decision-focused experiments, 50 machines** (gap to target after 1,200 / 3,000 / 6,000 test steps, points):

| Variant | Decision-focused | Round-robin | Random | Better than round-robin |
|---|---|---|---|---|
| Prior uncertainty 25% | **7.0 / 5.7 / 4.6** | 9.4 / 8.9 / 6.9 | 11.8 / 9.8 / 8.1 | 40 / 50 (p < 10⁻⁶) |
| Prior uncertainty 100% | **8.4 / 7.6 / 5.7** | 11.3 / 9.9 / 8.7 | 11.9 / 10.4 / 9.4 | 38 / 50 (p = 0.00004) |
| 50% (as fixed), 50 new machines | 8.5 / **6.3 / 5.6** | 8.4 / 8.8 / 7.4 | 11.4 / 10.5 / 9.2 | 34 / 50 (p = 0.003) |

The advantage held in every variant, but on the new machines it only appears after the first two rounds (8.5 against 8.4 after 1,200 steps). **Bug found and fixed:** with a 100% prior, one machine's posterior left no lever able to reach the target, and the loop crashed. `next_lever` now tests the levers that help most at the maximum change in that case; `tests/test_experiment_curve.py` locks this in.

**Plant-change alarm, 100 changing + 100 unchanged new machines per variant:**

| Variant | Caught | Median delay | Mechanism named | False alarms (unchanged / before change) | KPI monitor caught |
|---|---|---|---|---|---|
| Original change, new seeds | **100** | 149 steps | 100 | 4 / 0 | 3 |
| Change at t = 3,000 (3,000 monitored steps) | **98** | 124 steps | 98 | 7 / 2 | 5 |
| **Change half as large** | **37** | 524 steps | 36 | 4 / 0 | 4 |

The alarm is reliable for a change of the size in the demo and weak for one half as large. A cumulative alarm (`drift.cusum`, k = 0.1, threshold set the same way on the same 50 calibration machines) was tried after this result. An earlier run quoted 69 / 100 but its output was not saved, so it was re-run (`python scripts/alarm_baselines.py` → `results/alarm_baselines.json`, protocol in `docs/review-reruns-preregistration.md`): it caught **72 / 100** half-size changes (median delay 749 steps) and 100 / 100 full-size ones, with 7 false alarms per 100 unchanged machines, and it is slower on the full-size change (median 193 against 149 steps). It ships as an option; the headline numbers above still use the window alarm. When the re-learned twin did run after a half-size change, it again predicted the coolant fix's real cut well (41% against a real 39%; the old twin said 51%).

**Everything else re-run on the merged code:** `stress_method.py`, `stress_experiment.py` and `counterfactual_eval.py` reproduce their earlier results exactly. The app checks of that day (337 interactions, 30-session load test, 0 errors) were on the earlier app design; the current numbers are in the App paragraph above.

## Twin Analyst: plain-English questions, answered from the twin

A floating **Twin Analyst** button on every page opens a chat panel. It answers questions such as "What is the smallest fix?", "What if I cut load by 10%?" or "Does fan current matter?".

- **Grounded in seven read-only tools** that call the twin's own code (`ctui/assistant.py`): current risk, ranked causes, what-if (with a 90% range for one setpoint), smallest fix, change alarm, next experiment, and the last failure's counterfactual explanation.
- **Every number is checked.** After each answer, every number in the text is matched against the numbers in the tool results (allowing rounding and fraction → percent). The panel shows "All N numbers checked against the twin", or flags the ones it could not find.
- **"How I got this"** under each answer lists every tool call with its input and raw JSON output.
- **Two modes.** With an API key on the server, a language model chooses the tools and words the answer. Provider order: **Google Gemini** if `GEMINI_API_KEY` is set (free AI Studio key; `gemini-3.8-flash`, falling back to `gemini-3.5-flash-lite` on a rate limit, overload or timeout; override with `CT_GEMINI_MODEL` / `CT_GEMINI_FALLBACK_MODEL`), else **Claude** if `ANTHROPIC_API_KEY` is set (`claude-opus-5-5`, low effort). Without a key, a keyword router picks the tool and fills a fixed sentence, so the panel still works offline and nothing leaves the server. API errors, timeouts (15 s in total per answer, both models included) and limits fall back to the template answer. The suggested questions in the panel are always answered instantly from the template. When the template cannot match a typed question it says so instead of answering a different one.
- **Caps so a public demo can't drain the key:** 15 AI answers per browser session, 3 s between questions, 60 per hour and 300 per day for the whole server (env vars `CT_ASSISTANT_SESSION_LIMIT`, `CT_ASSISTANT_HOURLY_LIMIT`, `CT_ASSISTANT_DAILY_LIMIT`), questions cut at 400 characters, at most 5 tool rounds, and repeated first questions served from a cache.
- **Free-tier privacy note:** on Gemini's free tier Google may use prompts to improve its products. The prompts hold the visitor's question and the twin's tool results (simulated-machine numbers only); the panel tells visitors not to type anything private.
- **Setting the key on Render:** get a free key at Google AI Studio (aistudio.google.com → Get API key), then Dashboard → the `causaltwin` service → Environment → Add environment variable `GEMINI_API_KEY` → Save (Render redeploys). Never put it in the repository; `.env` and `.streamlit/secrets.toml` are git-ignored.

The causal engine itself does not use a language model. The model only picks which twin computation to run and phrases the result.

## Limits (read before judging)

- **Linear and lagged only.** ParCorr assumes linear dependence. On a plant with saturating causes the twin still picked the best lever 89 / 100 times, but its size prediction error rose from 1 to 6 points (stress round 3). Strongly non-linear effects would need a different test (for example CMIknn), which is much slower.
- **Small plant changes are often missed.** The change alarm caught 37 / 100 changes half the size of the demo's; the optional cumulative alarm catches 72 / 100 (`results/alarm_baselines.json`).
- **Hidden confounders.** PCMCI assumes all common causes are measured. An unmeasured one does create a false link (shown above). The switchback test catches it (8 / 10 machines, never wrongly confirmed), but it takes plant time: 2,000–3,000 steps per lever here, spindle speed sometimes needed more than the 3,000-step budget, and 4 of 30 real-lever tests gave a wrong verdict. It does not size effects precisely: average real cut improved only from 36% to 40%.
- **Root-cause ranking on TEP depends on the window.** It ties first alarm at 3 h and falls behind it at 6–10 h (table above).
- **The decoy is not fully dead in regime 2.** With only 1,000 steps, `fan_current → bearing_stress` (lag 2) appears in 57% of bootstrap resamples. That is below the 90% trust threshold, so it is excluded, but it is not zero. In regime 1 its highest frequency is 23%.
- **The simulator is ours, and most results use one plant.** Every simulated "machine" has the same coefficients; only the noise differs. Only the lever-picking test was repeated on 200 different plants (196 / 200), and those plants all share the demo plant's causal structure. It shows the method recovers a known graph. It does not show the method works on every plant.
- **On simulated engine wear the alarm does not beat a level monitor.** NASA C-MAPSS (an external simulator): 75 vs 83 and 76 vs 77 engines caught on two sealed sets, and a split (241 vs 208, 152 vs 173) on six-condition data. The 99 / 100 plant-change result is on our simulator (a per-sensor level monitor caught 8 / 100 there).
- **No real plant data.** Every result here is on simulated or synthetic data: our simulator (one plant, many noise seeds), AI4I (synthetic), Tennessee Eastman and C-MAPSS (external simulators).
- **AI4I thresholds are learned with each failure mode's label,** on physically meaningful features (temperature difference, power, wear × torque). This recovers the mechanism from labelled data; it is not unsupervised discovery. Tool-wear failure is random within 200–240 min in the generator, so it has no single threshold. Overstrain for type H rests on only 2 failures.
- **Short data costs accuracy.** With 300 steps the fix error reaches 8 pts (table above). The trusted bootstrap graph needs more data than a single run.
- **Exogenous variables are declared by hand.** That is domain knowledge (an operator sets the load; the weather sets ambient temperature). A wrong declaration would hide real links into those variables.
- **Free hosting is slow.** The live demo runs on a free instance with a fraction of a CPU, so many simultaneous visitors will queue. A scheduled GitHub Action (`.github/workflows/keepalive.yml`) pings it every 14 minutes from 6 to 14 December so judges don't hit the 1–2 minute cold start.
- **Shift interventions.** A setpoint change moves the level and keeps the setpoint's natural fluctuation. A hard clamp would also remove that variance.

## Run it

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements-pipeline.txt -r requirements-dev.txt   # the app alone needs only requirements.txt
python scripts/day1_generate.py      # simulated data + naive baseline
python scripts/day2_discovery.py 100 # PCMCI + bootstrap (about 2.5 min on a laptop CPU)
python scripts/day3_twin.py          # twin, what-if, smallest fix, simulator check
python scripts/day4_dynamic.py       # sliding-window dynamic graph (about 20 s)
python scripts/ai4i_twin.py          # AI4I (synthetic): learned rules + smallest fixes (< 1 s)
streamlit run app.py                 # the app reads the precomputed results/
python scripts/stress_method.py     # stress test, 50 simulated machines (about 80 s)
python scripts/tep_rca.py            # Tennessee Eastman root-cause benchmark (about 30 s)
python scripts/experiment_demo.py    # hidden confounder + next-best experiment (about 20 s)
python scripts/counterfactual_eval.py   # single-failure explanations vs. simulator, regime 1 (about 60 s)
python scripts/counterfactual_eval.py 1 # same on regime 2 (out-of-sample check)
python scripts/stress_experiment.py     # next-best experiment on 10 noise replicates
python scripts/tep_window_sensitivity.py # TEP result vs. window length
python scripts/stress_round3.py        # newest claims under harder conditions (about 10 min)
python scripts/drive_app.py            # every app control, both regimes (about 2 min)
python scripts/scaling.py              # runtime and false links vs. number of sensors (about 25 min with 100)
python scripts/stale_fix.py            # plant-change alarm on 200 machines (about 2 min)
python scripts/experiment_curve.py      # which test next: 4 policies on 50 machines (about 40 s)
python scripts/head_to_head.py         # 600 episodes vs. correlation, Granger, SHAP (about 5 min, needs xgboost + shap)
python scripts/events_demo.py          # event-log demo machine + 20-machine check (about 25 s)
python scripts/robust_eval.py         # worst-10% robust fix, 50 machines
python scripts/logcheck_eval.py       # checking a fix on logged data, 50 machines
python scripts/nonlinear_eval.py      # nonlinear option, 100 machines
python scripts/fix_checks.py          # refutation checks, combined fix, call maintenance
python scripts/head_to_head_sealed.py # sealed re-run on 200 unseen seeds (run once; needs xgboost + shap)
python scripts/head_to_head_plants.py # same test on 200 different plants (run once; needs xgboost + shap, about 7 min)
python scripts/alarm_baselines.py      # plant-change alarm vs per-sensor level monitor, KPI monitor and CUSUM (about 4 min)
python scripts/alarm_baselines_posthoc.py  # post-hoc: level monitor with its own threshold per sensor
python scripts/cmapss_alarm.py        # NASA C-MAPSS FD001, alarm v1
python scripts/cmapss_alarm_v2.py select && python scripts/cmapss_alarm_v2.py sealed   # round 2 (sealed: run once)
python scripts/cmapss_multi.py select && python scripts/cmapss_multi.py sealed         # round 3, six conditions (sealed: run once)
python scripts/chambers_eval.py     # real lab wind tunnel (Causal Chambers), downloads ~100 MB, ~30 min
python scripts/chambers_lt_eval.py  # real lab light tunnel (Causal Chambers), downloads ~6 MB, ~6 min
python scripts/scrambled_clock_eval.py  # scrambled-clock control for the graph (run once; about 2 min)
python scripts/check_numbers.py        # number ledger: every quoted number re-read from results/*.json
pytest -q                            # 352 pass, 10 skip (4 Dec; skips need xgboost/shap or the causalchamber package)
# QA against a running app (streamlit run app.py), see docs/QA-REPORT.md:
python scripts/qa/e2e_browser.py       # every page x 6 viewports x every tab (Playwright)
python scripts/qa/e2e_upload.py        # 9 good, broken, hostile and oversized uploads
python scripts/qa/ws_load.py ws://localhost:8501/_stcore/stream 25   # 25 concurrent sessions
python scripts/day3_twin.py          # (re)writes the 90% ranges used by the app
```

No GPU. Everything runs on a CPU. The causal engine uses no language model and no external API; only the optional Twin Analyst calls Gemini or Claude, and only when an API key is set on the server.

## Repository layout

```
app.py                     Streamlit app: 5 pages (Diagnosis, Causes, Simulate & fix, Evidence, Data)
causaltwin/simulator.py    simulated machine + ground truth
causaltwin/baselines.py    lagged correlation, pairwise Granger, XGBoost + SHAP
causaltwin/discovery.py    PCMCI, bootstrap confidence, scoring vs truth
causaltwin/dynamic.py      sliding-window graph
causaltwin/drift.py        plant-change alarm (equation monitor)
causaltwin/events.py       event log -> event intensities, demo machine with events
causaltwin/pipeline.py     one call: any frame -> graph, look-alikes, smallest fix
causaltwin/live.py         live monitor: follow, alarm, re-learn, re-plan
causaltwin/twin.py         SCM fit, what-if, smallest fix, combined fix, call-maintenance verdict
causaltwin/refute.py       refutation checks: placebo, random common cause, split halves
causaltwin/nullcheck.py    scrambled-clock control for the whole graph
causaltwin/ledger.py       number ledger: checks quoted numbers against results/*.json
causaltwin/report.py       one-click incident report (Markdown)
causaltwin/robust.py       worst-10% (CVaR) robust fix over bootstrap twins
causaltwin/logcheck.py     check a fix on logged setpoint moves, without the simulator
causaltwin/nonlinear.py    nonlinear option: curves only the equations that bend
causaltwin/cmapss.py       NASA C-MAPSS loaders (FD001-FD004), alarm statistics, per-condition normalisation
causaltwin/chambers.py     Causal Chambers wind tunnel: published graph, real-experiment effects, scoring
causaltwin/chambers_lt.py  Causal Chambers light tunnel: published graph, interventions, declared same-step variant
causaltwin/ai4i.py         AI4I rule twin
causaltwin/tep.py          Tennessee Eastman root-cause diagnosis
causaltwin/experiment.py   next-best experiment: switchback design, sizing, analysis
causaltwin/counterfactual.py  single-failure explanation (abduction, action, prediction)
causaltwin/viz.py          graph drawing (colour-blind-safe palette)
scripts/                   reproducible pipeline that writes results/
data/                      simulated data, truth.json, ai4i2020.csv, tep/ (Braatz TEP files)
results/                   every number shown in the app and this README
```

## Disclosure

- **Libraries:** numpy, pandas, scipy, tigramite, statsmodels, streamlit, plotly, matplotlib, joblib, numba, pytest; xgboost and shap for the SHAP baseline only (offline); google-genai and anthropic for the optional Twin Analyst only.
- **Datasets:** our own simulator (simulated data, labelled as such everywhere); AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, CC BY 4.0; Tennessee Eastman Process data of Russell, Chiang & Braatz (University of Illinois), via github.com/camaramm/tennessee-eastman-profBraatz; NASA C-MAPSS turbofan degradation data (Saxena, Goebel, Simon & Eklund 2008, NASA Prognostics Data Repository, US Government work), FD001 and FD002 train/test/RUL, FD003 and FD004 train files via github.com/hankroark/Turbofan-Engine-Degradation.
- **AI assistance:** Claude (Anthropic) was used as a coding assistant to help write code and documentation.

## License

MIT
