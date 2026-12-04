# Real-hardware test on Causal Chambers (wind tunnel). Protocol fixed before any run (3 Dec 2026)

## Why
Every clean win so far comes from our own simulator. AI4I is synthetic rows, and C-MAPSS and
Tennessee Eastman are external simulators. Causal Chambers (Gamella, Peters and Bühlmann,
*Nature Machine Intelligence* 2025, https://causalchamber.org, CC BY 4.0) is **real
physical hardware**: a small lab wind tunnel with two fans, a motorised hatch, barometers,
tachometers, current sensors and a microphone. It is a controlled lab rig, **not an
industrial plant**. The authors publish a ground-truth causal graph for it, and real
randomised experiments where one actuator is switched and everything else is held fixed.

Nothing in our methods is changed or tuned for this test. Settings are the app's defaults.

## Data (downloaded through the authors' public bucket, md5-checked)
- **Training data:** `wt_walks_v1`, the 16 files `actuators_random_walk_1..16.csv`
  (about 1,000 rows each, one row about every 0.3 s). The five actuators (`load_in`,
  `load_out`, `hatch`, `pot_1`, `pot_2`) follow random walks; sensor settings are fixed.
  Each file is used on its own, so every method is scored 16 times.
- **Variables:** the 16 columns that vary in these files: the 5 actuators above plus
  `current_in`, `current_out`, `rpm_in`, `rpm_out`, `pressure_upwind`,
  `pressure_downwind`, `pressure_ambient`, `pressure_intake`, `mic`, `signal_1`,
  `signal_2`. If a column is constant in a file it is dropped for that file and the truth is
  restricted the same way.
- **Ground truth:** the published `wt` standard graph (`causalchamber.ground_truth`),
  restricted to these variables: 26 directed edges, all from an actuator to a sensor.
  Caveat stated with every result: it is a summary graph (no lags), and it treats the
  tachometers as measurements, so a learned `rpm -> pressure` link counts as a false
  positive even though a fan's speed physically drives pressure.
- **Interventional test data:** all 12 files `wt_validate_v1/validate_{load_in, load_out,
  hatch, pot}*.csv`. In each file one actuator is switched at random between two levels
  and the other four are held fixed (rows about 10 s apart in most files, so the tunnel
  settles). The real effect of the switched actuator on each of the 11 sensors is the
  difference in means between its high and low rows.

## Methods (one fit per training file)
- **Twin, no prior knowledge (M1):** `run_pcmci(tau_max=3, alpha=0.01)`, no FDR, which
  matches the app's upload tab.
- **Twin, actuators declared as operator inputs (M2):** same, with the five actuators
  passed as `exogenous`. This is the app's existing "operator setpoint" option. M2 is the
  primary twin.
- Twin effects come from `twin.fit_scm` on the discovered links, then
  `twin.total_effect(actuator, sensor) x (high - low)`.
- **Baselines for the graph:** (a) lagged correlation, `baselines.lagged_correlation_parents`
  with |r| >= 0.3 at lag 1-3, the baseline the app already shows; (b) pairwise Granger,
  `baselines.granger_parents`, p < 0.01, lag 1-3; (c) **knowledge only**, no data: every
  actuator causes every sensor (55 edges).
- **Baselines for the effects:** (a) **correlation slope**: OLS slope of the sensor on the
  actuator at the same time step, times (high - low); it claims an effect when |r| >= 0.3;
  (b) **all-sensor regression** (what a SHAP explanation of a linear predictive model
  reads off): OLS of the sensor on all 15 other variables at the same time step; the
  actuator's coefficient times (high - low); it claims an effect when that coefficient has
  p < 0.01.

## Metrics
Graph, per training file, on directed summary edges (self-links ignored, any lag counts):
precision, recall, F1 and SHD. Reported as the mean over the 16 files plus how many files
each method wins on F1 against the twin.

Effects, over the 12 experiments x 11 sensors = 132 pairs:
- A pair has a **real effect** when Welch's t-test gives p < 0.01 / 132, and is a **real
  null** when p > 0.05. Pairs in between are left out of I1 and I2.
- **I1 sign accuracy:** share of real-effect pairs where the method claims an effect with
  the right sign. Claiming nothing counts as wrong.
- **I2 null accuracy:** share of real-null pairs where the method claims no effect. The twin
  claims an effect when a directed path exists in its graph.
- **I3 best lever:** using the five main experiments (`validate_load_in`,
  `validate_load_out`, `validate_hatch_pressures` + `validate_hatch_rpms` pooled,
  `validate_pot_1`, `validate_pot_2`), for each sensor with at least one real effect, does
  the actuator with the largest predicted |effect| equal the actuator with the largest
  real |effect|? Each actuator is switched over its full range in these files.
- **I4 size:** on real-effect pairs with the right sign, median |log10(predicted / real)|,
  and the share within a factor of 2.

Each metric is the mean over the 16 training files.

## Decision rules, fixed now
- The twin **wins the graph test** only if M2's mean F1 is above both data-driven baselines
  (lagged correlation and Granger). Whether it beats the knowledge-only baseline is
  reported separately and never hidden.
- The twin **wins an effect metric** against a baseline only if its mean is higher (lower
  for I4). Each of I1-I4 is reported against both baselines, wins and losses alike.
- Run once with `scripts/chambers_eval.py`. Results go to `results/chambers.json` and are
  reported whatever they show, including losses.
- Known limits, stated up front: a linear twin is fitted to a non-linear rig (fan
  pressure goes roughly with speed squared), and the validation experiments run at
  operating points that may sit at the edge of the training walks.
