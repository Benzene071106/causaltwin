# Second real-hardware test: Causal Chambers light tunnel. Protocol fixed before any run (4 Dec 2026)

## What the data is
Causal Chambers light tunnel (Gamella, Peters and Bühlmann, *Nature Machine Intelligence* 2025,
https://causalchamber.org, CC BY 4.0). It is a small **physical lab rig** from the same group as
the wind tunnel, **not an industrial plant**. Inside: an RGB light source, two motorised linear
polarisers, six LEDs, and light sensors (three infrared and visible-light sensor pairs, angle
encoders for the polarisers, and the light source's current draw). The authors publish its causal
graph and real interventional experiments.

## What we already know about the design (checked before writing this, without scoring anything)
- In the training file `lt_walks_v1/actuators_white.csv` (20,000 rows, one row about every
  1.2 s), every actuator is set to a **fresh random value at every step** (lag-1
  autocorrelation about 0), and the sensors respond within the same step.
- The app's twin learns only links with a delay of at least one step (`tau_min = 1`). **We
  therefore expect the app's twin to find almost no actuator → sensor links, and to lose.**
  We run it anyway, unchanged, because it is what the app does.
- The actuators are randomised, so a plain correlation between an actuator and a sensor is an
  unbiased causal estimate here, as in the wind tunnel.

## Data
- **Training:** `actuators_white.csv` cut into 10 consecutive blocks of 2,000 rows. Each block
  is one run; every method is scored on each of the 10 blocks.
- **Variables (20):** 11 actuators `red, green, blue, pol_1, pol_2, l_11, l_12, l_21, l_22,
  l_31, l_32` and 9 sensors `current, angle_1, angle_2, ir_1, vis_1, ir_2, vis_2, ir_3, vis_3`.
- **Ground truth:** the published light-tunnel standard graph (`causalchamber.ground_truth`),
  restricted to these 20 variables: 39 directed edges, all actuator → sensor.
- **Real experiments:** `lt_interventions_standard_v1`. The reference file
  `uniform_reference.csv` (10,000 rows) has every actuator drawn at random. Each intervention
  file (1,000 rows) shifts one actuator's range and leaves the others random. We use all 16
  intervention files on the 11 actuators above (red, green, blue, pol_1, pol_2: "mid" and
  "strong"; each LED: "mid"). Files that intervene on sensor settings (diode, exposure, gain,
  voltage) are left out, because those settings never move in the training data.
- Real effect of a file on a sensor = mean in the file minus mean in the reference;
  the actuator's shift Δ = the same difference for the actuator. 16 files x 9 sensors = 144 pairs.

## Methods
- **App twin, actuators as operator inputs (M2, primary):** `run_pcmci(tau_max=3, alpha=0.01,
  exogenous=actuators)`, no FDR, exactly the app's code. Effects: `twin.fit_scm`, then
  `twin.total_effect x Δ`.
- **App twin, no prior knowledge (M1):** same without `exogenous`.
- **Same-step variant (C), NOT in the app, declared now:** tigramite PCMCI+ (`run_pcmciplus`,
  ParCorr, tau_min 0, tau_max 1, pc_alpha 0.01). Actuators may have no parents; an
  actuator → sensor link at lag 0 may only point actuator → sensor; sensor ↔ sensor links at
  lag 0 are left free. Links PCMCI+ cannot orient count as two directed edges in graph scoring
  and are left out of the twin fit. The twin fit and effect calculation are the app's
  (`fit_scm`, `total_effect`), which already accept lag-0 links. This variant exists because the
  wind-tunnel result pointed to delayed-only links as the reason for losing; it is reported
  separately and never described as what the app runs.
- **Graph baselines:** lagged correlation (|r| >= 0.3, lag 1-3), pairwise Granger (p < 0.01,
  lag 1-3), **same-step correlation** (|r| >= 0.3 at lag 0, oriented actuator → sensor;
  sensor-sensor pairs count both ways), and **knowledge only** (every actuator → every sensor,
  99 edges, no data).
- **Effect baselines:** correlation slope (same step, claims an effect at |r| >= 0.3) and
  all-sensor regression (OLS on all 19 other variables, claims at p < 0.01), both x Δ.
- A plain level monitor is not tested: this data has no faults or changes to detect.

## Metrics (same definitions as the wind tunnel test)
- Graph per block: precision, recall, F1, SHD on directed summary edges; mean over 10 blocks.
- Effects: real effect if Welch p < 0.01 / 144, real null if p > 0.05, otherwise left out.
  I1 direction right on real effects (claiming nothing counts as wrong); I2 "no effect" right on
  real nulls; I3 best lever per sensor over the 11 "mid" files; I4 median |log10(pred / real)| and
  share within 2x on right-direction cases. Mean over the 10 blocks.

## Decision rules, fixed now
- App twin M2 wins the graph test only if its mean F1 beats lagged correlation, Granger and
  same-step correlation. Knowledge-only is reported separately.
- Each effect metric: win if M2's mean is higher (lower for I4) than each baseline.
- The variant C is judged by the same rules and reported in its own row, labelled "not in the app".
- Run once with `scripts/chambers_lt_eval.py` → `results/chambers_lt.json`, reported whatever it shows.
