# Scrambled-clock control: pre-registration

Written and committed **before** the run. The run happens once; whatever it shows goes into the README, including a fail.

## Question

The discovery engine (PCMCI, lags 1 to 3, alpha 0.01) recovers the simulated machine's graph with link F1 0.89 (regime 1) and 0.95 (regime 2) in `results/discovery.json`. Is that score earned by the timing between sensors, or would the engine report a similar graph from data where that timing has been destroyed?

## Control

For each draw, every sensor's series is rotated in time by its own random offset (circular shift, offset drawn uniformly between 20% and 80% of the segment length). Each sensor keeps its own values, its own distribution and its own autocorrelation; only the alignment *between* sensors is broken. This is the whole-graph version of the per-lever placebo already in `causaltwin/refute.py`.

- Data: `data/sim_machine.csv`, regime 1 (steps 0 to 1999) and regime 2 (steps 2000 to 2999), exactly as in `scripts/day2_discovery.py`.
- Engine settings: identical to the app (`run_pcmci`, tau_max 3, alpha 0.01, same exogenous variables). Nothing is tuned for this test.
- Draws: 50 per regime, seed 7100.
- Scoring: lagged cross-links against `data/truth.json` (self-lags excluded, as everywhere else).

## Rule, fixed in advance

The control **passes** in a regime if both hold:

1. mean F1 over the 50 scrambled draws is at most 0.10, and
2. the real (unscrambled) F1 is higher than the F1 of every scrambled draw.

We also report the mean and maximum number of links the engine still claims on scrambled data, because a low F1 can hide many spurious links.

## What a pass does and does not show

A pass shows the graph score comes from cross-sensor timing, not from each sensor's own shape. It does **not** show the engine is right on real plants; it is still our own simulator.
