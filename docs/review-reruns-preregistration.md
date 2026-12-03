# Two re-runs asked for by a review (3 Dec 2026). Protocol fixed before either was run

## A. Head-to-head on different plants, not noise replicates of one
The original head-to-head (`scripts/head_to_head.py`) used the same coefficients for every
seed, so its 200 "machines" were 200 noise replicates of ONE plant. This re-run draws a
different plant per seed.

- Plant per seed (`simulator.random_plant(seed)`): same causal structure as the demo plant
  (so the decoy, the hidden-confounder path and the noise sensor stay), new coefficients:
  every cross link multiplied by an independent U(0.5, 1.5) draw (sign kept); every
  self-lag except ambient temperature multiplied by U(0.8, 1.2) and capped at 0.95. The
  draw is repeated if the lag system is not stable (spectral radius of the companion
  matrix >= 0.99).
- Regime 2 of each plant: coolant -> motor coefficient halved, new spindle -> motor link
  with coefficient U(0.2, 0.6), as in the demo plant.
- Failure model per plant: threshold = KPI mean + 0.86 sd and scale = 0.175 sd, where mean
  and sd come from a separate 2,000-step calibration run of that plant's regime 1 (seed + 1,000,000), and the same failure model is used in both regimes, as in the demo plant.
  0.86 and 0.175 reproduce the demo plant's settings (3.0 and 0.6 for a KPI with sd 3.42).
- Seeds 30000-30199 (never used). Same three conditions, methods, 10% change and scoring
  as `scripts/head_to_head.py`. Nothing in the methods is changed.
- Run once. Reported whatever it shows, next to the one-plant result.

## B. Plant-change alarm against a per-sensor level monitor
The simulator plant-change result (99 / 100 caught vs 2 / 100) used a KPI-only monitor as
the baseline. A review pointed out that on C-MAPSS a per-sensor level monitor beat us.

- Baseline added: every sensor's level, standardised on the same 1,500 training steps,
  same statistic as the twin's alarm (mean square over a 200-step window, checked every
  25 steps), alarm when ANY sensor crosses. Threshold set exactly like the twin's: the
  largest value seen on the 50 never-changing calibration machines (seeds 4000-4049).
- Evaluated on the same 100 changing (3000-3099) and 100 unchanged (5000-5099) seeds
  as `scripts/stale_fix.py`, plus the half-size change (stress round 3 seeds).
- Reported: caught, median delay, false alarms, and which sensor crossed first. Whether
  it names the changed mechanism is reported too (the twin names the motor-temperature
  equation; a level monitor can only name a sensor).
- Run once. Reported whatever it shows.

## C. The cumulative (CUSUM) alarm, re-run and saved
The README quoted 69 / 100 half-size changes for `drift.cusum` from a run whose output was
not saved. Re-run in the same script as part B, with: k = 0.1 on every twin equation,
threshold = largest CUSUM value on the 50 calibration machines (4000-4049), evaluated on
the full-size seeds of part B and the half-size seeds of stress round 3 (8000-8099
changing, 8500-8599 unchanged). Whatever it gives replaces the 69 / 100.

(Added before parts B and C were run; part A had already been run.)
