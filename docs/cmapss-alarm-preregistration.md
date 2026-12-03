# C-MAPSS alarm improvement: protocol fixed before any new run

Written 3 Dec 2026, before any variant below was run. Purpose: try to close the gap
where our equation alarm caught 41/50 FD001 engines vs 46/50 for a raw sensor-level
monitor, without tuning on the data we report.

## Data roles
| Role | Data | Used for |
|---|---|---|
| Learning | FD001 train, engines 1-50 | discovery, equations, thresholds, false-alarm calibration (unchanged) |
| Validation | FD001 train, engines 51-100 | choosing between variants. This is the set behind the old 41 vs 46, so it is no longer clean and is NOT the reported result |
| Sealed A | FD003 train, 100 engines (one operating condition, HPC + fan wear) | run once, at the end, for the reported result |
| Sealed B | FD001 test + RUL_FD001, 100 engines (records cut before failure; failure cycle = last cycle + RUL) | run once, at the end |

Sealed files (from the github.com/hankroark/Turbofan-Engine-Degradation mirror of the
NASA set; our existing train_FD001.txt is byte-identical to that mirror's copy):
- train_FD003.txt sha256 2abbe9968cc5e8eb091980f51b20f62bb4127336d3482cb52071d53bf23329e2 (24,720 rows, 100 engines, matches Saxena et al.)
- test_FD001.txt sha256 3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851 (13,096 rows, 100 engines)
- RUL_FD001.txt sha256 a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca

## Fixed rules
- Metric unchanged: caught = first alarm after the healthy first 30% of life and before
  the record ends; false = alarm inside the healthy 30%; missed = no alarm. Lead = cycles
  from alarm to failure. No alarms in the first 30 cycles (commissioning), as before.
- Every monitor, ours and the baseline, is calibrated to the same false-alarm budget on
  the learning engines (at most 2 of 50), exactly as before.
- Any new window statistic is offered to BOTH monitors. The baseline gets the same
  menu and is picked on validation by the same rule, so we never compare an upgraded
  alarm against an old baseline without saying so.
- Selection rule on validation: most engines caught; ties broken by fewer false
  alarms, then longer median lead.
- Sealed sets are loaded only by the final script, once. Whatever comes out is
  reported, including a loss. The old 41 vs 46 stays on the page as history.
- Sealed B: engines whose record is shorter than the 30-cycle commissioning +
  15-cycle window cannot alarm at all; they are counted as missed for both monitors.

## Addendum (written after validation exploration, before the sealed run)
- Menu: equation models {as learned (47 links), same-cycle links only}; statistics
  {msq (v1), drift, drift_sum, drift_maha}; for the baseline the same 4 statistics on raw
  sensors. "Ours" may also be the union of the selected equation alarm and the selected
  level alarm (CausalTwin watching both), calibrated jointly to the same budget.
- Exact ties after the selection rule: first in menu order (simpler first).
- Finding during exploration, reported regardless: re-learning the graph from each
  engine's own healthy variation (offsets removed) leaves only 7 links (3 directed,
  vs 47 directed before; `results/cmapss_v2_links.json`), so most of the
  47 links describe how engines differ from each other (build and initial wear), not
  cycle-to-cycle physics. That is why wear looks "normal" to the equations.

## Sealed run (once, 3 Dec, after the selection was committed)
Chosen on validation: ours = same-cycle equations, drift_maha, OR'ed with the level
monitor (drift_sum); baseline = level monitor, drift_sum. Result in results/cmapss_v2.json.
We still lose narrowly (A: 75 vs 83 caught, B: 76 vs 77). Reported as is; no re-runs.
