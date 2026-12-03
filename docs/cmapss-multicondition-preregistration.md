# C-MAPSS round 3: six operating conditions (FD002 / FD004). Protocol fixed before any run

Written 3 Dec 2026, before any code below was run on these files. Round 2
(`docs/cmapss-alarm-preregistration.md`) used FD001 and FD003; those are spent and are
not used here.

## Why these data
FD002 and FD004 engines fly in 6 operating conditions (altitude, Mach, throttle). Sensor
levels jump every time the condition changes. A causal twin treats the operating
condition as a cause of the sensors and explains those jumps away. The question is
whether that beats a level monitor, including a competent one.

## Data roles
| Role | Data | Used for |
|---|---|---|
| Learning | FD002 train, engines 1-130 | regime table, normalisation, graph, equations, thresholds, false-alarm budget |
| Validation | FD002 train, engines 131-260 | choosing variants only |
| Sealed C | FD004 train, 249 engines (6 conditions, HPC + fan wear) | run once, at the end |
| Sealed D | FD002 test + RUL_FD002, 259 engines (records stop before failure) | run once, at the end |

Files (github.com/hankroark/Turbofan-Engine-Degradation mirror; shapes match Saxena et al.):
- train_FD002.txt sha256 dac6c4dbc4e7c1bdeb5747da3d313d05c395bb99801b44a002b26a2ba13d788f (53,759 rows, 260 engines)
- train_FD004.txt sha256 27ef6160b6a1dcb2613a88de9c239f763b223f02cdc41dc5cdedc5dc189b6218 (61,249 rows, 249 engines)
- test_FD002.txt sha256 de7b5bf7e998a985c378488480528b7c02cff1406a46740def362dda8d9b4e02 (33,991 rows, 259 engines)
- RUL_FD002.txt sha256 c851dd96a6ea6998d3c4a8f834d3c8013aa90e93a6ed950dc826ad0655b2906b

## Monitors
- Ours: structural equations learned by PCMCI+ with the operating condition as a cause
  of every sensor; optionally OR'ed with the per-condition level monitor (hybrid).
- Strong baseline (THE HEADLINE COMPARISON): level monitor with each sensor normalised
  per operating condition (mean and sd per condition from learning engines). This is
  what a competent engineer would build.
- Naive baseline (reported, never the headline): level monitor with one global
  normalisation, as on FD001.
- Same statistic menu for all (msq, drift, drift_sum, drift_maha), same 15-cycle window,
  3-in-a-row rule, 30-cycle commissioning (each engine re-centred on its own first 30
  cycles, after the per-condition step where the monitor has one).

## Fixed rules
- Metric unchanged from rounds 1-2: caught / false (inside healthy first 30% of life) /
  missed; lead = cycles from alarm to failure.
- False-alarm budget: at most 4% of learning engines (5 of 130) alarm in their healthy
  part; the same smallest common threshold factor rule as before, for every monitor.
- Selection on validation: most caught, then fewest false, then longest median lead;
  exact ties go to menu order.
- The selection is committed before the sealed run; sealed sets are run once.
- "Win" means ours catches more engines than the strong baseline on BOTH sealed sets.
  Anything else is reported as a tie or a loss, whatever the naive baseline does.

## Sealed run (once, 3 Dec, after the selection was committed)
Chosen on validation: ours = per-condition equations, drift_sum (the hybrid scored lower
on validation); strong = per-condition levels, drift_maha; naive = drift_maha.
C (FD004): ours 241, strong 208, naive 236 caught of 249. D (FD002 test): ours 152,
strong 173, naive 162 of 259. Verdict by the rule above: no win. Reported as is.
