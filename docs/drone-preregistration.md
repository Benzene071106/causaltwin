# Drone extension: protocol fixed before any RflyMAD log was opened (3 Dec 2026)

Defensive scope only: detecting sensor faults, GPS jamming and GPS spoofing, and
recommending a recovery. Data: RflyMAD (Le et al., arXiv 2311.11340; non-commercial
licence), PX4 multicopter logs in ULog format. Loader: `causaltwin/drone/ulog.py`.

## Variables (all parts)
14 columns at 10 Hz from raw sensors and motor commands only: GPS velocity north / east /
down, GPS altitude, barometer altitude (both relative to their first value), body
acceleration x / y / z, yaw rate, magnetometer x / y, mean motor command, roll and pitch
motor differences. EKF2 outputs (local position, attitude) are **excluded**: they already
fuse GPS with the IMU and would hide the inconsistency a GPS fault creates. EKF2's
innovation test ratios are loaded separately as the baseline monitor. Only the airborne
part of each log is used (mean motor command above 25% of its range). Constant columns are
dropped and reported. Every column is standardised per flight. No variable is declared
exogenous: motor commands are set by the controller from the state, so they are not.

Resampling never looks ahead (cell mean, else last earlier value). Tested in
`tests/test_drone_ulog.py`.

## Part 1. Week 1: is the graph stable across healthy flights?
- Data: RflyMAD **SIL, no-fault, waypoint** flights (case code digit 2 = 1, fault code 10).
  Waypoint, because hover gives almost no GPS-velocity variation to learn from.
- 10 flights drawn at random (numpy seed 0) from all such flights.
- PCMCI with ParCorr, tau_max 5 (0.5 s), alpha 0.01, no FDR, one run per flight.
- A link = (source, target), any lag, self-links excluded (summary graph). Primary metric:
  **S = (links found in at least 8 of 10 flights) / (links found in at least 2 of 10)**.
  Secondary, reported only: the same on lagged links, and the 8-of-10 links listed.
- **Kill rule: S < 0.5.** One retry is allowed and is fixed now: 5 Hz, magnetometer and
  yaw rate dropped. If the retry also gives S < 0.5, the PCMCI angle stops (plan,
  "Kill criteria").
- Script: `scripts/drone_week1_stability.py` → `results/drone_week1_stability.json`.

## Part 2. Gate 1 (target 6 Jan): fixed now, run after Part 1 passes
- Learn: 20 SIL no-fault waypoint flights not used in Part 1 → stable graph (links in at
  least 8 of the 20 per-flight runs) → linear twin (`twin.SCM`).
- Calibrate: 20 further SIL no-fault waypoint flights. Every monitor's threshold = the
  largest statistic it reaches on these flights.
- Monitors, same window statistic for all (mean square over 5 s, checked every 0.5 s,
  `drift.window_stat`):
  1. **Twin equation alarm** (`drift.standardised_residuals`), any equation crossing.
  2. **Level monitor**: each standardised raw sensor, any crossing.
  3. **EKF2**: the innovation test ratios in the log (GPS position, GPS velocity, baro,
     magnetometer), any crossing.
- Validation (may be looked at, may tune window length only): SIL GPS, barometer and
  magnetometer fault flights, waypoint.
- **Sealed sets, run once:** (A) HIL GPS, barometer and magnetometer fault flights plus as
  many HIL no-fault flights; (B) Real-flight GPS fault flights plus Real no-fault flights.
- Metrics per monitor: faults caught after onset, median delay, false alarms (healthy
  flights and before onset), and **localisation**: whether the first crossing names the
  right sensor group (GPS columns, barometer, magnetometer).
- **Gate 1 passes** if on sealed set A the twin alarm either catches more faults than both
  baselines at their false-alarm rate, or names the right sensor more often than both.
  Otherwise the causal claim is dropped and the result is written up as a benchmark of
  drone fault monitors.

## Part 3. Gate 2 (target 10 Feb): GPS spoofing in PX4 SITL
Fixed in outline now, details to be committed before the first SITL run: healthy runs
and runs with a sudden offset and slow ramps (0.1, 0.3, 1 m/s) injected in the simulated
GPS only; EKF2 innovation ratios as baseline; pass if the twin alarm catches at least 20%
more slow-ramp attacks than EKF2 at the same false-alarm rate, or catches them at least
30% earlier. Sealed real check: IEEE DataPort UAV Attack Dataset (CC BY 4.0), run once.

Anything changed after a part has been run will be listed here with the date and reason.
