"""Load a PX4 ULog into a regular time grid for causal discovery.

Design choices (fixed in docs/drone-preregistration.md):

* Only raw sensors and motor commands go into the frame, never the EKF2 outputs
  (`vehicle_local_position`, attitude). The EKF already fuses GPS with the IMU, so its
  outputs would leak one sensor into another and hide exactly the inconsistency a GPS
  fault creates. EKF2's own innovation test ratios are loaded separately, as the
  baseline monitor.
* Resampling never looks forward in time: each grid cell holds the mean of the samples
  inside it (fast sensors) or, if a cell is empty, the last value seen before it (slow
  sensors such as GPS). Interpolating between samples would let a lagged test see the
  future.
* Field names differ between PX4 versions (1.12: `lat` in 1e-7 deg, `alt` in mm;
  1.14+: `latitude_deg`, `altitude_msl_m`). Both are handled.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# frame column -> list of (topic, field, scale) alternatives, first match wins
SIGNALS: dict[str, list[tuple[str, str, float]]] = {
    "gps_vn": [("vehicle_gps_position", "vel_n_m_s", 1.0), ("sensor_gps", "vel_n_m_s", 1.0)],
    "gps_ve": [("vehicle_gps_position", "vel_e_m_s", 1.0), ("sensor_gps", "vel_e_m_s", 1.0)],
    "gps_vd": [("vehicle_gps_position", "vel_d_m_s", 1.0), ("sensor_gps", "vel_d_m_s", 1.0)],
    "gps_alt": [("vehicle_gps_position", "altitude_msl_m", 1.0), ("vehicle_gps_position", "alt", 1e-3),
                ("sensor_gps", "altitude_msl_m", 1.0), ("sensor_gps", "alt", 1e-3)],
    "baro_alt": [("vehicle_air_data", "baro_alt_meter", 1.0)],
    "acc_x": [("sensor_combined", "accelerometer_m_s2[0]", 1.0)],
    "acc_y": [("sensor_combined", "accelerometer_m_s2[1]", 1.0)],
    "acc_z": [("sensor_combined", "accelerometer_m_s2[2]", 1.0)],
    "gyro_z": [("sensor_combined", "gyro_rad[2]", 1.0)],
    "mag_x": [("vehicle_magnetometer", "magnetometer_ga[0]", 1.0),
              ("sensor_combined", "magnetometer_ga[0]", 1.0)],
    "mag_y": [("vehicle_magnetometer", "magnetometer_ga[1]", 1.0),
              ("sensor_combined", "magnetometer_ga[1]", 1.0)],
}
MOTOR_TOPICS = [("actuator_outputs", "output[{i}]"), ("actuator_motors", "control[{i}]")]
N_MOTORS = 4  # quadrotor; RflyMAD's multicopters are quadrotors

# EKF2 innovation test ratios (baseline monitor). A ratio above 1 fails PX4's own gate.
EKF_RATIOS: dict[str, list[tuple[str, str]]] = {
    "ekf_gps_hpos": [("estimator_innovation_test_ratios", "gps_hpos[0]"),
                     ("ekf2_innovations", "vel_pos_innov[3]")],
    "ekf_gps_hvel": [("estimator_innovation_test_ratios", "gps_hvel[0]")],
    "ekf_gps_vpos": [("estimator_innovation_test_ratios", "gps_vpos")],
    "ekf_baro_vpos": [("estimator_innovation_test_ratios", "baro_vpos")],
    "ekf_mag": [("estimator_innovation_test_ratios", "mag_field[0]"),
                ("estimator_innovation_test_ratios", "heading")],
}
FAULT_TOPIC = "rfly_ctrl_lxl"  # RflyMAD's fault-injection marker


@dataclass
class Series:
    t_s: np.ndarray  # seconds, increasing
    v: np.ndarray


def to_grid(series: dict[str, Series], hz: float = 10.0,
            t0: float | None = None, t1: float | None = None) -> pd.DataFrame:
    """Put irregular series on one grid without looking ahead.

    Cell k covers [t0 + k/hz, t0 + (k+1)/hz). Its value is the mean of the samples in the
    cell, or the last earlier sample if the cell is empty (forward fill). Cells before a
    series' first sample stay NaN. Index = cell end time in seconds.
    """
    if not series:
        return pd.DataFrame()
    t0 = max(s.t_s[0] for s in series.values()) if t0 is None else t0
    t1 = min(s.t_s[-1] for s in series.values()) if t1 is None else t1
    n = int(np.floor((t1 - t0) * hz))
    if n <= 0:
        return pd.DataFrame()
    ends = t0 + (np.arange(n) + 1) / hz
    out = {}
    for name, s in series.items():
        keep = (s.t_s >= t0) & (s.t_s < ends[-1]) & np.isfinite(s.v)
        cell = np.floor((s.t_s[keep] - t0) * hz).astype(int)
        sums = np.bincount(cell, weights=s.v[keep], minlength=n)[:n]
        cnt = np.bincount(cell, minlength=n)[:n]
        col = np.where(cnt > 0, sums / np.maximum(cnt, 1), np.nan)
        prior = s.v[(s.t_s < t0) & np.isfinite(s.v)]
        if np.isnan(col[0]) and prior.size:
            col[0] = prior[-1]
        out[name] = pd.Series(col).ffill().to_numpy()
    return pd.DataFrame(out, index=pd.Index(np.round(ends, 6), name="t_s"))


def _topic(ulog, name: str, multi_id: int = 0):
    for d in ulog.data_list:
        if d.name == name and d.multi_id == multi_id:
            return d
    return None


def _pick(ulog, alternatives) -> Series | None:
    for alt in alternatives:
        topic, field = alt[0], alt[1]
        scale = alt[2] if len(alt) > 2 else 1.0
        d = _topic(ulog, topic)
        if d is not None and field in d.data:
            return Series(d.data["timestamp"] / 1e6, d.data[field].astype(float) * scale)
    return None


def load_ulog(path: str, hz: float = 10.0, airborne_only: bool = True) -> dict:
    """Read one ULog. Returns {'frame', 'ekf', 'fault', 'missing'}.

    frame: sensor + motor frame on the grid (columns of SIGNALS plus motor_mean,
           motor_roll, motor_pitch). gps_alt and baro_alt are relative to their first
           value, so the two altitude sources are comparable.
    ekf:   EKF2 innovation test ratios on the same grid (baseline monitor).
    fault: first grid time at which RflyMAD's fault marker is non-zero, else None.
    missing: frame columns the log did not contain.
    """
    from pyulog import ULog  # imported here so the rest of the package does not need it

    u = ULog(path)
    sig, missing = {}, []
    for col, alts in SIGNALS.items():
        s = _pick(u, alts)
        if s is None:
            missing.append(col)
        else:
            sig[col] = s
    for topic, pattern in MOTOR_TOPICS:
        d = _topic(u, topic)
        if d is None or pattern.format(i=0) not in d.data:
            continue
        m = np.column_stack([d.data[pattern.format(i=i)].astype(float) for i in range(N_MOTORS)])
        t = d.data["timestamp"] / 1e6
        # quad-X mixing (PX4 order 0 front-right, 1 back-left, 2 front-left, 3 back-right)
        sig["motor_mean"] = Series(t, m.mean(axis=1))
        sig["motor_roll"] = Series(t, (m[:, 1] + m[:, 2]) - (m[:, 0] + m[:, 3]))
        sig["motor_pitch"] = Series(t, (m[:, 0] + m[:, 2]) - (m[:, 1] + m[:, 3]))
        break
    else:
        missing += ["motor_mean", "motor_roll", "motor_pitch"]

    if airborne_only and "motor_mean" in sig:
        mm = sig["motor_mean"]
        hi = mm.t_s[mm.v > np.nanmin(mm.v) + 0.25 * (np.nanmax(mm.v) - np.nanmin(mm.v))]
        t0, t1 = (hi[0], hi[-1]) if hi.size else (None, None)
    else:
        t0 = t1 = None
    frame = to_grid(sig, hz, t0, t1)
    for col in ("gps_alt", "baro_alt"):
        if col in frame and frame[col].notna().any():
            frame[col] = frame[col] - frame[col].dropna().iloc[0]

    ekf_sig = {k: s for k, alts in EKF_RATIOS.items() if (s := _pick(u, alts)) is not None}
    ekf = (to_grid(ekf_sig, hz, frame.index[0] - 1 / hz, frame.index[-1])
           if ekf_sig and len(frame) else pd.DataFrame())

    fault = None
    d = _topic(u, FAULT_TOPIC)
    if d is not None and len(frame):
        fields = [k for k in d.data if k != "timestamp"]
        on = np.zeros(len(d.data["timestamp"]), bool)
        for k in fields:
            on |= np.asarray(d.data[k], float) != 0
        if on.any():
            fault = float(d.data["timestamp"][on][0] / 1e6)
    return {"frame": frame, "ekf": ekf, "fault": fault, "missing": missing}
