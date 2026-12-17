"""Anomaly detection: robust z-score vs a healthy baseline + hard limits.

Why this method (explain in the interview):
- Baseline = first BASELINE_DAYS days, median + MAD (robust to outliers).
- A rolling window would adapt to a slow drift and hide it, so we compare
  against a FIXED healthy baseline instead.
- Temperature/vibration are only judged while the machine is running.
"""
import numpy as np
import pandas as pd

from src import config as C


def _baseline(series: pd.Series):
    med = series.median()
    mad = (series - med).abs().median()
    sigma = max(1.4826 * mad, 1e-6)      # 1.4826*MAD ~ standard deviation
    return med, sigma


def detect(df: pd.DataFrame, z_threshold: float = C.Z_THRESHOLD) -> pd.DataFrame:
    out = df.copy().sort_values(["machine_id", "timestamp"]).reset_index(drop=True)
    hour = out["timestamp"].dt.hour
    out["in_shift"] = (hour >= C.SHIFT_START) & (hour < C.SHIFT_END)
    out["running"] = out["runtime_min"] >= C.MIN_RUNNING_MIN

    t0 = out["timestamp"].min()
    baseline_end = t0 + pd.Timedelta(days=C.BASELINE_DAYS)
    out["z_temp"] = np.nan
    out["z_vib"] = np.nan
    out["base_temp"] = np.nan
    out["base_vib"] = np.nan

    for mid, idx in out.groupby("machine_id").groups.items():
        m = out.loc[idx]
        base = m[(m["timestamp"] < baseline_end) & m["running"]]
        for col, zc, bc in [("temperature_c", "z_temp", "base_temp"),
                            ("vibration_mm_s", "z_vib", "base_vib")]:
            med, sigma = _baseline(base[col])
            out.loc[idx, zc] = (m[col] - med) / sigma
            out.loc[idx, bc] = med

    out["flag_temp"] = out["running"] & (
        (out["z_temp"] > z_threshold) | (out["temperature_c"] > C.LIMITS["temperature_c"]))
    out["flag_vib"] = out["running"] & (
        (out["z_vib"] > z_threshold) | (out["vibration_mm_s"] > C.LIMITS["vibration_mm_s"]))
    out["flag_runtime"] = out["in_shift"] & ~out["running"]
    out["flag_any"] = out[["flag_temp", "flag_vib", "flag_runtime"]].any(axis=1)

    out["reason"] = ""
    for i in out.index[out["flag_any"]]:
        r = out.loc[i]
        parts = []
        if r["flag_temp"]:
            parts.append(f"Temperature {r['temperature_c']:.1f}°C is {r['z_temp']:.1f}σ "
                         f"above its healthy baseline ({r['base_temp']:.1f}°C)")
        if r["flag_vib"]:
            parts.append(f"Vibration {r['vibration_mm_s']:.2f} mm/s is {r['z_vib']:.1f}σ "
                         f"above its healthy baseline ({r['base_vib']:.2f} mm/s)")
        if r["flag_runtime"]:
            parts.append(f"Only {r['runtime_min']:.0f} min running in a shift hour (stoppage)")
        out.at[i, "reason"] = "; ".join(parts)
    return out
