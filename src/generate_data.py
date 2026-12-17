"""Generate SIMULATED sensor data: 5 machines x 30 days, hourly readings.

Three faults are planted on purpose (and written to fault_key.csv) so the
detector can be checked against a known answer.
"""
import numpy as np
import pandas as pd

from src import config as C

MACHINES = {
    "M1": {"name": "CNC Lathe",        "temp": 62, "vib": 2.0},   # healthy
    "M2": {"name": "Hydraulic Press",  "temp": 68, "vib": 2.4},   # fault: vibration drift
    "M3": {"name": "Conveyor Motor",   "temp": 55, "vib": 1.6},   # healthy
    "M4": {"name": "Air Compressor",   "temp": 72, "vib": 2.8},   # fault: overheating
    "M5": {"name": "Packaging Line",   "temp": 58, "vib": 1.9},   # fault: stoppages
}

# day numbers are 0-indexed days since START
FAULTS = [
    dict(machine_id="M2", signal="vibration_mm_s", start_day=18, end_day=30,
         fault="Bearing wear: vibration drifts up gradually"),
    dict(machine_id="M4", signal="temperature_c", start_day=24, end_day=30,
         fault="Cooling failure: temperature jumps and stays high"),
    dict(machine_id="M5", signal="runtime_min", start_day=26, end_day=30,
         fault="Intermittent stoppages: machine stops during shift"),
]


def generate(seed: int = C.SEED):
    rng = np.random.default_rng(seed)
    ts = pd.date_range(C.START, periods=C.N_DAYS * 24, freq="h")
    t_days = (ts - pd.Timestamp(C.START)) / pd.Timedelta(days=1)
    t_days = np.asarray(t_days, dtype=float)
    hour = ts.hour.to_numpy()
    in_shift = (hour >= C.SHIFT_START) & (hour < C.SHIFT_END)
    n = len(ts)

    frames = []
    for mid, spec in MACHINES.items():
        runtime = np.where(in_shift, np.clip(rng.normal(57, 2, n), 40, 60), 0.0)
        temp = (spec["temp"] + 2 * np.sin((hour - C.SHIFT_START) / 16 * np.pi)
                + rng.normal(0, 1.0, n))
        vib = spec["vib"] + rng.normal(0, 0.15, n)

        # ---- planted faults ----
        if mid == "M2":      # slow ramp from day 18 to day 30
            ramp = np.clip((t_days - 18) / 12, 0, 1)
            vib = vib + 2.8 * ramp
            temp = temp + 5 * ramp
        if mid == "M4":      # step up over 2 days from day 24
            ramp = np.clip((t_days - 24) / 2, 0, 1)
            temp = temp + 18 * ramp
            vib = vib + 0.3 * ramp
        stopped = np.zeros(n, dtype=bool)
        if mid == "M5":      # 35% of shift hours stopped from day 26
            stopped = in_shift & (t_days >= 26) & (rng.random(n) < 0.35)
            runtime = np.where(stopped, rng.uniform(0, 10, n), runtime)

        # idle / stopped machines: cool and quiet
        idle = ~in_shift | stopped
        temp = np.where(idle, 30 + rng.normal(0, 0.8, n), temp)
        vib = np.where(idle, np.abs(rng.normal(0.2, 0.05, n)), vib)

        df = pd.DataFrame({
            "timestamp": ts, "machine_id": mid, "machine_name": spec["name"],
            "temperature_c": temp.round(2), "vibration_mm_s": vib.round(3),
            "runtime_min": runtime.round(1),
        })
        df["runtime_hours_total"] = (df["runtime_min"].cumsum() / 60).round(1)
        df["data_source"] = "SIMULATED"
        frames.append(df)

    readings = pd.concat(frames, ignore_index=True)

    start = pd.Timestamp(C.START)
    key = pd.DataFrame(FAULTS)
    key["fault_start"] = start + pd.to_timedelta(key["start_day"], unit="D")
    key["fault_end"] = start + pd.to_timedelta(key["end_day"], unit="D")
    key["data_source"] = "SIMULATED"
    return readings, key


def save(readings, key):
    C.DATA_DIR.mkdir(exist_ok=True)
    readings.to_csv(C.READINGS_CSV, index=False)
    key.to_csv(C.FAULT_KEY_CSV, index=False)


def load():
    """Load CSVs, generating them first if they do not exist."""
    if not C.READINGS_CSV.exists() or not C.FAULT_KEY_CSV.exists():
        save(*generate())
    readings = pd.read_csv(C.READINGS_CSV, parse_dates=["timestamp"])
    key = pd.read_csv(C.FAULT_KEY_CSV, parse_dates=["fault_start", "fault_end"])
    return readings, key


if __name__ == "__main__":
    r, k = generate()
    save(r, k)
    print(f"Saved {len(r)} SIMULATED readings and {len(k)} planted faults to {C.DATA_DIR}")
