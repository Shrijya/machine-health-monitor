"""Shared settings. Change values here, not inside the logic files."""
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
READINGS_CSV = DATA_DIR / "sensor_readings.csv"
FAULT_KEY_CSV = DATA_DIR / "fault_key.csv"

# ---- simulation ----
SEED = 42
START = "2026-11-01"
N_DAYS = 30
SHIFT_START, SHIFT_END = 6, 22        # machines run 06:00-22:00 (hour 6..21)

# ---- detection ----
BASELINE_DAYS = 7                      # ASSUMPTION: first 7 days are healthy
Z_THRESHOLD = 4.0                      # robust z-score above baseline
MIN_EVENT_HOURS = 2                    # ignore 1-hour blips (noise) when raising alerts
MIN_RUNNING_MIN = 30                   # below this in a shift hour = stoppage
# Illustrative hard limits (rule-based safety net, not a real standard)
LIMITS = {"temperature_c": 85.0, "vibration_mm_s": 4.5}

# ---- health score ----
HEALTH_WINDOW_DAYS = 3
W_VIB, W_TEMP, W_RUN = 0.6, 0.6, 1.0
HEALTHY_MIN, WATCH_MIN = 80, 50        # >=80 Healthy, 50-79 Watch, <50 Critical
