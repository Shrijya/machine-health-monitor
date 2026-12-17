"""Health score (0-100) per machine: 100 minus a penalty from anomaly rates."""
import pandas as pd

from src import config as C


def status_from_score(score: float) -> str:
    if score >= C.HEALTHY_MIN:
        return "Healthy"
    if score >= C.WATCH_MIN:
        return "Watch"
    return "Critical"


def daily_health(det: pd.DataFrame) -> pd.DataFrame:
    """One score per machine per day.

    penalty = 0.6*vibration_rate + 0.6*temperature_rate + 1.0*stoppage_rate (capped at 1)
    rates = share of that day's running (or shift) hours that were flagged.
    """
    d = det.copy()
    d["date"] = d["timestamp"].dt.normalize()
    g = d.groupby(["machine_id", "machine_name", "date"])
    rows = g.agg(running_h=("running", "sum"), shift_h=("in_shift", "sum"),
                 vib=("flag_vib", "sum"), temp=("flag_temp", "sum"),
                 stop=("flag_runtime", "sum")).reset_index()
    rows["vib_rate"] = rows["vib"] / rows["running_h"].clip(lower=1)
    rows["temp_rate"] = rows["temp"] / rows["running_h"].clip(lower=1)
    rows["stop_rate"] = rows["stop"] / rows["shift_h"].clip(lower=1)
    penalty = (C.W_VIB * rows["vib_rate"] + C.W_TEMP * rows["temp_rate"]
               + C.W_RUN * rows["stop_rate"]).clip(upper=1)
    rows["health_score"] = (100 * (1 - penalty)).round(1)
    return rows[["machine_id", "machine_name", "date", "vib_rate", "temp_rate",
                 "stop_rate", "health_score"]]


def current_health(daily: pd.DataFrame) -> pd.DataFrame:
    """Current score = mean of the last HEALTH_WINDOW_DAYS daily scores."""
    last = daily.sort_values("date").groupby("machine_id").tail(C.HEALTH_WINDOW_DAYS)
    cur = (last.groupby(["machine_id", "machine_name"])["health_score"]
           .mean().round(1).reset_index())
    cur["status"] = cur["health_score"].apply(status_from_score)
    return cur.sort_values("health_score").reset_index(drop=True)
