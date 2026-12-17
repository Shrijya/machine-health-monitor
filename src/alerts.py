"""Turn flagged hours into maintenance alerts, and check them against the answer key."""
import pandas as pd

from src import config as C

SIGNALS = {
    "temperature_c": dict(flag="flag_temp", label="Overheating", z="z_temp", value="temperature_c",
                          action="Check coolant/fan and airflow; reduce load until inspected. Schedule within 24 h."),
    "vibration_mm_s": dict(flag="flag_vib", label="Abnormal vibration", z="z_vib", value="vibration_mm_s",
                           action="Inspect bearings, alignment and lubrication. Schedule within 48 h."),
    "runtime_min": dict(flag="flag_runtime", label="Unplanned stoppage", z=None, value="runtime_min",
                        action="Check for jams, power loss or operator stops; confirm the cause."),
}
GAP_HOURS = 12          # flagged hours closer than this belong to the same alert


def build_events(det: pd.DataFrame) -> pd.DataFrame:
    last_ts = det["timestamp"].max()
    events = []
    for mid, m in det.groupby("machine_id"):
        for signal, s in SIGNALS.items():
            sub = m[m[s["flag"]]].sort_values("timestamp")
            if sub.empty:
                continue
            new = sub["timestamp"].diff() > pd.Timedelta(hours=GAP_HOURS)
            for _, e in sub.groupby(new.cumsum()):
                n = len(e)
                if n < C.MIN_EVENT_HOURS:
                    continue            # single-hour blip = noise, not an alert
                if s["z"]:
                    peak_z = float(e[s["z"]].max())
                    peak = float(e[s["value"]].max())
                    critical = peak_z >= 8 or n >= 24
                    detail = f"peak {peak:.1f} ({peak_z:.1f}σ above baseline)"
                else:
                    peak_z = None
                    critical = n >= 8
                    detail = f"{n} stopped shift-hours"
                start, end = e["timestamp"].min(), e["timestamp"].max()
                events.append(dict(
                    alert_id=f"{mid}-{signal}-{start:%Y%m%d%H}",
                    machine_id=mid, machine_name=m["machine_name"].iloc[0],
                    issue=s["label"], signal=signal,
                    severity="Critical" if critical else "Warning",
                    state="Open" if end >= last_ts - pd.Timedelta(hours=24) else "Closed",
                    start=start, end=end, flagged_hours=n, detail=detail,
                    recommended_action=s["action"]))
    ev = pd.DataFrame(events)
    if ev.empty:
        return ev
    order = {"Critical": 0, "Warning": 1}
    ev["_s"] = ev["severity"].map(order)
    ev["_o"] = ev["state"].map({"Open": 0, "Closed": 1})
    return ev.sort_values(["_o", "_s", "start"]).drop(columns=["_s", "_o"]).reset_index(drop=True)


def validate(events: pd.DataFrame, key: pd.DataFrame):
    """Compare detected alerts with the planted faults (the answer key)."""
    rows = []
    for _, k in key.iterrows():
        hit = events[(events["machine_id"] == k["machine_id"]) & (events["signal"] == k["signal"])] \
            if not events.empty else events
        if len(hit):
            first = hit["start"].min()
            lag_h = (first - k["fault_start"]).total_seconds() / 3600
            rows.append(dict(machine=k["machine_id"], planted_fault=k["fault"], detected="Yes",
                             first_alert=first, detection_lag_hours=round(lag_h, 1)))
        else:
            rows.append(dict(machine=k["machine_id"], planted_fault=k["fault"], detected="No",
                             first_alert=None, detection_lag_hours=None))
    result = pd.DataFrame(rows)
    # alerts on a machine+signal with no planted fault (secondary symptoms or false alarms)
    planted = set(zip(key["machine_id"], key["signal"]))
    if events.empty:
        false_alarms = events
    else:
        mask = [(m, s) not in planted for m, s in zip(events["machine_id"], events["signal"])]
        false_alarms = events[mask]
    return result, false_alarms
