import pandas as pd
import pytest

from src.alerts import build_events, validate
from src.detect import detect
from src.generate_data import generate
from src.health import current_health, daily_health


@pytest.fixture(scope="module")
def pipeline():
    readings, key = generate()
    det = detect(readings)
    daily = daily_health(det)
    return readings, key, det, daily, build_events(det)


def test_data_shape_and_label(pipeline):
    readings, key, *_ = pipeline
    assert len(readings) == 5 * 30 * 24
    assert readings["machine_id"].nunique() == 5
    assert (readings["data_source"] == "SIMULATED").all()
    assert len(key) == 3


def test_generation_is_reproducible():
    a, _ = generate()
    b, _ = generate()
    pd.testing.assert_frame_equal(a, b)


def test_all_planted_faults_detected(pipeline):
    _, key, _, _, events = pipeline
    result, _ = validate(events, key)
    assert (result["detected"] == "Yes").all()


def test_detection_happens_after_fault_starts(pipeline):
    _, key, _, _, events = pipeline
    result, _ = validate(events, key)
    assert (result["detection_lag_hours"] >= 0).all()


def test_healthy_machines_have_no_alerts(pipeline):
    *_, events = pipeline
    assert not events["machine_id"].isin(["M1", "M3"]).any()


def test_health_scores(pipeline):
    *_, daily, _ = pipeline
    cur = current_health(daily).set_index("machine_id")
    assert cur.loc["M1", "status"] == "Healthy"
    assert cur.loc["M3", "status"] == "Healthy"
    assert cur.loc["M2", "status"] == "Critical"
    assert cur.loc["M4", "status"] == "Critical"
    assert cur.loc["M5", "status"] != "Healthy"
    assert cur["health_score"].between(0, 100).all()


def test_every_flag_has_a_reason(pipeline):
    _, _, det, *_ = pipeline
    assert (det.loc[det["flag_any"], "reason"].str.len() > 0).all()
