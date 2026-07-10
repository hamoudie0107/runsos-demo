"""
RunSOS - Synthetic Biometric Data Generator
=============================================
Generates realistic per-second HR / SpO2 / Temp / Motion telemetry for one
simulated patient over a configurable time window, with clinically-labelled
anomaly events injected at known points (used as ground truth to validate
the classifier in classifier.py).

This is a prototype data source standing in for real Apple Watch HealthKit
feeds (per SRS section 3.1) while we don't yet have real device data.
"""

import numpy as np
import pandas as pd
import json

RNG = np.random.default_rng(42)


def generate_patient_day(patient_id="P-104", hours=10, freq_sec=5, start_ts="2026-07-10T00:00:00"):
    """
    Generate `hours` of telemetry sampled every `freq_sec` seconds.
    Baseline vitals wander gently (normal physiological variability),
    then we splice in labelled anomaly windows.
    """
    n = int(hours * 3600 / freq_sec)
    t = pd.date_range(start=start_ts, periods=n, freq=f"{freq_sec}s")

    # --- Baseline signals (healthy elderly resting/sleeping profile) ---
    hr = 68 + 3 * np.sin(np.linspace(0, hours / 3, n)) + RNG.normal(0, 1.2, n)
    spo2 = 96.5 + RNG.normal(0, 0.4, n)
    temp = 36.6 + RNG.normal(0, 0.08, n)
    motion = np.abs(RNG.normal(0.05, 0.05, n))  # low-level movement (accel magnitude, g)

    events_truth = []  # ground-truth labels for validation

    def inject(start_min, dur_min, kind):
        """Splice an anomaly window into the signals and record ground truth."""
        s = int(start_min * 60 / freq_sec)
        e = int((start_min + dur_min) * 60 / freq_sec)
        e = min(e, n)
        if kind == "tachycardia":
            hr[s:e] += RNG.normal(45, 4, e - s)
        elif kind == "bradycardia":
            hr[s:e] -= RNG.normal(28, 3, e - s)
        elif kind == "desaturation":
            dip = np.linspace(0, 9, e - s) if (e - s) > 0 else []
            spo2[s:e] -= dip + RNG.normal(0, 0.3, e - s)
        elif kind == "fall":
            # sharp accel spike then near-total stillness (unresponsive)
            spike_len = min(6, e - s)
            motion[s:s + spike_len] += RNG.uniform(2.5, 4.0, spike_len)
            motion[s + spike_len:e] = np.abs(RNG.normal(0.01, 0.01, max(e - s - spike_len, 0)))
        elif kind == "inactivity":
            motion[s:e] = np.abs(RNG.normal(0.008, 0.004, e - s))
        elif kind == "irregular_heart_rhythm":
            # AFib-like: high beat-to-beat variability without a large mean shift
            hr[s:e] += RNG.normal(0, 16, e - s)
        events_truth.append({
            "type": kind,
            "start_min": start_min,
            "duration_min": dur_min,
            "start_ts": str(t[s]),
        })

    # Spread a handful of clinically distinct events across the window
    inject(start_min=25, dur_min=4, kind="tachycardia")
    inject(start_min=70, dur_min=6, kind="desaturation")
    inject(start_min=130, dur_min=5, kind="bradycardia")
    inject(start_min=180, dur_min=3, kind="fall")
    inject(start_min=200, dur_min=130, kind="inactivity")
    inject(start_min=360, dur_min=4, kind="tachycardia")
    inject(start_min=400, dur_min=5, kind="desaturation")
    inject(start_min=440, dur_min=4, kind="bradycardia")
    inject(start_min=470, dur_min=2, kind="fall")
    inject(start_min=500, dur_min=6, kind="irregular_heart_rhythm")
    inject(start_min=540, dur_min=5, kind="irregular_heart_rhythm")

    df = pd.DataFrame({
        "timestamp": t,
        "patient_id": patient_id,
        "hr_bpm": np.round(hr, 1),
        "spo2_pct": np.round(np.clip(spo2, 70, 100), 1),
        "temp_c": np.round(temp, 2),
        "motion_g": np.round(np.clip(motion, 0, None), 3),
    })
    return df, events_truth


if __name__ == "__main__":
    df, truth = generate_patient_day()
    df.to_csv("telemetry.csv", index=False)
    with open("ground_truth.json", "w") as f:
        json.dump(truth, f, indent=2)
    print(f"Generated {len(df)} samples across {df['timestamp'].min()} -> {df['timestamp'].max()}")
    print(f"Injected {len(truth)} ground-truth events:")
    for e in truth:
        print(f"  - {e['type']:<14} @ {e['start_ts']}  ({e['duration_min']} min)")
