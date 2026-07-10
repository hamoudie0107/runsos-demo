"""
RunSOS - Anomaly Detection & Classification Engine (prototype)
================================================================
Implements the logic specified in SRS section 3.5.3 "Anomaly Classification
Engine" and 2.2.2 "Anomaly Detection & Classification Engine":

  Mode 1: Rule-based thresholds (the "default/initial" mode per SRS)
      - Tachycardia / Bradycardia on sustained HR outside safe band
      - Desaturation on sustained SpO2 drop
      - Fall via accel spike -> stillness signature
      - Prolonged inactivity (>2h no meaningful movement)

  Mode 2: Statistical anomaly scoring layer (stand-in for the "AI-based
  classifier" the SRS earmarks as a later phase) using a rolling z-score
  per patient, producing a 0.00-1.00 confidence score attached to every
  rule-based event -- exactly the "Classifier Outputs" fields the SRS
  specifies: Class, Confidence score, Suggested tags.

This is real, runnable code operating on the synthetic telemetry from
data_generator.py. It is not yet trained on real patient data (we have
none), but the thresholding logic, windowing, and output schema are the
actual design we intend to carry into the production classifier once
device data is flowing.
"""

import pandas as pd
import numpy as np
import json

# --- Default clinical thresholds (overridable per-patient, per SRS 3.3.4) ---
THRESHOLDS = {
    "hr_high": 100,        # bpm sustained -> tachycardia
    "hr_low": 50,          # bpm sustained -> bradycardia
    "spo2_critical": 90,   # % sustained -> critical desaturation
    "spo2_warning": 94,    # % sustained -> warning-level desaturation
    "sustain_sec": 20,     # seconds a breach must persist to count (avoid noise)
    "fall_accel_g": 2.2,   # g spike threshold
    "fall_stillness_sec": 15,  # seconds of near-zero motion after spike -> fall confirmed
    "inactivity_min": 120,  # minutes of low motion -> inactivity flag
    "motion_floor_g": 0.03,
    "hr_variability_std": 10,  # rolling HR std above this -> possible irregular rhythm
    "variability_sustain_sec": 60,
}

RAG = {"CRITICAL": "Red", "WARNING": "Amber", "NORMAL": "Green"}


def _sustained_runs(mask, min_len):
    """Return list of (start_idx, end_idx) for runs of True in `mask` at least min_len long."""
    runs = []
    i = 0
    n = len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if (j - i) >= min_len:
                runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def zscore_confidence(series, idx_start, idx_end, window=120):
    """
    Rolling-window z-score used as the confidence signal for an event window
    (stand-in for the AI classifier's confidence output). Higher deviation
    from the patient's own recent baseline -> higher confidence score.
    """
    lo = max(0, idx_start - window)
    baseline = series[lo:idx_start]
    if len(baseline) < 5:
        baseline = series[:idx_start] if idx_start > 5 else series
    mu, sigma = np.mean(baseline), np.std(baseline) + 1e-6
    event_vals = series[idx_start:idx_end]
    z = np.abs((np.mean(event_vals) - mu) / sigma)
    # squash to 0-1 confidence
    conf = 1 - np.exp(-z / 4)
    return round(float(np.clip(conf, 0.05, 0.99)), 2)


def classify(df, freq_sec=5, thresholds=None):
    th = thresholds or THRESHOLDS
    sustain_n = max(1, th["sustain_sec"] // freq_sec)
    inactivity_n = int(th["inactivity_min"] * 60 / freq_sec)

    hr = df["hr_bpm"].to_numpy()
    spo2 = df["spo2_pct"].to_numpy()
    motion = df["motion_g"].to_numpy()
    ts = df["timestamp"].to_numpy()

    events = []

    # --- Tachycardia ---
    for s, e in _sustained_runs(hr > th["hr_high"], sustain_n):
        events.append({
            "type": "tachycardia",
            "metric": "hr_bpm",
            "severity": "CRITICAL" if hr[s:e].max() > 130 else "WARNING",
            "start_ts": str(ts[s]), "end_ts": str(ts[e - 1]),
            "peak_value": round(float(hr[s:e].max()), 1),
            "confidence": zscore_confidence(hr, s, e),
            "suggested_tags": ["possible arrhythmia"] if hr[s:e].max() > 140 else ["exertion or stress response"],
        })

    # --- Bradycardia ---
    for s, e in _sustained_runs(hr < th["hr_low"], sustain_n):
        events.append({
            "type": "bradycardia",
            "metric": "hr_bpm",
            "severity": "CRITICAL" if hr[s:e].min() < 40 else "WARNING",
            "start_ts": str(ts[s]), "end_ts": str(ts[e - 1]),
            "peak_value": round(float(hr[s:e].min()), 1),
            "confidence": zscore_confidence(hr, s, e),
            "suggested_tags": ["sustained bradycardia"],
        })

    # --- Desaturation ---
    for s, e in _sustained_runs(spo2 < th["spo2_warning"], sustain_n):
        sev = "CRITICAL" if spo2[s:e].min() < th["spo2_critical"] else "WARNING"
        events.append({
            "type": "desaturation",
            "metric": "spo2_pct",
            "severity": sev,
            "start_ts": str(ts[s]), "end_ts": str(ts[e - 1]),
            "peak_value": round(float(spo2[s:e].min()), 1),
            "confidence": zscore_confidence(spo2, s, e),
            "suggested_tags": ["possible hypoxia", "GSR collapse risk"] if sev == "CRITICAL" else ["monitor trend"],
        })

    # --- Fall detection: spike followed by stillness ---
    spike_mask = motion > th["fall_accel_g"]
    for s, e in _sustained_runs(spike_mask, 1):
        still_end = min(len(motion), e + int(th["fall_stillness_sec"] / freq_sec) * 4)
        post = motion[e:still_end]
        if len(post) > 0 and np.mean(post) < th["motion_floor_g"] * 1.5:
            events.append({
                "type": "fall",
                "metric": "motion_g",
                "severity": "CRITICAL",
                "start_ts": str(ts[s]), "end_ts": str(ts[min(still_end, len(ts) - 1)]),
                "peak_value": round(float(motion[s:e].max()), 2),
                "confidence": zscore_confidence(motion, s, e),
                "suggested_tags": ["fall risk", "no movement post-impact"],
            })

    # --- Irregular heart rhythm (variability-based, not mean-based) ---
    win = max(2, th["variability_sustain_sec"] // freq_sec)
    rolling_std = pd.Series(hr).rolling(win, min_periods=win).std().to_numpy()
    var_mask = np.nan_to_num(rolling_std) > th["hr_variability_std"]
    for s, e in _sustained_runs(var_mask, win):
        # skip if this window overlaps an already-flagged HR event (avoid double-counting)
        win_start_ts, win_end_ts = ts[s], ts[e - 1]
        overlaps_existing = any(
            ev["metric"] == "hr_bpm" and not (win_end_ts < np.datetime64(ev["start_ts"]) or win_start_ts > np.datetime64(ev["end_ts"]))
            for ev in events
        )
        if overlaps_existing:
            continue
        events.append({
            "type": "irregular_heart_rhythm",
            "metric": "hr_bpm",
            "severity": "WARNING",
            "start_ts": str(ts[s]), "end_ts": str(ts[e - 1]),
            "peak_value": round(float(rolling_std[s:e].max()), 1),
            "confidence": zscore_confidence(hr, s, e),
            "suggested_tags": ["possible AFib", "irregular beat-to-beat variability"],
        })

    # --- Prolonged inactivity ---
    low_motion_mask = motion < th["motion_floor_g"]
    for s, e in _sustained_runs(low_motion_mask, inactivity_n):
        events.append({
            "type": "inactivity",
            "metric": "motion_g",
            "severity": "WARNING",
            "start_ts": str(ts[s]), "end_ts": str(ts[e - 1]),
            "peak_value": round(float((e - s) * freq_sec / 60), 1),  # duration in minutes
            "confidence": zscore_confidence(motion, s, e),
            "suggested_tags": ["extended inactivity", "welfare check recommended"],
        })

    events.sort(key=lambda x: x["start_ts"])
    return events


if __name__ == "__main__":
    df = pd.read_csv("telemetry.csv", parse_dates=["timestamp"])
    events = classify(df)

    print(f"Classified {len(events)} events from {len(df)} telemetry samples\n")
    for ev in events:
        rag = RAG[ev["severity"]]
        print(f"[{rag:6s}] {ev['type']:<14} {ev['start_ts']} -> {ev['end_ts']}  "
              f"peak={ev['peak_value']}  confidence={ev['confidence']}  tags={ev['suggested_tags']}")

    with open("classified_events.json", "w") as f:
        json.dump(events, f, indent=2)

    # quick precision check against ground truth
    with open("ground_truth.json") as f:
        truth = json.load(f)
    detected_types = {e["type"] for e in events}
    truth_types = {e["type"] for e in truth}
    print(f"\nGround truth types: {sorted(truth_types)}")
    print(f"Detected types:     {sorted(detected_types)}")
    print(f"Recall on injected event types: {len(detected_types & truth_types)}/{len(truth_types)}")
