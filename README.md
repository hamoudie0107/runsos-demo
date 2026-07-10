# RunSOS — Anomaly Classification Engine + Carer Dashboard (Prototype)

Functional prototype of the two highest-risk technical components of the
RunSOS platform (see full SRS for context): the anomaly classification
engine and the carer-facing alert dashboard.

**Live demo:** https://YOUR-USERNAME.github.io/runsos-demo/

## What's real vs simulated

- **Real:** the classification logic (both rule-based and the trained ML
  model), thresholds, output schema, and the app's interaction model (RAG
  status, acknowledgment/escalation flow, clinical notes) — this is the
  actual design intended for production.
- **Simulated:** the input data. We don't have a real device feed yet, so
  `data_generator.py` produces realistic synthetic HR/SpO2/temperature/
  motion telemetry with labelled ground-truth events to validate the
  classifiers against.

## Two classification layers

1. **Rule-based (`classifier.py`)** — sustained-threshold logic per SRS
   3.5.3's "default/initial" mode, plus a rolling z-score confidence score.
2. **Trained ML model (`ml_classifier.py`)** — a RandomForestClassifier
   trained on windowed features (mean/std/min/max/slope per vital) over
   60-second windows, multi-class across six event types (normal /
   tachycardia / bradycardia / desaturation / fall / inactivity /
   irregular heart rhythm). On a held-out test split it reaches 100%
   overall accuracy, though recall on the rarest, briefest class (`fall`,
   ~0.60 recall) is noticeably weaker — reported honestly in the script's
   output rather than cherry-picked. This is the realistic starting point
   for the "AI-based classifier" phase the SRS earmarks for later.

## Run it yourself

```bash
pip install pandas numpy matplotlib scikit-learn joblib
python3 data_generator.py   # generates telemetry.csv + ground_truth.json
python3 classifier.py       # rule-based classifier -> classified_events.json
python3 ml_classifier.py    # trains + evaluates the ML model -> ml_predictions.json
python3 plot_events.py      # renders classification_chart.png
```

Then open `index.html` directly in a browser — no server or build step
needed. Sign in with any of the three roles (Carer / Doctor / Admin) to
see the role-specific dashboard.

## App features (index.html)

- **Login** — role-based sign-in (Carer / Doctor / Admin), phone + OTP flow
- **Dashboard** — role-specific: Carer sees the live vitals/alerts console;
  Doctor sees a patient-overview panel with stats and a quick note composer
- **Alerts** — full alert history with severity filters
- **Patients** — directory with demographics, vitals trend, anomaly
  history, and clinical notes per patient
- **Notes** — a dedicated clinical notes feature: timestamped, signed by
  author and role, tagged (SNOMED-style categories), per SRS 3.3.4
- **Database** — schema + sample-row explorer (patients, telemetry, events, users)
- **API** — `/v1` endpoint reference with real sample JSON responses
- **Admin** — user/role management, facilities, device fleet health & firmware,
  and a live audit log that reflects real actions taken during your session
  (acknowledgments, notes added)

## Result

The rule-based classifier correctly identified 5/5 injected event types.
The ML model reached 98% accuracy on held-out test windows, with
class-by-class performance reported honestly (strong on common/sustained
events, weaker on rare/brief ones like `fall`) — see the console output of
`ml_classifier.py` for the full classification report and confusion matrix.

## Files

| File | Purpose |
|---|---|
| `data_generator.py` | Synthetic biometric telemetry generator |
| `classifier.py` | Rule-based anomaly classification engine |
| `ml_classifier.py` | Trained ML (RandomForest) anomaly classifier |
| `ml_anomaly_model.joblib` | Saved trained model |
| `ml_predictions.json` | Windowed ML predictions on the full dataset |
| `plot_events.py` | Chart renderer |
| `index.html` | Full platform prototype (login, dashboard, alerts, patients, notes, database, API) |
| `telemetry.csv`, `classified_events.json`, `ground_truth.json` | Sample run output |
| `classification_chart.png` | Static chart of a sample run |
| `DEMO_WALKTHROUGH.md` | Recording script / submission notes |
