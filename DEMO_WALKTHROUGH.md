# RunSOS — What's actually running today

This package contains a working prototype of the two pieces of RunSOS that
carry the most technical risk: the anomaly classification engine (SRS
3.5.3) and the carer-facing alert dashboard (SRS 3.2). It runs on synthetic
data — we don't have a real device feed yet — but the code, thresholds,
and output schema are the real design we intend to carry forward.

## What to show in your recording (~2–3 minutes)

1. **Run the pipeline in a terminal** (proves it's real, not a mockup):
   ```
   python3 data_generator.py   # generates 6h of synthetic HR/SpO2/temp/motion telemetry
   python3 classifier.py       # classifies events: RAG severity + confidence + tags
   python3 plot_events.py      # renders classification_chart.png
   ```
   Narrate: "This generates realistic vitals for one patient, injects five
   clinically distinct events, and the classifier — rule-based thresholds
   plus a rolling z-score confidence layer — correctly detects all five:
   tachycardia, desaturation, bradycardia, a fall, and prolonged inactivity."

2. **Open `classification_chart.png`** — shows the raw vitals with detected
   events shaded by RAG colour. This is your "what does the model do"
   answer in one image.

3. **Open `runsos_carer_dashboard.html`** in a browser — press play. It
   replays the same telemetry in real time, showing:
   - live vitals gauges that flag red/amber when an event is active
   - a scrolling 3-hour waveform view
   - alerts streaming into the carer feed with severity, confidence,
     suggested tags, and an Acknowledge/Escalate action — mirroring
     SRS 3.2.3's acknowledgment flow
   Use the speed button (1x/4x/8x) to move through the full 6 hours quickly.

## Be upfront about scope (this is a strength, not a weakness)

Say plainly in your submission:
- Data is synthetic, generated to match realistic HR/SpO2/temp/motion
  ranges and injected with labelled anomalies as ground truth.
- The classifier is currently rule-based thresholds (SRS's own "default/
  initial" mode) plus a statistical confidence layer — not yet a trained
  ML model, since no real patient data exists yet to train one on. That's
  the honest state of a pre-seed health-tech project pre-pilot.
- The dashboard is a functional prototype, not the final carer app — but
  the interaction model (RAG dashboard, acknowledgment flow, escalation)
  is the real one from the SRS, running against real classifier output.

## Files in this package
- `data_generator.py` — synthetic telemetry generator with labelled events
- `classifier.py` — the anomaly classification engine
- `plot_events.py` — chart renderer
- `telemetry.csv`, `classified_events.json`, `ground_truth.json` — sample run output
- `classification_chart.png` — static chart for quick viewing
- `runsos_carer_dashboard.html` — interactive carer dashboard (open directly in any browser, no server needed)
