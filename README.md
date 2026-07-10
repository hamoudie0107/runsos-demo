# RunSOS — Anomaly Classification Engine + Carer Dashboard (Prototype)

Functional prototype of the two highest-risk technical components of the
RunSOS platform (see full SRS for context): the anomaly classification
engine and the carer-facing alert dashboard.

**Live demo:** https://YOUR-USERNAME.github.io/runsos-demo/

## What's real vs simulated

- **Real:** the classification logic, thresholds, output schema, and the
  dashboard's interaction model (RAG status, acknowledgment/escalation
  flow) — this is the actual design intended for production.
- **Simulated:** the input data. We don't have a real device feed yet, so
  `data_generator.py` produces realistic synthetic HR/SpO2/temperature/
  motion telemetry with labelled ground-truth events to validate the
  classifier against.

## Run it yourself

```bash
pip install pandas numpy matplotlib
python3 data_generator.py   # generates telemetry.csv + ground_truth.json
python3 classifier.py       # classifies events -> classified_events.json
python3 plot_events.py      # renders classification_chart.png
```

Then open `index.html` (or `runsos_carer_dashboard.html`) directly in a
browser — no server or build step needed.

## Result

The classifier correctly identified 5/5 injected event types — tachycardia,
bradycardia, desaturation, fall, and prolonged inactivity — each with a
severity (RAG), confidence score, and suggested clinical tags.

## Files

| File | Purpose |
|---|---|
| `data_generator.py` | Synthetic biometric telemetry generator |
| `classifier.py` | Rule-based + statistical anomaly classification engine |
| `plot_events.py` | Chart renderer |
| `index.html` / `runsos_carer_dashboard.html` | Interactive carer dashboard |
| `telemetry.csv`, `classified_events.json`, `ground_truth.json` | Sample run output |
| `classification_chart.png` | Static chart of a sample run |
| `DEMO_WALKTHROUGH.md` | Recording script / submission notes |
