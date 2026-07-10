import pandas as pd
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

df = pd.read_csv("telemetry.csv", parse_dates=["timestamp"])
with open("classified_events.json") as f:
    events = json.load(f)

RAG_COLOR = {"CRITICAL": "#D64545", "WARNING": "#E0A02C", "NORMAL": "#3E9F4C"}

fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
fig.suptitle("RunSOS Anomaly Classification Engine — Patient P-104 (synthetic telemetry)", fontsize=13, fontweight="bold")

axes[0].plot(df["timestamp"], df["hr_bpm"], color="#1f4e79", linewidth=0.8)
axes[0].axhspan(50, 100, color="#3E9F4C", alpha=0.07)
axes[0].set_ylabel("HR (bpm)")

axes[1].plot(df["timestamp"], df["spo2_pct"], color="#1f4e79", linewidth=0.8)
axes[1].axhspan(94, 100, color="#3E9F4C", alpha=0.07)
axes[1].set_ylabel("SpO2 (%)")

axes[2].plot(df["timestamp"], df["motion_g"], color="#1f4e79", linewidth=0.8)
axes[2].set_ylabel("Motion (g)")
axes[2].set_xlabel("Time")

for ev in events:
    color = RAG_COLOR[ev["severity"]]
    for ax in axes:
        ax.axvspan(pd.Timestamp(ev["start_ts"]), pd.Timestamp(ev["end_ts"]), color=color, alpha=0.35)
    axes[0].annotate(ev["type"], (pd.Timestamp(ev["start_ts"]), axes[0].get_ylim()[1] * 0.95),
                      fontsize=8, rotation=90, va="top", color=color, fontweight="bold")

for ax in axes:
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.grid(alpha=0.2)

plt.tight_layout()
plt.savefig("classification_chart.png", dpi=150)
print("Saved classification_chart.png")
