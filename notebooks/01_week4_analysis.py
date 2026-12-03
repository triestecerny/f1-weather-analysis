"""Week 4–5 script: create a joined analysis dataset and core outputs.

Run from the repository root after downloading data:
    python notebooks/01_week4_analysis.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from f1_weather import (
    build_analysis_table, calculate_overtake, fit_weather_model,
    plot_circuit_overtakes, plot_weather_impact, race_position_summary,
    weather_comparison,
)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "reports" / "figures"
PROCESSED.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

LAPS_FILE = RAW / "openf1_race_laps.csv"
WEATHER_FILE = RAW / "openf1_race_weather.csv"
if not LAPS_FILE.exists() or not WEATHER_FILE.exists():
    raise FileNotFoundError(
        "OpenF1 files are missing. From the project root, run:\n"
        'uv run python -c "from f1_weather import download_race_data; '
        'download_race_data([2023])"\n'
        f"Expected: {LAPS_FILE} and {WEATHER_FILE}"
    )

laps = pd.read_csv(LAPS_FILE)
weather = pd.read_csv(WEATHER_FILE)
analysis = calculate_overtake(build_analysis_table(laps, weather))
analysis.to_csv(PROCESSED / "race_laps_weather.csv", index=False)
race_position_summary(analysis).to_csv(PROCESSED / "driver_race_summary.csv", index=False)
weather_comparison(analysis).to_csv(PROCESSED / "wet_dry_summary.csv", index=False)

model = fit_weather_model(analysis)
(PROCESSED / "weather_model.txt").write_text(model.summary().as_text())

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
plot_weather_impact(analysis, ax=axes[0])
plot_circuit_overtakes(analysis, ax=axes[1])
fig.tight_layout()
fig.savefig(FIGURES / "weather_and_position_changes.png", dpi=160)
print(f"Rows: {len(analysis):,}")
print(f"Rain recorded: {analysis['rain'].notna().sum():,}; wet laps: {analysis['rain'].fillna(False).sum():,}")
print(model.summary())
