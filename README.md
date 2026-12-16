# F1 and the Weather

Reusable Python package (`f1_weather`), Quarto website, and interactive Streamlit app exploring how recorded track rain and temperature relate to lap-by-lap driver position changes across **104,130 driver-laps in 93 Formula 1 Grand Prix races (2023–2026)**.

* **Published Project Website (GitHub Pages):** <https://triestecerny.github.io/f1-weather-analysis/>
* **Interactive Streamlit App:** <https://f1-weather-analysis-5avki23xvbvx4cdck9srpr.streamlit.app/>

---

## Quick Start & Installation

From the repository root, install dependencies and the `f1_weather` package with `uv`:

```bash
uv sync --extra dev
uv run python -m pip install -e ".[dev]" --no-build-isolation
```

Launch the interactive Streamlit app locally:

```bash
uv run streamlit run app/streamlit_app.py
```

Render the Quarto website locally:

```bash
quarto render
```

---

## Reproducing the Analysis from the Committed Snapshot

A compressed prepared dataset (`data/processed/race_laps_weather.csv.gz`, ~4 MB, collected December 2026) is committed directly in the repository so you can reproduce every table, figure, and model offline without re-querying APIs:

```python
import pandas as pd
import matplotlib.pyplot as plt
from f1_weather import (
    calculate_overtake,
    weather_comparison,
    fit_weather_model,
    plot_weather_impact,
    plot_circuit_overtakes,
)

df = pd.read_csv("data/processed/race_laps_weather.csv.gz")
df = calculate_overtake(df)

print(weather_comparison(df))
model = fit_weather_model(df)
print(model.summary())

plot_weather_impact(df, outcome="overtakes")
plot_circuit_overtakes(df)
plt.show()
```

---

## Rebuilding Data from Raw APIs (Optional)

The pipeline uses the public [OpenF1 API](https://openf1.org/) for race sessions, lap timing, classification positions, and trackside weather, plus [Open-Meteo's Historical Weather API](https://open-meteo.com/) for circuit-coordinate hourly weather context. Neither endpoint requires an API key or environment variables for non-commercial historical queries.

1. **Download OpenF1 race data (collected December 2026):**
   ```bash
   # Single-season quick test:
   uv run python -c "from f1_weather import download_race_data; download_race_data([2023])"

   # Full 2023–2026 multi-season download:
   uv run python -c "from f1_weather import download_race_data; download_race_data([2023, 2024, 2025, 2026], pause=0.75)"
   ```
   OpenF1 collection runs session-by-session and takes several minutes for all four seasons (historical coverage begins in 2023).

2. **Download Open-Meteo historical circuit weather:**
   ```bash
   uv run python -c "from f1_weather import download_historical_weather; download_historical_weather(start_year=2023, end_year=2026)"
   ```

3. **Align timestamps and build the prepared tables:**
   ```python
   import pandas as pd
   from f1_weather import build_analysis_table, calculate_overtake, race_position_summary

   laps = pd.read_csv("data/raw/openf1_race_laps.csv")
   weather = pd.read_csv("data/raw/openf1_race_weather.csv")
   analysis = build_analysis_table(laps, weather)
   analysis = calculate_overtake(analysis)
   summary = race_position_summary(analysis)

   analysis.to_csv("data/processed/race_laps_weather.csv.gz", index=False, compression="gzip")
   summary.to_csv("data/processed/driver_race_summary.csv", index=False)
   ```

---

## Repository Structure & Data Files

* `src/f1_weather/` — Installable Python package modules:
  * `acquisition.py`: Downloads OpenF1 race sessions, lap timing, position events, and trackside weather.
  * `open_meteo.py`: Downloads hourly historical circuit weather from Open-Meteo.
  * `cleaning.py`: Normalizes field types, timestamps, and missing values.
  * `pipeline.py`: Performs backward as-of timestamp alignment (`merge_asof`) within each `session_key`.
  * `metrics.py`: Computes lap-to-lap rank shifts (`positions_gained`, `overtakes`) and wet/dry summaries.
  * `analysis.py`: Estimates the exploratory `HC3`-robust OLS weather association model.
  * `plotting.py`: Generates wet/dry comparison charts and circuit rank-movement charts.
* `app/streamlit_app.py` — Interactive Streamlit dashboard (`Driver & Race Explorer`, `Weather & Circuit Overview`, `Statistical Model & Data`).
* `index.qmd`, `report.qmd`, `reference.qmd`, `tutorial.qmd`, `_quarto.yml` — Quarto project website sources.
* `docs/` — Rendered GitHub Pages static site output.
* **Data files (Raw vs. Prepared vs. Generated):**
  * **Raw files (`data/raw/`, git-ignored >40 MB):** `openf1_race_laps.csv`, `openf1_race_weather.csv`, `open_meteo_race_weather.csv` (retrieved December 2026).
  * **Prepared snapshot (`data/processed/`, committed):** `race_laps_weather.csv.gz` (compressed driver-lap + aligned weather table used by the report, tutorial, and Streamlit app).
  * **Generated outputs (`docs/`, `_freeze/`):** Rendered HTML pages, figures, and Quarto execution cache.

---

## Data Dictionary (`data/processed/race_laps_weather.csv.gz`)

| Column | Type | Description |
| :--- | :--- | :--- |
| `session_key` | `int` | Unique OpenF1 identifier for a Grand Prix race session. |
| `season` | `int` | Formula 1 championship year (`2023`, `2024`, `2025`, or `2026`). |
| `event` | `str` | Circuit or Grand Prix short name (e.g., `Silverstone`, `Shanghai`). |
| `driver_id` | `str` / `int` | Driver identifier / racing number within the session. |
| `lap_number` | `int` | Completed race lap number (`1` through final lap). |
| `position` | `float` | Driver classification rank at the end of the lap (`1` = P1). |
| `positions_gained` | `float` | Signed lap-to-lap rank change ($\text{position}_{t-1} - \text{position}_t$; positive = moved forward). |
| `overtakes` | `float` | Absolute lap-to-lap rank movement ($|\text{position}_{t-1} - \text{position}_t|$). |
| `rain` | `bool` | Trackside rain indicator aligned at or before lap completion (`True` = wet, `False` = dry). |
| `track_temperature` | `float` | Track surface temperature (°C) from nearest preceding weather observation. |
| `air_temperature` | `float` | Ambient air temperature (°C) from nearest preceding weather observation. |

---

## Scope & Limitations

* **Rank shifts $\neq$ confirmed on-track passes:** OpenF1 lap timing does not directly tag wheel-to-wheel overtakes; `positions_gained` and `overtakes` reflect lap-to-lap classification changes driven by pit stops, safety cars, penalties, and retirements alongside on-track passing.
* **Observational & imbalanced:** Wet laps represent **2.7%** (`2,859` of `104,130`) of recorded driver-laps, and OLS estimates capture linear associations rather than causal weather effects.
* **No secrets required:** No API keys, tokens, or credentials are used or stored anywhere in this repository.