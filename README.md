# F1 and the Weather

Reusable tools for exploring how race weather relates to lap-by-lap position changes. The package currently uses OpenF1's historical endpoints (coverage from 2023 onward) so the data download is reproducible without credentials. See the [OpenF1 API documentation](https://openf1.org/docs/) for endpoint details.

## Set up

From the project directory, install the package and development tools:

```bash
python -m pip install -e ".[dev]"
```

## Get the data

Run this from the project directory. The default downloads the 2023–2025 race sessions and writes CSVs under `data/raw/`:

```bash
python -c "from f1_weather import download_race_data; download_race_data(range(2023, 2026))"
```

OpenF1 data collection is session-by-session and can take several minutes. To limit the scope while developing, try one year, e.g. `download_race_data([2023])`. The API currently documents historical coverage beginning in 2023; use other sources such as FastF1 for older seasons.

## Build the analysis table

```python
import pandas as pd
from f1_weather import build_analysis_table, calculate_overtake, race_position_summary

laps = pd.read_csv("data/raw/openf1_race_laps.csv")
weather = pd.read_csv("data/raw/openf1_race_weather.csv")
analysis = build_analysis_table(laps, weather)
analysis = calculate_overtake(analysis)
summary = race_position_summary(analysis)
analysis.to_csv("data/processed/race_laps_weather.csv", index=False)
summary.to_csv("data/processed/driver_race_summary.csv", index=False)
```

OpenF1 lap timing does not itself include race position. The downloader also retrieves position event observations and assigns each lap the latest recorded position for that driver (up to ten minutes old). `positions_gained` is the change in rank between consecutive recorded laps. It does not identify on-track passes: pit stops, retirements, and timing gaps can also move a driver's rank. Call these values **position changes** in conclusions unless you separately identify actual passing events.

## Analysis and plots

```python
from f1_weather import fit_weather_model, plot_weather_impact, plot_circuit_overtakes
import matplotlib.pyplot as plt

model = fit_weather_model(analysis)
print(model.summary())
plot_weather_impact(analysis)
plot_circuit_overtakes(analysis)
plt.show()
```

The weather model is exploratory and estimates association, not causation. Compare sample sizes by rain status, account for race differences, and discuss the limited number of wet races before interpreting its coefficient.

## Package modules

- `acquisition.py`: download race sessions, lap timing, and weather.
- `cleaning.py`: normalize fields and types.
- `pipeline.py`: align lap rows with the nearest weather observation in the same session.
- `metrics.py`: lap position changes, driver/race summaries, and wet/dry summaries.
- `analysis.py`: exploratory OLS association model.
- `plotting.py`: wet/dry boxplot and event position-change chart.

## Project scope and limitations

Start with a single season and verify the joined data before scaling up. Weather is measured at intervals and joined to laps by nearest timestamp (within ten minutes by default), so this does not represent each car's exact local conditions. Do not describe position rank changes as true overtaking maneuvers without additional timing/track-position evidence. Raw API data are intentionally ignored by git; keep generated results local or publish them separately with source and retrieval date.
