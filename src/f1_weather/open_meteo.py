"""Retrieve hourly historical weather from Open-Meteo using requests/pandas."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


def download_historical_weather(
    races_path="data/raw/archive/races.csv",
    circuits_path="data/raw/archive/circuits.csv",
    output_path="data/raw/open_meteo_race_weather.csv",
    start_year=None,
    end_year=None,
    model="era5",
    pause=0.15,
):
    """Download hourly weather for each F1 race date at its circuit.

    Expects Ergast/Jolpica-style ``races.csv`` and ``circuits.csv`` files.
    The historical API returns gridded reanalysis estimates, not trackside
    measurements. This request uses UTC race dates and hourly weather.
    """
    races = pd.read_csv(races_path, na_values=[r"\N"])
    circuits = pd.read_csv(circuits_path, na_values=[r"\N"])
    races.columns = races.columns.str.strip().str.lower()
    circuits.columns = circuits.columns.str.strip().str.lower()
    required_races = {"raceid", "year", "circuitid", "name", "date"}
    required_circuits = {"circuitid", "lat", "lng"}
    if missing := required_races - set(races.columns):
        raise ValueError(f"Race file is missing columns: {', '.join(sorted(missing))}")
    if missing := required_circuits - set(circuits.columns):
        raise ValueError(f"Circuit file is missing columns: {', '.join(sorted(missing))}")

    races["year"] = pd.to_numeric(races["year"], errors="coerce")
    races["date"] = pd.to_datetime(races["date"], errors="coerce")
    races = races.dropna(subset=["year", "date"])
    if start_year is not None:
        races = races[races["year"] >= int(start_year)]
    if end_year is not None:
        races = races[races["year"] <= int(end_year)]
    circuit_cols = ["circuitid", "lat", "lng"] + [
        name for name in ("name", "location", "country") if name in circuits
    ]
    races = races.merge(circuits[circuit_cols], on="circuitid", how="left", suffixes=("_race", "_circuit"))
    races = races.dropna(subset=["lat", "lng"])
    if races.empty:
        raise ValueError("No races with valid dates and circuit coordinates were found")

    frames = []
    with requests.Session() as http:
        for _, race in races.iterrows():
            day = race["date"].strftime("%Y-%m-%d")
            params = {
                "latitude": float(race["lat"]),
                "longitude": float(race["lng"]),
                "start_date": day,
                "end_date": day,
                "hourly": "temperature_2m,precipitation,rain,wind_speed_10m,wind_gusts_10m",
                "timezone": "UTC",
                "wind_speed_unit": "ms",
                "models": model,
            }
            response = http.get(ARCHIVE_URL, params=params, timeout=60)
            response.raise_for_status()
            payload = response.json()
            frame = pd.DataFrame(payload.get("hourly", {}))
            if frame.empty:
                print(f"No hourly weather returned for {race['name_race']} ({day})")
                continue
            frame = frame.rename(columns={
                "time": "weather_time",
                "temperature_2m": "air_temperature_c",
                "precipitation": "precipitation_mm",
                "rain": "rain_mm",
                "wind_speed_10m": "wind_speed_ms",
                "wind_gusts_10m": "wind_gusts_ms",
            })
            frame["race_id"] = int(race["raceid"])
            frame["race_name"] = race["name_race"]
            frame["race_date"] = day
            frame["circuit_id"] = int(race["circuitid"])
            frame["circuit"] = race.get("name_circuit")
            frame["location"] = race.get("location")
            frame["country"] = race.get("country")
            frame["latitude"] = float(race["lat"])
            frame["longitude"] = float(race["lng"])
            frame["weather_model"] = model
            frames.append(frame)
            print(f"Downloaded Open-Meteo weather for {race['year']:.0f} {race['name_race']} ({day})")
            time.sleep(pause)

    result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(destination, index=False)
    return result
