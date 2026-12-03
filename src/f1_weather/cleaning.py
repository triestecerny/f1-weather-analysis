"""Cleaning helpers for lap timing and weather data."""

from __future__ import annotations

import pandas as pd


def normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with lowercase, underscore-separated column names."""
    result = frame.copy()
    result.columns = (
        result.columns.astype(str).str.strip().str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True).str.strip("_")
    )
    return result


def clean_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """Standardize common FastF1/OpenF1 fields and remove unusable rows.

    The returned table has one row per driver and lap. Missing position is
    retained because some timing feeds omit a driver at particular intervals.
    """
    frame = normalize_columns(laps)
    aliases = {
        "driver": "driver_id", "driverid": "driver_id", "driver_number": "driver_id",
        "lapnumber": "lap_number", "lap": "lap_number", "position": "position",
        "race": "event", "meeting_name": "event", "year": "season",
    }
    frame = frame.rename(columns={k: v for k, v in aliases.items() if k in frame and v not in frame})
    required = {"driver_id", "lap_number", "position"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Lap data is missing required columns: {', '.join(sorted(missing))}")
    frame["driver_id"] = frame["driver_id"].astype("string").str.strip()
    for col in ("lap_number", "position", "season"):
        if col in frame:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=["driver_id", "lap_number"])
    frame["lap_number"] = frame["lap_number"].astype(int)
    if "position" in frame:
        frame["position"] = pd.to_numeric(frame["position"], errors="coerce")
    frame = frame.sort_values([c for c in ("season", "event", "session_key", "driver_id", "lap_number") if c in frame])
    return frame.drop_duplicates([c for c in ("season", "event", "session_key", "driver_id", "lap_number") if c in frame], keep="last").reset_index(drop=True)


def clean_weather(weather: pd.DataFrame) -> pd.DataFrame:
    """Normalize weather columns and convert rainfall values to booleans."""
    frame = normalize_columns(weather)
    aliases = {"date": "date", "airtemp": "air_temperature", "tracktemp": "track_temperature",
               "rainfall": "rain", "wind_speed": "wind_speed"}
    frame = frame.rename(columns={k: v for k, v in aliases.items() if k in frame and v not in frame})
    if "rain" in frame:
        values = frame["rain"].astype("string").str.lower().str.strip()
        frame["rain"] = values.isin(["true", "1", "yes", "rain", "wet"])
    for col in ("air_temperature", "track_temperature", "humidity", "pressure", "wind_speed"):
        if col in frame:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame
