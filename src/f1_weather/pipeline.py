"""Join race lap positions to nearest-in-time weather observations."""

from __future__ import annotations

import pandas as pd

from .cleaning import clean_laps, clean_weather


def build_analysis_table(laps: pd.DataFrame, weather: pd.DataFrame, tolerance="10min") -> pd.DataFrame:
    """Clean and join laps with the closest weather observation in a session.

    OpenF1 lap records have date_start and weather records have date. Joining
    by session and nearest time avoids treating weather as constant for a race.
    """
    laps = laps.copy()
    if "position" not in laps:
        raise ValueError("Lap data needs a position column; fetch positions along with lap timing")
    laps = clean_laps(laps)
    weather = clean_weather(weather)
    if "date_start" not in laps or "date" not in weather:
        raise ValueError("Expected lap date_start and weather date timestamps")
    laps["date_start"] = pd.to_datetime(laps["date_start"], utc=True, errors="coerce")
    weather["date"] = pd.to_datetime(weather["date"], utc=True, errors="coerce")
    laps = laps.dropna(subset=["date_start"])
    weather = weather.dropna(subset=["date"])
    by = [c for c in ("session_key",) if c in laps and c in weather]
    if not by:
        raise ValueError("Both tables must include session_key for a safe weather join")
    joined = []
    for key, lap_part in laps.groupby(by, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        mask = pd.Series(True, index=weather.index)
        for col, value in zip(by, key):
            mask &= weather[col].eq(value)
        weather_part = weather.loc[mask].sort_values("date")
        if weather_part.empty:
            part = lap_part.copy()
            for col in ("rain", "air_temperature", "track_temperature", "humidity", "wind_speed"):
                part[col] = pd.NA
            joined.append(part)
            continue
        part = pd.merge_asof(lap_part.sort_values("date_start"), weather_part.sort_values("date"),
                             left_on="date_start", right_on="date", direction="nearest",
                             tolerance=pd.Timedelta(tolerance), suffixes=("", "_weather"))
        joined.append(part)
    result = pd.concat(joined, ignore_index=True)
    if "rain" in result:
        result["rain"] = result["rain"].astype("boolean")
    return result
