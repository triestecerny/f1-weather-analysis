"""Download recent historical race laps and weather from the OpenF1 API."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

API = "https://api.openf1.org/v1"


def _get(endpoint: str, params: dict, timeout: int = 60) -> pd.DataFrame:
    response = requests.get(f"{API}/{endpoint}", params=params, timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    return pd.DataFrame(payload)


def download_race_data(years=range(2023, 2026), output_dir="data/raw", pause=0.15):
    """Fetch race session laps and weather into CSVs; returns both tables.

    OpenF1 historical coverage starts in 2023. Session data are requested once
    per year, then laps and weather once per race session. This is intentionally
    limited to Race sessions to keep collection manageable.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    sessions = pd.concat([_get("sessions", {"year": int(year), "session_name": "Race"}) for year in years], ignore_index=True)
    if sessions.empty:
        raise RuntimeError("No race sessions returned; check the selected years or API availability")
    laps_frames, weather_frames = [], []
    for _, session in sessions.iterrows():
        key = int(session["session_key"])
        metadata = {"season": int(session["year"]), "event": session.get("meeting_name"), "session_key": key,
                    "circuit_short_name": session.get("circuit_short_name")}
        try:
            laps = _get("laps", {"session_key": key})
            weather = _get("weather", {"session_key": key})
            positions = _get("position", {"session_key": key})
        except requests.RequestException as exc:
            print(f"Skipping session {key}: {exc}")
            continue
        # Lap timing has no position field. Position is a separate event stream;
        # align its observations to each lap boundary before calculating changes.
        if not positions.empty:
            positions = positions.sort_values("date").copy()
            positions["date"] = pd.to_datetime(positions["date"], utc=True)
            laps["date_start"] = pd.to_datetime(laps["date_start"], utc=True, errors="coerce")
            position_rows = []
            for driver, driver_laps in laps.groupby("driver_number"):
                driver_positions = positions.loc[positions["driver_number"].eq(driver)].sort_values("date")
                if driver_positions.empty:
                    driver_laps = driver_laps.copy()
                    driver_laps["position"] = pd.NA
                    position_rows.append(driver_laps)
                else:
                    position_rows.append(pd.merge_asof(
                        driver_laps.sort_values("date_start"), driver_positions[["date", "position"]],
                        left_on="date_start", right_on="date", direction="backward",
                        tolerance=pd.Timedelta("10min"),
                    ))
            laps = pd.concat(position_rows, ignore_index=True)
        for frame in (laps, weather):
            for column, value in metadata.items():
                frame[column] = value
        laps_frames.append(laps)
        weather_frames.append(weather)
        print(f"Downloaded {metadata['season']} {metadata['event']} (session {key})")
        time.sleep(pause)
    laps_all = pd.concat(laps_frames, ignore_index=True) if laps_frames else pd.DataFrame()
    weather_all = pd.concat(weather_frames, ignore_index=True) if weather_frames else pd.DataFrame()
    laps_all.to_csv(output / "openf1_race_laps.csv", index=False)
    weather_all.to_csv(output / "openf1_race_weather.csv", index=False)
    sessions.to_csv(output / "openf1_race_sessions.csv", index=False)
    return laps_all, weather_all, sessions
