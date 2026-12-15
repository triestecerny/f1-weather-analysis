"""Download recent historical race laps and weather from the OpenF1 API."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

API = "https://api.openf1.org/v1"


def _get(
    endpoint: str,
    params: dict,
    timeout: int = 60,
    max_retries: int = 4,
    backoff: float = 2.0,
) -> pd.DataFrame:
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            response = requests.get(f"{API}/{endpoint}", params=params, timeout=timeout)
            if response.status_code == 404:
                return pd.DataFrame()
            if response.status_code == 429 and attempt < max_retries:
                retry_after = response.headers.get("Retry-After")
                if retry_after:
                    try:
                        wait_seconds = float(retry_after)
                    except ValueError:
                        wait_seconds = backoff * (2**attempt)
                else:
                    wait_seconds = backoff * (2**attempt)
                time.sleep(min(wait_seconds, 30.0))
                continue
            response.raise_for_status()
            payload = response.json()
            if isinstance(payload, list):
                return pd.DataFrame(payload)
            return pd.DataFrame([payload]) if payload else pd.DataFrame()
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 404:
                return pd.DataFrame()
            last_exc = exc
            if attempt < max_retries:
                time.sleep(backoff * (2**attempt))
                continue
            raise
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(backoff * (2**attempt))
                continue
            raise
    if last_exc is not None:
        raise last_exc
    return pd.DataFrame()


def download_race_data(years=range(2023, 2027), output_dir="data/raw", pause=0.75):
    """Fetch race session laps and weather into CSVs; returns both tables.

    OpenF1 historical coverage starts in 2023. Session data are requested once
    per year, then laps, weather, and position once per race session.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    sessions = pd.concat(
        [_get("sessions", {"year": int(year), "session_name": "Race"}) for year in years],
        ignore_index=True,
    )
    if sessions.empty:
        raise RuntimeError("No race sessions returned; check the selected years or API availability")
    laps_frames, weather_frames = [], []
    for _, session in sessions.iterrows():
        key = int(session["session_key"])
        event_name = session.get("meeting_name") or session.get("circuit_short_name") or f"session_{key}"
        metadata = {
            "season": int(session["year"]),
            "event": event_name,
            "session_key": key,
            "circuit_short_name": session.get("circuit_short_name"),
        }
        try:
            laps = _get("laps", {"session_key": key})
            weather = _get("weather", {"session_key": key})
            positions = _get("position", {"session_key": key})
        except requests.RequestException as exc:
            print(f"Skipping session {key}: {exc}")
            continue

        if laps.empty:
            print(f"No lap records returned for {metadata['season']} {metadata['event']} (session {key})")
            time.sleep(pause)
            continue

        # Lap timing has no position field. Position is a separate event stream;
        # align its observations to each lap boundary before calculating changes.
        if "date_start" in laps:
            laps["date_start"] = pd.to_datetime(laps["date_start"], utc=True, errors="coerce")
        if not positions.empty and "date_start" in laps:
            positions = positions.copy()
            positions["date"] = pd.to_datetime(positions["date"], utc=True, errors="coerce")
            positions = positions.dropna(subset=["date", "position"])
            position_rows = []
            for driver, driver_laps in laps.groupby("driver_number"):
                driver_positions = positions.loc[positions["driver_number"].eq(driver)].sort_values("date")
                driver_laps = driver_laps.copy()
                driver_laps["position"] = pd.NA
                valid_times = driver_laps["date_start"].notna()
                if driver_positions.empty or not valid_times.any():
                    position_rows.append(driver_laps)
                else:
                    valid_laps = (
                        driver_laps.loc[valid_times]
                        .drop(columns=["position"], errors="ignore")
                        .sort_values("date_start")
                    )
                    joined = pd.merge_asof(
                        valid_laps,
                        driver_positions[["date", "position"]].sort_values("date"),
                        left_on="date_start",
                        right_on="date",
                        direction="backward",
                        tolerance=pd.Timedelta("10min"),
                    )
                    driver_laps.loc[valid_times, "position"] = joined["position"].to_numpy()
                    position_rows.append(driver_laps)
            laps = pd.concat(position_rows, ignore_index=True)

        for frame in (laps, weather):
            if not frame.empty:
                for column, value in metadata.items():
                    frame[column] = value
        laps_frames.append(laps)
        if not weather.empty:
            weather_frames.append(weather)
        print(f"Downloaded {metadata['season']} {metadata['event']} (session {key})")
        time.sleep(pause)

    laps_all = pd.concat(laps_frames, ignore_index=True) if laps_frames else pd.DataFrame()
    weather_all = pd.concat(weather_frames, ignore_index=True) if weather_frames else pd.DataFrame()
    laps_all.to_csv(output / "openf1_race_laps.csv", index=False)
    weather_all.to_csv(output / "openf1_race_weather.csv", index=False)
    sessions.to_csv(output / "openf1_race_sessions.csv", index=False)
    return laps_all, weather_all, sessions