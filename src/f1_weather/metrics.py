"""Race position change and weather comparison metrics."""

from __future__ import annotations

import pandas as pd


def calculate_overtake(laps: pd.DataFrame) -> pd.DataFrame:
    """Calculate each driver's lap-to-lap position changes.

    A positive ``positions_gained`` means moving toward P1. It is a net
    position change proxy, not a count of on-track passes (pit stops and DNFs
    can also change positions). Input should contain driver_id, lap_number,
    and position, and ideally season/event/session_key.
    """
    frame = laps.copy()
    required = {"driver_id", "lap_number", "position"}
    if required - set(frame):
        raise ValueError(f"Required columns: {', '.join(sorted(required))}")
    group = [c for c in ("season", "event", "session_key", "driver_id") if c in frame]
    frame = frame.sort_values(group + ["lap_number"])
    frame["previous_position"] = frame.groupby(group, dropna=False)["position"].shift()
    frame["positions_gained"] = frame["previous_position"] - frame["position"]
    # A pass between adjacent laps is counted from the change in pairwise order.
    # This convention does not count a driver as passing themselves or count a
    # single place gained as multiple overtakes.
    frame["overtakes"] = frame["positions_gained"].clip(lower=0)
    frame["overtakes"] = frame["overtakes"].fillna(0).astype(int)
    frame["positions_gained"] = frame["positions_gained"].fillna(0)
    return frame.reset_index(drop=True)


def race_position_summary(laps: pd.DataFrame) -> pd.DataFrame:
    """Summarize net gain, gains/losses, and total passes by driver and race."""
    changes = calculate_overtake(laps)
    group = [c for c in ("season", "event", "session_key", "driver_id") if c in changes]
    summary = changes.groupby(group, dropna=False).agg(
        net_positions_gained=("positions_gained", "sum"),
        positions_gained_total=("positions_gained", lambda x: x.clip(lower=0).sum()),
        positions_lost_total=("positions_gained", lambda x: -x.clip(upper=0).sum()),
        estimated_overtakes=("overtakes", "sum"),
        laps_recorded=("lap_number", "nunique"),
    ).reset_index()
    return summary


def weather_comparison(data: pd.DataFrame, outcome: str = "positions_gained") -> pd.DataFrame:
    """Compare an outcome for wet and dry observations, with sample sizes."""
    if "rain" not in data or outcome not in data:
        raise ValueError("Data must contain 'rain' and the selected outcome column")
    frame = data.dropna(subset=[outcome]).copy()
    frame["weather"] = frame["rain"].map({True: "Wet", False: "Dry"})
    return frame.groupby("weather")[outcome].agg(["count", "mean", "median", "std"]).reset_index()
