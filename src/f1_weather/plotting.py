"""Reusable figures for the F1 weather project."""



from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .metrics import calculate_overtake


def plot_weather_impact(data: pd.DataFrame, outcome: str = "positions_gained", ax=None):
    """Plot lap-level outcome distributions for wet and dry conditions."""
    frame = data.copy()
    if "rain" not in frame:
        raise ValueError("Data must contain a rain column")
    if outcome not in frame and {"driver_id", "lap_number", "position"}.issubset(frame.columns):
        frame = calculate_overtake(frame)
    if outcome not in frame:
        raise ValueError(f"Data must contain '{outcome}' or position columns to calculate it")
    frame["weather"] = frame["rain"].map({True: "Wet", False: "Dry"})
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=frame.dropna(subset=[outcome, "weather"]), x="weather", y=outcome,
                order=["Dry", "Wet"], showfliers=False, ax=ax)
    ax.set(xlabel="Weather", ylabel=outcome.replace("_", " ").title(),
           title=f"{outcome.replace('_', ' ').title()} in wet and dry conditions")
    return ax


def plot_circuit_overtakes(data: pd.DataFrame, ax=None):
    """Plot estimated overtakes by circuit/event."""
    frame = data.copy()
    if "overtakes" not in frame:
        frame = calculate_overtake(frame)
    if "event" not in frame:
        raise ValueError("Data must contain an event column")
    summary = frame.groupby("event", as_index=False)["overtakes"].sum().sort_values("overtakes")
    if ax is None:
        _, ax = plt.subplots(figsize=(9, max(4, len(summary) * 0.35)))
    sns.barplot(data=summary, x="overtakes", y="event", color="#e10600", ax=ax)
    ax.set(xlabel="Estimated position gains", ylabel="Circuit / event", title="Position gains by event")
    return ax
