"""Reusable figures for the F1 weather project."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import calculate_overtake


def plot_weather_impact(data: pd.DataFrame, outcome: str = "positions_gained", ax=None):
    """Plot mean lap-level outcome and 95% CI for wet and dry conditions."""
    frame = data.copy()
    if "rain" not in frame:
        raise ValueError("Data must contain a rain column")
    if outcome not in frame and {"driver_id", "lap_number", "position"}.issubset(frame.columns):
        frame = calculate_overtake(frame)
    if outcome not in frame:
        raise ValueError(f"Data must contain '{outcome}' or position columns to calculate it")

    frame["weather"] = frame["rain"].map({True: "Wet", False: "Dry"})
    clean = frame.dropna(subset=[outcome, "weather"]).copy()
    clean[outcome] = pd.to_numeric(clean[outcome], errors="coerce")
    clean = clean.dropna(subset=[outcome])

    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 4.5))

    order = ["Dry", "Wet"]
    stats = (
        clean.groupby("weather", as_index=False)[outcome]
        .agg(n="count", mean="mean", std="std")
    )
    stats["weather"] = pd.Categorical(stats["weather"], categories=order, ordered=True)
    stats = stats.sort_values("weather").dropna(subset=["weather"])

    if stats.empty:
        ax.set_title(f"{outcome.replace('_', ' ').title()} in wet and dry conditions")
        ax.text(0.5, 0.5, "No data available", ha="center", va="center", transform=ax.transAxes)
        return ax

    stats["se"] = np.where(stats["n"] > 1, stats["std"] / np.sqrt(stats["n"]), 0.0)
    stats["ci95"] = 1.96 * stats["se"]

    labels = [f"{row.weather}\n(n={int(row.n):,})" for row in stats.itertuples()]
    means = stats["mean"].to_numpy(dtype=float)
    cis = stats["ci95"].to_numpy(dtype=float)
    colors = ["#F59E0B" if str(w) == "Dry" else "#38BDF8" for w in stats["weather"]]

    x = np.arange(len(labels))
    bars = ax.bar(x, means, width=0.45, color=colors, edgecolor="#1E293B", linewidth=0.8)
    ax.errorbar(
        x,
        means,
        yerr=cis,
        fmt="none",
        ecolor="#0F172A",
        elinewidth=1.4,
        capsize=5,
        zorder=4,
    )
    ax.axhline(0.0, color="#64748B", linestyle="--", linewidth=1.0, zorder=1)

    extent = max(float(np.max(np.abs(means) + cis)) if len(means) else 0.05, 0.05)
    pad = extent * 0.25
    ax.set_ylim(-extent - pad, extent + pad)

    for bar, mean_val, ci_val in zip(bars, means, cis):
        anchor = mean_val + ci_val if mean_val >= 0 else mean_val - ci_val
        offset = pad * 0.12 if mean_val >= 0 else -pad * 0.12
        va = "bottom" if mean_val >= 0 else "top"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            anchor + offset,
            f"{mean_val:+.4f}",
            ha="center",
            va=va,
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set(
        xlabel="Weather Condition",
        ylabel=f"Mean {outcome.replace('_', ' ').title()} / Lap",
        title=f"Mean {outcome.replace('_', ' ').title()} (±95% CI) in Wet vs. Dry Laps",
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.figure.tight_layout()
    return ax


def plot_circuit_overtakes(data: pd.DataFrame, ax=None):
    """Plot estimated lap-to-lap position gains by circuit/event."""
    frame = data.copy()
    if "overtakes" not in frame:
        frame = calculate_overtake(frame)

    event_col = "event" if "event" in frame else ("circuit_short_name" if "circuit_short_name" in frame else None)
    if event_col is None:
        raise ValueError("Data must contain an 'event' or 'circuit_short_name' column")

    summary = (
        frame.dropna(subset=[event_col, "overtakes"])
        .groupby(event_col, as_index=False)["overtakes"]
        .sum()
        .sort_values("overtakes", ascending=True)
    )

    if ax is None:
        _, ax = plt.subplots(figsize=(9, max(4, len(summary) * 0.42)))

    if summary.empty:
        ax.set_title("Position gains by event")
        ax.text(0.5, 0.5, "No data available", ha="center", va="center", transform=ax.transAxes)
        return ax

    bars = ax.barh(summary[event_col], summary["overtakes"], color="#e10600", height=0.62)
    max_val = float(summary["overtakes"].max())
    ax.set_xlim(0, max_val * 1.14 if max_val > 0 else 1.0)

    for bar, val in zip(bars, summary["overtakes"]):
        ax.text(
            bar.get_width() + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{val:g}",
            va="center",
            ha="left",
            fontsize=9,
        )

    ax.set(
        xlabel="Cumulative Positive Rank Shifts (Laps)",
        ylabel="Circuit / Event",
        title="Estimated Position Gains by Event",
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.figure.tight_layout()
    return ax