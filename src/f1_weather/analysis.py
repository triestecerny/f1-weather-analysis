"""Statistical models for exploratory wet/dry race comparisons."""

from __future__ import annotations

import pandas as pd
import statsmodels.formula.api as smf


def fit_weather_model(data: pd.DataFrame, outcome="positions_gained"):
    """Fit an exploratory OLS model with race fixed effects when available.

    The rain coefficient is an association, not a causal effect. Lap-level
    records are not independent, so use results as exploratory evidence.
    """
    frame = data.copy()
    if outcome not in frame:
        raise ValueError(f"Outcome '{outcome}' is not present")
    if "rain" not in frame:
        raise ValueError("Data must contain a rain column")
    frame["rain"] = frame["rain"].astype("boolean").astype(float)
    frame = frame.dropna(subset=[outcome, "rain"])
    formula = f"{outcome} ~ rain"
    if "event" in frame and frame["event"].nunique() > 1:
        formula += " + C(event)"
    return smf.ols(formula, data=frame).fit(cov_type="HC3")
