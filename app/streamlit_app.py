from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
FIGURES = ROOT / "reports" / "figures"

st.title("F1 and the Weather")
st.write(
    "Is weather associated with how drivers' positions change from lap to lap, "
    "and does that look different at different circuits?"
)
st.warning(
    "Partial data: the OpenF1 download only covers part of the 2023 season "
    "because the API rate-limited some requests. Counts below describe the "
    "races we have, not the whole season."
)
st.caption(
    "Position changes are changes in a driver's rank between recorded laps. "
    "They are not confirmed on-track overtakes, since pit stops, retirements, "
    "and missing timing data can also change someone's position."
)

laps_path = PROCESSED / "race_laps_weather.csv"
if not laps_path.exists():
    st.error(
        "Couldn't find data/processed/race_laps_weather.csv. "
        "Run: uv run python notebooks/01_week4_analysis.py"
    )
    st.stop()

laps = pd.read_csv(laps_path)

