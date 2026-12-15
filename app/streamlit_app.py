from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from f1_weather import (
    fit_weather_model,
    plot_circuit_overtakes,
    plot_weather_impact,
    race_position_summary,
    weather_comparison,
)

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

st.set_page_config(page_title="F1 and the Weather", page_icon="🏎️", layout="wide")

st.title("🏎️ F1 and the Weather")
st.write(
    "Explore how track weather relates to Formula 1 driver position changes across "
    "circuits, drivers, and race laps."
)
st.info(
    "Position changes reflect lap-to-lap rank shifts, not confirmed on-track passes. "
    "Pit stops, retirements, and timing gaps also affect driver positions."
)

data_file = PROCESSED / "race_laps_weather.csv"
if not data_file.exists():
    st.warning(
        "Processed dataset not found. Run `uv run python notebooks/01_week4_analysis.py` "
        "after downloading OpenF1 data."
    )
    st.stop()

raw_df = pd.read_csv(data_file)
event_col = "event" if "event" in raw_df.columns else "circuit_short_name"

# --- Sidebar Filters ---
st.sidebar.header("Filters")
df = raw_df.copy()

if "season" in df.columns:
    seasons = sorted(df["season"].dropna().unique())
    selected_seasons = st.sidebar.multiselect("Season", seasons, default=seasons)
    df = df[df["season"].isin(selected_seasons)]

if event_col in df.columns:
    events = sorted(df[event_col].dropna().unique())
    selected_events = st.sidebar.multiselect("Race or circuit", events, default=events)
    df = df[df[event_col].isin(selected_events)]

if "driver_number" in df.columns:
    drivers = sorted(df["driver_number"].dropna().astype(int).unique())
    selected_drivers = st.sidebar.multiselect(
        "Driver number (leave empty for all)",
        options=drivers,
        default=[],
    )
    if selected_drivers:
        df = df[df["driver_number"].isin(selected_drivers)]

if "rain" in df.columns:
    weather_filter = st.sidebar.selectbox("Weather condition", ["All", "Dry", "Wet"])
    if weather_filter == "Dry":
        df = df[df["rain"] == False]
    elif weather_filter == "Wet":
        df = df[df["rain"] == True]

st.sidebar.divider()
st.sidebar.subheader("Package Modules")
st.sidebar.markdown(
    """
    - `acquisition.py` & `open_meteo.py`: API data collection
    - `cleaning.py` & `pipeline.py`: timestamp alignment
    - `metrics.py`: position changes & summaries
    - `analysis.py`: OLS association model
    - `plotting.py`: weather & circuit figures
    """
)

#Empty Selection Guardrail
if df.empty:
    st.warning("No lap records match the current filter combination. Adjust your filters in the sidebar.")
    st.stop()

#Top Summary Metrics
col1, col2, col3, col4 = st.columns(4)
col1.metric("Lap records", f"{len(df):,}")
col2.metric("Wet laps", f"{int((df['rain'] == True).sum()):,}" if "rain" in df.columns else "N/A")
col3.metric("Races shown", f"{df[event_col].nunique()}" if event_col in df.columns else "N/A")
col4.metric("Drivers shown", f"{df['driver_number'].nunique()}" if "driver_number" in df.columns else "N/A")

# Organized Tabs
tab_driver, tab_overview, tab_model = st.tabs(
    ["Driver & Race Explorer", "Weather & Circuit Overview", "Statistical Model & Data"]
)

with tab_driver:
    st.subheader("Single-Race Driver Position Trace")
    if {event_col, "lap_number", "position", "driver_number"}.issubset(df.columns):
        race_options = sorted(df[event_col].dropna().unique())
        default_idx = race_options.index("Monte Carlo") if "Monte Carlo" in race_options else 0
        chosen_race = st.selectbox("Select a race to inspect lap-by-lap positions:", race_options, index=default_idx)

        race_df = raw_df[raw_df[event_col] == chosen_race].copy()
        if selected_drivers:
            race_df = race_df[race_df["driver_number"].isin(selected_drivers)]
        else:
            top_drivers = sorted(race_df["driver_number"].dropna().astype(int).unique())[:6]
            race_df = race_df[race_df["driver_number"].isin(top_drivers)]
            st.caption("Showing 6 drivers by default. Use the sidebar Driver filter to pick specific drivers.")

        if race_df.empty:
            st.info("Selected drivers did not participate in this race.")
        else:
            race_df["driver_str"] = race_df["driver_number"].astype(int).astype(str)
            tooltip_cols = ["driver_str", "lap_number", "position"]
            if "rain" in race_df.columns:
                tooltip_cols.append("rain")
            if "track_temperature" in race_df.columns:
                tooltip_cols.append("track_temperature")

            trace_chart = (
                alt.Chart(race_df)
                .mark_line(point=True)
                .encode(
                    x=alt.X("lap_number:Q", title="Lap Number"),
                    y=alt.Y("position:Q", title="Race Position", scale=alt.Scale(reverse=True, domain=[1, 20])),
                    color=alt.Color("driver_str:N", title="Driver #"),
                    tooltip=tooltip_cols,
                )
                .properties(height=380)
                .interactive()
            )
            st.altair_chart(trace_chart, use_container_width=True)

    st.subheader("Filtered Driver Race Summaries")
    if {"driver_number", "positions_gained"}.issubset(df.columns):
        st.dataframe(race_position_summary(df), use_container_width=True)

with tab_overview:
    col_left, col_right = st.columns(2)
    with col_left:
        if {"rain", "positions_gained"}.issubset(df.columns):
            st.subheader("Position changes by weather")
            st.pyplot(plot_weather_impact(df).figure, clear_figure=True)

    with col_right:
        if event_col in df.columns and "overtakes" in df.columns:
            st.subheader("Position changes by race")
            st.pyplot(plot_circuit_overtakes(df).figure, clear_figure=True)

    st.subheader("Wet vs. dry summary")
    if {"rain", "positions_gained"}.issubset(df.columns):
        st.dataframe(weather_comparison(df), use_container_width=True)

with tab_model:
    st.subheader("Exploratory OLS Weather Model")
    if {"rain", "positions_gained"}.issubset(df.columns):
        st.write(
            "Estimates the linear association between recorded rain and lap-level position "
            "changes across events (exploratory association, not causal)."
        )
        try:
            model = fit_weather_model(df)
            st.code(model.summary().as_text())
        except Exception as error:
            st.warning(f"Could not fit model on current subset: {error}")

    st.subheader("Filtered lap-level records (first 500 rows)")
    st.dataframe(df.head(500), use_container_width=True)