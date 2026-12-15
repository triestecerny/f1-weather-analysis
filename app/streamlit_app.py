import streamlit as st
import pandas as pd
from pathlib import Path

from f1_weather import (
    calculate_overtake,
    fit_weather_model,
    plot_circuit_overtakes,
    plot_weather_impact,
    race_position_summary,
    weather_comparison,
)

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"

st.set_page_config(page_title="F1 and the Weather", page_icon="🏎️", layout="wide")

st.title("🏎️ F1 and the Weather")
st.write(
    "Explore how weather conditions relate to Formula 1 driver position changes "
    "and compare patterns across races and circuits."
)

st.sidebar.header("Project")
st.sidebar.write(
    "This app uses the `f1_weather` Python package to clean data, calculate "
    "position changes, summarize results, fit an exploratory weather model, "
    "and create plots."
)

st.info(
    "Position changes are not confirmed on-track overtakes. Pit stops, retirements, "
    "and missing observations can also change a driver's position."
)

data_file = PROCESSED / "race_laps_weather.csv"

if not data_file.exists():
    st.warning(
        "The processed analysis file is not available yet. Run "
        "`uv run python notebooks/01_week4_analysis.py` after downloading the OpenF1 data."
    )
    st.stop()

df = pd.read_csv(data_file)

if "season" in df.columns:
    seasons = sorted(df["season"].dropna().unique())
    selected_seasons = st.sidebar.multiselect(
        "Season",
        options=seasons,
        default=seasons,
    )
    df = df[df["season"].isin(selected_seasons)]

event_column = "event" if "event" in df.columns else "circuit_short_name"

if event_column in df.columns:
    events = sorted(df[event_column].dropna().unique())
    selected_events = st.sidebar.multiselect(
        "Race or circuit",
        options=events,
        default=events,
    )
    df = df[df[event_column].isin(selected_events)]

if "rain" in df.columns:
    weather_filter = st.sidebar.selectbox(
        "Weather",
        options=["All", "Dry", "Wet"],
    )

    if weather_filter == "Dry":
        df = df[df["rain"] == False]
    elif weather_filter == "Wet":
        df = df[df["rain"] == True]

col1, col2, col3 = st.columns(3)

col1.metric("Lap records shown", f"{len(df):,}")

if "rain" in df.columns:
    col2.metric("Wet lap records", f"{int((df['rain'] == True).sum()):,}")
    col3.metric("Races shown", f"{df[event_column].nunique() if event_column in df else 'N/A'}")
else:
    col2.metric("Wet lap records", "Unavailable")
    col3.metric("Races shown", f"{df[event_column].nunique() if event_column in df else 'N/A'}")

st.subheader("Lap-level data")
st.dataframe(df.head(500), width="stretch")

if {"rain", "positions_gained"}.issubset(df.columns):
    st.subheader("Position changes by weather")
    st.pyplot(plot_weather_impact(df).figure, clear_figure=True)

if event_column in df.columns and "overtakes" in df.columns:
    st.subheader("Position changes by race")
    st.pyplot(plot_circuit_overtakes(df).figure, clear_figure=True)


st.subheader("Driver race summaries")
summary_file = PROCESSED / "driver_race_summary.csv"

if summary_file.exists():
    summary = pd.read_csv(summary_file)
    st.dataframe(summary, width="stretch")
else:
    st.caption("Driver race summary is not available yet.")

st.subheader("Wet and dry summary")
if {"rain", "positions_gained"}.issubset(df.columns):
    st.dataframe(weather_comparison(df), width="stretch")

st.subheader("Exploratory weather model")
if {"rain", "positions_gained"}.issubset(df.columns):
    try:
        model = fit_weather_model(df)
        st.write(
            "The model describes an association between recorded rain and "
            "lap-to-lap position changes. It does not establish that rain caused "
            "the changes."
        )
        st.code(model.summary().as_text())
    except Exception as error:
        st.warning(f"The model could not be fit to the selected data: {error}")

st.sidebar.divider()
st.sidebar.subheader("Python package")
st.sidebar.write(
    "The `f1_weather` package includes modules for data acquisition, cleaning, "
    "lap position metrics, weather comparisons, statistical analysis, and plots."
)
st.sidebar.markdown(
    """
    - `acquisition.py`: downloads OpenF1 race, lap, position, and weather data
    - `open_meteo.py`: downloads historical weather for race dates and circuits
    - `cleaning.py`: standardizes columns and data types
    - `pipeline.py`: joins lap and weather records by session and time
    - `metrics.py`: calculates and summarizes position changes
    - `analysis.py`: fits an exploratory weather model
    - `plotting.py`: creates weather and race plots
    """
)