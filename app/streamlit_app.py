from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from f1_weather import (
    fit_weather_model,
    plot_circuit_overtakes,
    plot_weather_impact,
    weather_comparison,
)

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

DRIVER_NAMES = {
    1: "Verstappen (#1)",
    2: "Sargeant (#2)",
    4: "Norris (#4)",
    10: "Gasly (#10)",
    11: "Perez (#11)",
    14: "Alonso (#14)",
    16: "Leclerc (#16)",
    18: "Stroll (#18)",
    20: "Magnussen (#20)",
    21: "De Vries (#21)",
    22: "Tsunoda (#22)",
    23: "Albon (#23)",
    24: "Zhou (#24)",
    27: "Hulkenberg (#27)",
    31: "Ocon (#31)",
    44: "Hamilton (#44)",
    55: "Sainz (#55)",
    63: "Russell (#63)",
    77: "Bottas (#77)",
    81: "Piastri (#81)",
}

DRIVER_COLORS = {
    "Verstappen (#1)": "#3671C6",     # Red Bull (royal blue)
    "Perez (#11)": "#1E41FF",         # Red Bull (deeper cobalt)
    "Leclerc (#16)": "#E8002D",       # Ferrari (Rosso Corsa)
    "Sainz (#55)": "#FF5A6E",         # Ferrari (coral-red)
    "Hamilton (#44)": "#27F4D2",      # Mercedes (Petronas teal)
    "Russell (#63)": "#8CFCE8",       # Mercedes (lighter mint)
    "Alonso (#14)": "#229971",        # Aston Martin (racing green)
    "Stroll (#18)": "#4FD1A5",        # Aston Martin (lighter emerald)
    "Norris (#4)": "#FF8000",         # McLaren (papaya orange)
    "Piastri (#81)": "#FFB84D",       # McLaren (warm gold-orange)
    "Gasly (#10)": "#FF87BC",         # Alpine (pink)
    "Ocon (#31)": "#2293D1",          # Alpine (blue)
    "Albon (#23)": "#64C4FF",         # Williams (sky blue)
    "Sargeant (#2)": "#1C7ED6",       # Williams (deeper blue)
    "Tsunoda (#22)": "#6692FF",       # AlphaTauri (periwinkle)
    "De Vries (#21)": "#A5B4FC",      # AlphaTauri (pale slate-blue)
    "Bottas (#77)": "#C92D4B",        # Alfa Romeo (crimson)
    "Zhou (#24)": "#F06595",          # Alfa Romeo (rose)
    "Hulkenberg (#27)": "#B6BABD",    # Haas (silver-gray)
    "Magnussen (#20)": "#E5E7EB",     # Haas (light gray)
}


def format_driver(driver_id) -> str:
    try:
        num = int(driver_id)
        return DRIVER_NAMES.get(num, f"Driver #{num}")
    except (TypeError, ValueError):
        return str(driver_id)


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
raw_df["driver_label"] = raw_df["driver_id"].apply(format_driver)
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

if "driver_id" in df.columns:
    driver_options = sorted(df["driver_label"].dropna().unique())
    selected_drivers = st.sidebar.multiselect(
        "Drivers (leave empty for all)",
        options=driver_options,
        default=[],
    )
    if selected_drivers:
        df = df[df["driver_label"].isin(selected_drivers)]
else:
    selected_drivers = []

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

# --- Empty Selection Guardrail ---
if df.empty:
    st.warning("No lap records match the current filter combination. Adjust your filters in the sidebar.")
    st.stop()

# --- Top Summary Metrics ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Lap records", f"{len(df):,}")
col2.metric("Wet laps", f"{int((df['rain'] == True).sum()):,}" if "rain" in df.columns else "N/A")
col3.metric("Races shown", f"{df[event_col].nunique()}" if event_col in df.columns else "N/A")
col4.metric("Drivers shown", f"{df['driver_id'].nunique()}" if "driver_id" in df.columns else "N/A")

# --- Organized Tabs ---
tab_driver, tab_overview, tab_model = st.tabs(
    ["Driver & Race Explorer", "Weather & Circuit Overview", "Statistical Model & Data"]
)

with tab_driver:
    st.subheader("Single-Race Driver Position Trace")
    if {event_col, "lap_number", "position", "driver_id"}.issubset(df.columns):
        race_options = sorted(df[event_col].dropna().unique())
        default_idx = race_options.index("Monte Carlo") if "Monte Carlo" in race_options else 0
        chosen_race = st.selectbox("Select a race to inspect lap-by-lap positions:", race_options, index=default_idx)

        race_df = raw_df[raw_df[event_col] == chosen_race].copy()
        if selected_drivers:
            race_df = race_df[race_df["driver_label"].isin(selected_drivers)]
        else:
            default_drivers = sorted(race_df["driver_label"].dropna().unique())[:6]
            race_df = race_df[race_df["driver_label"].isin(default_drivers)]
            st.caption("Showing 6 drivers by default. Use the sidebar Drivers filter to pick specific drivers.")

        if race_df.empty:
            st.info("Selected drivers did not participate in this race.")
        else:
            st.caption(
                "Tip: Click any driver in the legend or directly on a race line to highlight them "
                "(double-click to reset)."
            )

            # Official race distance = highest lap completed by at least 2 cars (drops single-car cool-down laps)
            full_race_df = raw_df[raw_df[event_col] == chosen_race]
            lap_counts = full_race_df.groupby("lap_number")["driver_label"].nunique()
            multi_car_laps = lap_counts[lap_counts >= 2]
            max_lap = int(multi_car_laps.index.max()) if not multi_car_laps.empty else int(full_race_df["lap_number"].max())

            full_race_df = full_race_df[full_race_df["lap_number"] <= max_lap]
            race_df = race_df[race_df["lap_number"] <= max_lap]

            winner_rows = full_race_df[
                (full_race_df["lap_number"] == max_lap) & (full_race_df["position"] == 1)
            ]
            race_winner = winner_rows.iloc[0]["driver_label"] if not winner_rows.empty else None

            # Classify each driver's finish: lapped cars finish within 2 laps of max_lap; earlier stops are DNFs
            plot_df = race_df.copy()
            finish_order = (
                plot_df.sort_values("lap_number")
                .groupby("driver_label", as_index=False)
                .last()
            )
            finish_order["is_dnf"] = finish_order["lap_number"] < (max_lap - 2)
            finish_order = finish_order.sort_values(
                by=["is_dnf", "position", "lap_number"],
                ascending=[True, True, False],
            ).reset_index(drop=True)

            def format_legend_entry(row) -> str:
                name = row["driver_label"]
                pos = int(row["position"])
                if row["is_dnf"]:
                    return f"DNF {name}"
                if name == race_winner:
                    return f"P{pos} 🏆 {name}"
                return f"P{pos} {name}"

            finish_order["legend_label"] = finish_order.apply(format_legend_entry, axis=1)
            finish_order["end_badge"] = finish_order.apply(
                lambda r: "DNF" if r["is_dnf"] else f"P{int(r['position'])}",
                axis=1,
            )

            label_map = dict(zip(finish_order["driver_label"], finish_order["legend_label"]))
            plot_df["legend_label"] = plot_df["driver_label"].map(label_map)

            ordered_legend_labels = finish_order["legend_label"].tolist()
            driver_colors = [
                DRIVER_COLORS.get(d, "#94a3b8") for d in finish_order["driver_label"]
            ]

            # Legend selections + direct line-click selection (nearest=True makes clicking lines easy)
            legend_badge = alt.selection_point(fields=["legend_label"], bind="legend", empty=False)
            legend_dim = alt.selection_point(fields=["legend_label"], bind="legend", empty=True)

            line_badge = alt.selection_point(fields=["legend_label"], nearest=True, on="click", empty=False)
            line_dim = alt.selection_point(fields=["legend_label"], nearest=True, on="click", empty=True)

            is_selected_for_badge = legend_badge | line_badge
            is_active_line = legend_dim & line_dim

            base_trace = (
                alt.Chart(plot_df)
                .mark_line(point=alt.OverlayMarkDef(size=24))
                .encode(
                    x=alt.X(
                        "lap_number:Q",
                        title="Lap Number",
                        scale=alt.Scale(domain=[1, max_lap + 3], nice=False),
                    ),
                    y=alt.Y(
                        "position:Q",
                        title="Race Position",
                        scale=alt.Scale(reverse=True, domain=[1, 20], nice=False),
                        axis=alt.Axis(
                            values=list(range(1, 21)),
                            labelOverlap=False,
                            tickMinStep=1,
                            labelFontSize=11,
                        ),
                    ),
                    color=alt.Color(
                        "legend_label:N",
                        title="Driver (Race #) — Ordered by Finish",
                        scale=alt.Scale(domain=ordered_legend_labels, range=driver_colors),
                        legend=alt.Legend(
                            orient="top",
                            columns=3,
                            titleLimit=400,
                            labelLimit=220,
                            symbolSize=90,
                        ),
                    ),
                    opacity=alt.condition(
                        is_active_line,
                        alt.value(1.0),
                        alt.value(0.12),
                    ),
                    strokeWidth=alt.condition(
                        is_active_line,
                        alt.value(3.5),
                        alt.value(1.5),
                    ),
                    tooltip=[
                        alt.Tooltip("legend_label:N", title="Driver"),
                        alt.Tooltip("lap_number:Q", title="Lap"),
                        alt.Tooltip("position:Q", title="Position"),
                    ]
                    + ([alt.Tooltip("rain:N", title="Rain")] if "rain" in plot_df.columns else [])
                    + (
                        [alt.Tooltip("track_temperature:Q", title="Track Temp (°C)")]
                        if "track_temperature" in plot_df.columns
                        else []
                    ),
                )
                .add_params(legend_badge, legend_dim, line_badge, line_dim)
            )

            # Show "P2", "DNF", etc. at the end of a driver's line when clicked (in legend OR on the line)
            badge_layer = (
                alt.Chart(finish_order)
                .mark_text(align="left", dx=8, fontSize=13, fontWeight="bold")
                .encode(
                    x="lap_number:Q",
                    y="position:Q",
                    text="end_badge:N",
                    color=alt.Color(
                        "legend_label:N",
                        scale=alt.Scale(domain=ordered_legend_labels, range=driver_colors),
                        legend=None,
                    ),
                    opacity=alt.condition(
                        is_selected_for_badge,
                        alt.value(1.0),
                        alt.value(0.0),
                    ),
                )
            )

            layers = [base_trace, badge_layer]

            # Trophy on P1's final lap — fades automatically when another driver is selected
            p1_finish = finish_order[
                (~finish_order["is_dnf"]) & (finish_order["position"] == 1)
            ]
            if not p1_finish.empty:
                trophy_layer = (
                    alt.Chart(p1_finish)
                    .mark_text(text="🏆", fontSize=22, dy=-14)
                    .encode(
                        x="lap_number:Q",
                        y="position:Q",
                        opacity=alt.condition(
                            is_active_line,
                            alt.value(1.0),
                            alt.value(0.12),
                        ),
                    )
                )
                layers.append(trophy_layer)

            trace_chart = alt.layer(*layers).properties(height=540)
            st.altair_chart(trace_chart, use_container_width=True)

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