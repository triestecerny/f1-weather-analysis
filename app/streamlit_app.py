import base64
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image

from f1_weather import (
    build_analysis_table,
    calculate_overtake,
    fit_weather_model,
    plot_circuit_overtakes,
    plot_weather_impact,
    weather_comparison,
)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
ASSETS = ROOT / "assets"

# Team palette
TEAM_COLORS = {
    "Red Bull": "#3671C6",
    "Red Bull 2": "#1E41FF",
    "Ferrari": "#E8002D",
    "Ferrari 2": "#FF5A6E",
    "Mercedes": "#27F4D2",
    "Mercedes 2": "#8CFCE8",
    "Aston Martin": "#229971",
    "Aston Martin 2": "#4FD1A5",
    "McLaren": "#FF8000",
    "McLaren 2": "#FFB84D",
    "Alpine": "#FF87BC",
    "Alpine 2": "#2293D1",
    "Williams": "#64C4FF",
    "Williams 2": "#1C7ED6",
    "RB": "#6692FF",
    "RB 2": "#A5B4FC",
    "Sauber": "#52E252",
    "Sauber 2": "#C92D4B",
    "Haas": "#B6BABD",
    "Haas 2": "#E5E7EB",
    "Cadillac": "#D4AF37",
    "Cadillac 2": "#F3E5AB",
    "Audi": "#F50537",
    "Audi 2": "#FF6B81",
}

# Fallback name by permanent/recent race number
DEFAULT_DRIVER_INFO: dict[int, tuple[str, str]] = {
    1: ("Verstappen", "Red Bull"),
    2: ("Sargeant", "Williams 2"),
    3: ("Ricciardo", "RB"),
    4: ("Norris", "McLaren"),
    5: ("Bortoleto", "Sauber"),
    6: ("Hadjar", "RB 2"),
    7: ("Doohan", "Alpine 2"),
    10: ("Gasly", "Alpine"),
    11: ("Perez", "Red Bull 2"),
    12: ("Antonelli", "Mercedes 2"),
    14: ("Alonso", "Aston Martin"),
    16: ("Leclerc", "Ferrari"),
    18: ("Stroll", "Aston Martin 2"),
    20: ("Magnussen", "Haas 2"),
    21: ("De Vries", "RB 2"),
    22: ("Tsunoda", "RB"),
    23: ("Albon", "Williams"),
    24: ("Zhou", "Sauber 2"),
    27: ("Hulkenberg", "Haas"),
    30: ("Lawson", "RB 2"),
    31: ("Ocon", "Alpine 2"),
    38: ("Beganovic", "Ferrari 2"),
    40: ("Iwasa", "RB 2"),
    41: ("Lindblad", "RB 2"),
    43: ("Colapinto", "Williams 2"),
    44: ("Hamilton", "Mercedes"),
    50: ("Bearman", "Haas 2"),
    51: ("Fittipaldi", "Haas 2"),
    55: ("Sainz", "Ferrari 2"),
    61: ("Hirakawa", "McLaren 2"),
    63: ("Russell", "Mercedes 2"),
    77: ("Bottas", "Sauber"),
    81: ("Piastri", "McLaren"),
    87: ("Bearman", "Haas"),
}

# Season-specific overrides for driver moves & number changes (2023–2026)
SEASON_DRIVER_OVERRIDES: dict[tuple[int, int], tuple[str, str]] = {
    # 2023 Alfa Romeo colors
    (2023, 77): ("Bottas", "Sauber 2"),
    (2023, 24): ("Zhou", "Sauber 2"),
    # 2025 driver & team moves
    (2025, 44): ("Hamilton", "Ferrari 2"),
    (2025, 55): ("Sainz", "Williams 2"),
    (2025, 31): ("Ocon", "Haas 2"),
    (2025, 87): ("Bearman", "Haas"),
    (2025, 27): ("Hulkenberg", "Sauber 2"),
    (2025, 5): ("Bortoleto", "Sauber"),
    (2025, 12): ("Antonelli", "Mercedes 2"),
    (2025, 63): ("Russell", "Mercedes"),
    (2025, 30): ("Lawson", "Red Bull 2"),
    (2025, 22): ("Tsunoda", "RB"),
    (2025, 6): ("Hadjar", "RB 2"),
    (2025, 7): ("Doohan", "Alpine 2"),
    (2025, 43): ("Colapinto", "Alpine 2"),
    # 2026 number & team updates
    (2026, 1): ("Norris", "McLaren"),
    (2026, 3): ("Verstappen", "Red Bull"),
    (2026, 6): ("Hadjar", "Red Bull 2"),
    (2026, 44): ("Hamilton", "Ferrari 2"),
    (2026, 55): ("Sainz", "Williams 2"),
    (2026, 31): ("Ocon", "Haas 2"),
    (2026, 87): ("Bearman", "Haas"),
    (2026, 27): ("Hulkenberg", "Audi"),
    (2026, 5): ("Bortoleto", "Audi 2"),
    (2026, 12): ("Antonelli", "Mercedes 2"),
    (2026, 63): ("Russell", "Mercedes"),
    (2026, 11): ("Perez", "Cadillac"),
    (2026, 77): ("Bottas", "Cadillac 2"),
    (2026, 43): ("Colapinto", "Alpine 2"),
    (2026, 30): ("Lawson", "RB"),
    (2026, 41): ("Lindblad", "RB 2"),
}


def resolve_driver(driver_id, season=None) -> tuple[str, str]:
    try:
        num = int(driver_id)
    except (TypeError, ValueError):
        return str(driver_id), "#94a3b8"

    yr = None
    if season is not None and pd.notna(season):
        try:
            yr = int(season)
        except (TypeError, ValueError):
            yr = None

    if yr is not None and (yr, num) in SEASON_DRIVER_OVERRIDES:
        surname, team_key = SEASON_DRIVER_OVERRIDES[(yr, num)]
    elif num in DEFAULT_DRIVER_INFO:
        surname, team_key = DEFAULT_DRIVER_INFO[num]
    else:
        return f"Driver #{num}", "#94a3b8"

    return f"{surname} (#{num})", TEAM_COLORS.get(team_key, "#94a3b8")


def is_animated_gif(path: Path) -> bool:
    try:
        with Image.open(path) as im:
            return im.format == "GIF" and getattr(im, "n_frames", 1) > 1
    except Exception:
        return False


def find_driver_gif(driver_label: str | None) -> Path | None:
    if not driver_label or not ASSETS.exists():
        return None
    slug = driver_label.lower().split(" (#")[0].strip()
    matches = sorted(
        p
        for p in ASSETS.iterdir()
        if p.is_file()
        and p.suffix.lower() == ".gif"
        and slug in p.stem.lower()
        and is_animated_gif(p)
    )
    if matches:
        return matches[0]
    fallback = ASSETS / "winner.gif"
    return fallback if fallback.exists() and is_animated_gif(fallback) else None


def render_gif_html(gif_path: Path, width: int = 260) -> None:
    encoded = base64.b64encode(gif_path.read_bytes()).decode("ascii")
    st.markdown(
        f'<div style="display:flex;justify-content:center;">'
        f'<img src="data:image/gif;base64,{encoded}" width="{width}" style="border-radius:8px;" />'
        f"</div>",
        unsafe_allow_html=True,
    )


@st.cache_data
def load_dataset(processed_dir: Path, raw_dir: Path) -> pd.DataFrame | None:
    gz_path = processed_dir / "race_laps_weather.csv.gz"
    parquet_path = processed_dir / "race_laps_weather.parquet"
    csv_path = processed_dir / "race_laps_weather.csv"

    if gz_path.exists():
        df = pd.read_csv(gz_path)
    elif parquet_path.exists():
        df = pd.read_parquet(parquet_path)
    elif csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        laps_path = raw_dir / "openf1_race_laps.csv"
        weather_path = raw_dir / "openf1_race_weather.csv"
        if not (laps_path.exists() and weather_path.exists()):
            return None
        laps_df = pd.read_csv(laps_path)
        weather_df = pd.read_csv(weather_path)
        df = calculate_overtake(build_analysis_table(laps_df, weather_df))

    if "season" in df.columns:
        df["season"] = pd.to_numeric(df["season"], errors="coerce").astype("Int64")

    if "driver_id" in df.columns:
        if "season" in df.columns:
            pairs = df[["driver_id", "season"]].drop_duplicates()
            resolved = {
                (row["driver_id"], row["season"]): resolve_driver(row["driver_id"], row["season"])
                for _, row in pairs.iterrows()
            }
            df["driver_label"] = [
                resolved[(d, s)][0] for d, s in zip(df["driver_id"], df["season"])
            ]
            df["driver_color"] = [
                resolved[(d, s)][1] for d, s in zip(df["driver_id"], df["season"])
            ]
        else:
            resolved = {d: resolve_driver(d) for d in df["driver_id"].unique()}
            df["driver_label"] = df["driver_id"].map(lambda d: resolved[d][0])
            df["driver_color"] = df["driver_id"].map(lambda d: resolved[d][1])

    return df


st.set_page_config(page_title="F1 and the Weather", page_icon="🏎️", layout="wide")

st.title("🏎️ F1 and the Weather")
st.write(
    "Explore how track weather relates to Formula 1 driver position changes across "
    "seasons, circuits, drivers, and race laps."
)
st.info(
    "Position changes reflect lap-to-lap rank shifts, not confirmed on-track passes. "
    "Pit stops, retirements, and timing gaps also affect driver positions."
)

raw_df = load_dataset(PROCESSED, RAW)
if raw_df is None or raw_df.empty:
    st.warning(
        "No analysis dataset found. Run `download_race_data` and build `data/processed/race_laps_weather.csv.gz` "
        "or place raw OpenF1 CSVs in `data/raw/`."
    )
    st.stop()

event_col = "event" if "event" in raw_df.columns else "circuit_short_name"
has_season = "season" in raw_df.columns and raw_df["season"].notna().any()

# --- Sidebar Filters ---
st.sidebar.header("Filters")
df = raw_df.copy()

if has_season:
    seasons = sorted(int(s) for s in raw_df["season"].dropna().unique())
    selected_seasons = st.sidebar.multiselect("Season", seasons, default=seasons)
    if not selected_seasons:
        st.warning("Select at least one season in the sidebar to view data.")
        st.stop()
    df = df[df["season"].isin(selected_seasons)]
else:
    selected_seasons = []

season_scoped_df = df.copy()

if event_col in season_scoped_df.columns:
    events = sorted(season_scoped_df[event_col].dropna().unique())
    selected_events = st.sidebar.multiselect("Race or circuit", events, default=events)
    if selected_events:
        df = df[df[event_col].isin(selected_events)]
    else:
        df = df.iloc[0:0]
else:
    selected_events = []

if "driver_label" in season_scoped_df.columns:
    driver_options = sorted(season_scoped_df["driver_label"].dropna().unique())
    selected_drivers = st.sidebar.multiselect(
        "Drivers",
        options=driver_options,
        default=driver_options,
    )
    if selected_drivers:
        df = df[df["driver_label"].isin(selected_drivers)]
    else:
        df = df.iloc[0:0]
else:
    selected_drivers = []

weather_filter = "All"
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
if "session_key" in df.columns:
    col3.metric("Races shown", f"{df['session_key'].nunique()}")
elif event_col in df.columns:
    col3.metric("Races shown", f"{df[event_col].nunique()}")
else:
    col3.metric("Races shown", "N/A")
col4.metric("Drivers shown", f"{df['driver_label'].nunique()}" if "driver_label" in df.columns else "N/A")

# --- Organized Tabs ---
tab_driver, tab_overview, tab_model = st.tabs(
    ["Driver & Race Explorer", "Weather & Circuit Overview", "Statistical Model & Data"]
)

with tab_driver:
    st.subheader("Single-Race Driver Position Trace")
    if {event_col, "lap_number", "position", "driver_label"}.issubset(df.columns):
        if has_season:
            race_entries = (
                df[["season", event_col]]
                .dropna()
                .drop_duplicates()
                .sort_values(["season", event_col])
            )
            race_labels = [
                f"{int(row['season'])} — {row[event_col]}" for _, row in race_entries.iterrows()
            ]
            label_to_pair = {
                f"{int(row['season'])} — {row[event_col]}": (int(row["season"]), row[event_col])
                for _, row in race_entries.iterrows()
            }
            default_idx = next(
                (i for i, lbl in enumerate(race_labels) if lbl.endswith("— Monte Carlo")),
                0,
            )
            chosen_label = st.selectbox(
                "Select a season & race to inspect lap-by-lap positions:",
                race_labels,
                index=default_idx,
            )
            chosen_season, chosen_race = label_to_pair[chosen_label]
            full_race_df = raw_df[
                (raw_df["season"] == chosen_season) & (raw_df[event_col] == chosen_race)
            ].copy()
        else:
            race_options = sorted(df[event_col].dropna().unique())
            default_idx = race_options.index("Monte Carlo") if "Monte Carlo" in race_options else 0
            chosen_race = st.selectbox(
                "Select a race to inspect lap-by-lap positions:",
                race_options,
                index=default_idx,
            )
            full_race_df = raw_df[raw_df[event_col] == chosen_race].copy()

        if "rain" in full_race_df.columns:
            if weather_filter == "Dry":
                full_race_df = full_race_df[full_race_df["rain"] == False]
            elif weather_filter == "Wet":
                full_race_df = full_race_df[full_race_df["rain"] == True]

        race_df = full_race_df.copy()
        if selected_drivers:
            race_df = race_df[race_df["driver_label"].isin(selected_drivers)]
        else:
            st.caption("Showing all drivers in this race. Use the sidebar Drivers filter to focus on specific drivers.")

        if race_df.empty or full_race_df.empty:
            st.info("No lap data available for this race with the current filters.")
        else:
            st.caption(
                "Tip: Click any driver in the legend or directly on a race line to highlight them "
                "(double-click to reset)."
            )

            lap_counts = full_race_df.groupby("lap_number")["driver_label"].nunique()
            multi_car_laps = lap_counts[lap_counts >= 2]
            max_lap = (
                int(multi_car_laps.index.max())
                if not multi_car_laps.empty
                else int(full_race_df["lap_number"].max())
            )

            full_race_df = full_race_df[full_race_df["lap_number"] <= max_lap]
            race_df = race_df[race_df["lap_number"] <= max_lap]

            winner_rows = full_race_df[
                (full_race_df["lap_number"] == max_lap) & (full_race_df["position"] == 1)
            ]
            race_winner = winner_rows.iloc[0]["driver_label"] if not winner_rows.empty else None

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
            driver_colors = finish_order["driver_color"].fillna("#94a3b8").tolist()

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
                        scale=alt.Scale(domain=[1, max(2, max_lap + 3)], nice=False),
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
                    + ([alt.Tooltip("season:Q", title="Season")] if "season" in plot_df.columns else [])
                    + ([alt.Tooltip("rain:N", title="Rain")] if "rain" in plot_df.columns else [])
                    + (
                        [alt.Tooltip("track_temperature:Q", title="Track Temp (°C)")]
                        if "track_temperature" in plot_df.columns
                        else []
                    ),
                )
                .add_params(legend_badge, legend_dim, line_badge, line_dim)
            )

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

            winner_gif = find_driver_gif(race_winner)
            if winner_gif is not None:
                _, center_col, _ = st.columns([1, 1.4, 1])
                with center_col:
                    st.markdown(
                        f'<p style="text-align:center;font-weight:600;">🥇 P1 — {race_winner}</p>',
                        unsafe_allow_html=True,
                    )
                    render_gif_html(winner_gif, width=260)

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