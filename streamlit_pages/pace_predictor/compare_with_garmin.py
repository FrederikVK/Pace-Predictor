# Third-party Imports
import plotly.graph_objects as go
import polars as pl
import streamlit as st

# Local Imports
from data import config as data_config
from models import config
from utils import converters

RACE_DISTANCES_KM = {
    "5k": 5.0,
    "10k": 10.0,
    "Halfmarathon": 21.0975,
    "Marathon": 42.195,
}


def load_garmin_pred() -> pl.DataFrame:
    """Garmin's predicted race speed (km/h) per day: date + one column per race."""
    cols = {
        "5k": "time_5k_s",
        "10k": "time_10k_s",
        "Halfmarathon": "time_half_s",
        "Marathon": "time_full_s",
    }
    return (
        pl.read_parquet(data_config.GARMIN_PREDICTIONS)
        .sort("date")
        .select(
            "date",
            *[
                (RACE_DISTANCES_KM[k] / pl.col(c) * 3600).alias(k)
                for k, c in cols.items()
            ],
        )
    )


def load_races() -> pl.DataFrame:
    def nearest_race(d: float) -> str:
        return min(RACE_DISTANCES_KM, key=lambda k: abs(RACE_DISTANCES_KM[k] - d))

    return (
        pl.read_parquet(data_config.RACE_RESULTS)
        .filter(pl.col("label") != "exclude")
        .select(
            "date",
            run_type=pl.col("race_distance_km").map_elements(
                nearest_race, return_dtype=pl.String
            ),
            average_km_pr_hour=pl.col("race_distance_km")
            / pl.col("race_time_s")
            * 3600,
            Description=pl.col("note") + " (" + pl.col("label") + ")",
            averageHR=pl.col("avg_hr"),
        )
    )


garmin_pred = load_garmin_pred()
races = load_races()

# Your predefined dictionaries
colors = {"5k": "blue", "10k": "orange", "Halfmarathon": "green", "Marathon": "red"}

distances: dict[str, float | str] = {
    "5k": 5,
    "10k": 10,
    "Halfmarathon": 21.0975,
    "Marathon": 42.195,
}

model_pred = pl.read_parquet(f"{config.MODEL_OUTPUT_DIR}km_pr_hour_pred.parquet")


def pace_plot(model_pred: pl.DataFrame, races: pl.DataFrame, title: str):
    """model_pred: date + one speed (km/h) column per race distance."""
    fig = go.Figure()

    # Prediction lines with detailed hover info
    for col in [c for c in model_pred.columns if c != "date"]:
        hover_texts = []
        for idx, speed in zip(model_pred["date"], model_pred[col], strict=True):
            distance = distances.get(col)

            if distance is not None and speed is not None and speed > 0:
                duration_seconds = (distance / speed) * 3600
                pace = 60 / speed

                duration_str = converters.format_seconds_to_hhmmss(duration_seconds)
                pace_str = converters.pace_to_str(pace)
            else:
                duration_str = "N/A"
                pace_str = "N/A"
                distance = "N/A"

            text = (
                f"Date: {idx.strftime('%Y-%m-%d')}<br>"  # type: ignore
                f"Distance: {distance} km<br>"
                f"Duration: {duration_str}<br>"
                f"Pace: {pace_str}<br>"
                f"Speed: {speed:.2f} km/h"
                if speed is not None
                else "Speed: N/A"
            )
            hover_texts.append(text)

        fig.add_trace(
            go.Scatter(
                x=model_pred["date"],
                y=model_pred[col],
                mode="lines+markers",
                name=col,
                line=dict(color=colors[col]),
                marker=dict(size=6),
                hoverinfo="text",
                text=hover_texts,
            )
        )

    # Race points with Description in hover
    for run_type in races["run_type"].unique(maintain_order=True):
        filtered = races.filter(pl.col("run_type") == run_type)

        hover_texts = []
        for row in filtered.iter_rows(named=True):
            idx = row["date"]
            speed = row["average_km_pr_hour"]
            hr = row["averageHR"]
            distance = distances.get(run_type)

            if distance is not None and speed > 0:
                duration_seconds = (distance / speed) * 3600
                pace = 60 / speed

                duration_str = converters.format_seconds_to_hhmmss(duration_seconds)
                pace_str = converters.pace_to_str(pace)
            else:
                duration_str = "N/A"
                pace_str = "N/A"
                distance = "N/A"

            description = row["Description"] or ""

            text = (
                f"Date: {idx.strftime('%Y-%m-%d')}<br>"
                f"Distance: {distance} km<br>"
                f"Duration: {duration_str}<br>"
                f"Pace: {pace_str}<br>"
                f"Speed: {speed:.2f} km/h<br>"
                f"HR: {hr} <br>"
                f"Description: {description}"
            )
            hover_texts.append(text)

        fig.add_trace(
            go.Scatter(
                x=filtered["date"],
                y=filtered["average_km_pr_hour"],
                mode="markers",
                name=f"Race points: {run_type}",
                marker=dict(color=colors[run_type], size=10, symbol="circle-open"),
                hoverinfo="text",
                text=hover_texts,
                showlegend=True,
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="km/t",
        legend_title="Run Type",
        hovermode="closest",
        yaxis=dict(range=[10, 18]),
    )
    return fig


model_name = st.radio("Choose model", config.MODEL_NAMES, index=3)

fig1 = pace_plot(
    model_pred=model_pred.filter(pl.col("model") == model_name).drop("model"),
    races=races,
    title="Own Pace Predictor",
)
fig2 = pace_plot(
    model_pred=garmin_pred.slice(1), races=races, title="Garmin Pace Predictor"
)
st.plotly_chart(fig1, use_container_width=True)
st.plotly_chart(fig2, use_container_width=True)
