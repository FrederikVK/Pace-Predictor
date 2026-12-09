# Base Imports
import pandas as pd

# Third-party Imports
import plotly.graph_objects as go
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


def load_garmin_pred() -> pd.DataFrame:
    """Garmin's predicted race speed (km/h) per day."""
    g = pd.read_parquet(data_config.GARMIN_PREDICTIONS).set_index("date")
    g.index = pd.to_datetime(g.index)
    cols = {
        "5k": "time_5k_s",
        "10k": "time_10k_s",
        "Halfmarathon": "time_half_s",
        "Marathon": "time_full_s",
    }
    return pd.DataFrame(
        {k: RACE_DISTANCES_KM[k] / g[c] * 3600 for k, c in cols.items()}
    )


def load_races() -> pd.DataFrame:
    r = pd.read_parquet(data_config.RACE_RESULTS).query("label != 'exclude'").copy()
    r.index = pd.to_datetime(r["date"])
    r["run_type"] = r["race_distance_km"].map(
        lambda d: min(RACE_DISTANCES_KM, key=lambda k: abs(RACE_DISTANCES_KM[k] - d))
    )
    r["average_km_pr_hour"] = r["race_distance_km"] / r["race_time_s"] * 3600
    r["Description"] = r["note"] + " (" + r["label"] + ")"
    r["averageHR"] = r["avg_hr"]
    return r[["run_type", "average_km_pr_hour", "Description", "averageHR"]]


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

model_pred = pd.read_parquet(f"{config.MODEL_OUTPUT_DIR}km_pr_hour_pred.parquet")


def pace_plot(model_pred, races, title):
    fig = go.Figure()

    # Garmin lines with detailed hover info
    for col in model_pred.columns:
        hover_texts = []
        for idx, speed in model_pred[col].items():
            distance = distances.get(col)

            if distance is not None and speed > 0:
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
            )
            hover_texts.append(text)

        fig.add_trace(
            go.Scatter(
                x=model_pred.index,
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
    for run_type in races["run_type"].unique():
        filtered = races[races["run_type"] == run_type]

        hover_texts = []
        for idx, row in filtered.iterrows():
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

            description = row.get("Description", "")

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
                x=filtered.index,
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
    model_pred=model_pred.query("model == @model_name").drop(columns=["model"]),
    races=races,
    title="Own Pace Predictor",
)
fig2 = pace_plot(
    model_pred=garmin_pred.iloc[1:], races=races, title="Garmin Pace Predictor"
)
st.plotly_chart(fig1, use_container_width=True)
st.plotly_chart(fig2, use_container_width=True)
