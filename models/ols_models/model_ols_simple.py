"""Simple OLS with basic features (distance, avg heart rate, running volume)."""

from models.ols_models import base

MODEL_NAME = "model_ols_simple"
FEATURES = ["distance_km", "avg_heart_rate", "Volume"]


def train() -> None:
    base.train(MODEL_NAME, FEATURES)
