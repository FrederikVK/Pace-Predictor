"""model_interaction with training-load metrics (CTL, FORM, EF trend)."""

from models.ols_models import base

MODEL_NAME = "model_tp_metrics"
FEATURES = [
    "distance_km",
    "avg_heart_rate",
    "avg_heart_rate_sq",
    "distance_km_x_avg_heart_rate",
    "Volume",
    "CTL",
    "FORM",
    "EF_tl",
]


def train() -> None:
    base.train(MODEL_NAME, FEATURES)
