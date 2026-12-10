"""model_ols_simple with interaction terms (distance x HR, HR^2)."""

from models.ols_models import base

MODEL_NAME = "model_interaction"
FEATURES = [
    "distance_km",
    "avg_heart_rate",
    "avg_heart_rate_sq",
    "distance_km_x_avg_heart_rate",
    "Volume",
]


def train() -> None:
    base.train(MODEL_NAME, FEATURES)
