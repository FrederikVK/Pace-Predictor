"""model_tp_metrics with extra weight on races."""

from models.ols_models import base, model_tp_metrics

MODEL_NAME = "model_weight"
FEATURES = model_tp_metrics.FEATURES


def train() -> None:
    base.train(MODEL_NAME, FEATURES, weighted=True)
