"""Shared code for the OLS pace models; each model module only sets its features.

A model predicts average speed (km/h) of a run from its distance, heart rate and
training-load features. For each month-end cut-off it is fitted on all runs
before that cut-off, then used to predict race paces at race-like heart rates.
"""

import polars as pl
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from models import config
from models.utils import helpers
from models.utils.pipelines import NextStepPredictor, Trainer

WEIGHT_COL = "weight"
RACE_WEIGHT = 20


class FeatureComputer(BaseEstimator, TransformerMixin):
    """Adds derived features and returns `features` (in that order) + ids."""

    def __init__(self, features: list[str], weight_col: str | None = None):
        self.features = features
        self.weight_col = weight_col

    def fit(self, X, y=None):
        self.is_fitted_ = True
        return self

    def transform(self, df: pl.DataFrame, drop_burn_in: bool = True) -> pl.DataFrame:
        check_is_fitted(self, "is_fitted_")
        # CTL, ATL, FORM, Volume and EF_tl come precomputed from the data pipeline
        # (curated/run_metrics), as known on the morning of each run.
        if drop_burn_in:
            # runs in the first 90 days have incomplete training-load history
            df = df.filter(~pl.col("burn_in"))
        df = df.with_columns(
            avg_heart_rate_sq=pl.col("avg_heart_rate") ** 2,
            distance_km_x_avg_heart_rate=pl.col("distance_km")
            * pl.col("avg_heart_rate"),
        )
        extra = ["activity_id"] + ([self.weight_col] if self.weight_col else [])
        return df.select(self.features + extra)


class PacePredictorPipeline:
    def __init__(
        self, df: pl.DataFrame, feature_names: list[str], weight_col=None
    ) -> None:
        self.df = helpers.add_label_id_to_df(df)
        self.max_label_id = self.df["label_id"].max()
        self.month_end_runs = helpers.find_month_end_label_ids(
            self.df.filter("include"), start=helpers.first_cutoff(self.df)
        )
        self.label_ids = list(self.month_end_runs.keys())
        self.label_id = None
        self.feature_names = feature_names
        self.weight_col = weight_col

    def init_pipeline(self, label_id: int) -> NextStepPredictor:
        self.label_id = label_id
        self.next_step_pred_pipeline = NextStepPredictor(
            feature_pipeline=Pipeline(
                steps=[
                    (
                        "feature_computer",
                        FeatureComputer(self.feature_names, self.weight_col),
                    )
                ]
            ),
            model=LinearRegression(),
            label_id=label_id,
            feature_names=self.feature_names,
            weight_col=self.weight_col,
        )
        return self.next_step_pred_pipeline

    def prep_input(
        self, distance_km: float, mode: str, avg_heart_rate: float | None = None
    ) -> pl.DataFrame:
        """One row of features for a hypothetical race at the current cut-off."""
        features = self.next_step_pred_pipeline.feature_pipeline.transform(
            self.df.filter(pl.col("label_id") <= self.label_id)
        )
        if avg_heart_rate is None:
            avg_heart_rate = helpers.infer_optimal_avg_heart_rate(
                features=features, distance_km=distance_km
            )
        hr = avg_heart_rate
        infer = {
            "Volume": lambda: helpers.infer_Volume(features),
            "CTL": lambda: helpers.infer_CTL(features),
            "FORM": lambda: helpers.infer_FORM(features, mode=mode),
            "EF_tl": lambda: helpers.infer_EF_tl(features),
        }
        values = {
            "avg_heart_rate": avg_heart_rate,
            "distance_km": distance_km,
            "avg_heart_rate_sq": None if hr is None else hr**2,
            "distance_km_x_avg_heart_rate": None if hr is None else distance_km * hr,
        }

        def value(name):
            v = values[name] if name in values else infer[name]()
            return None if v is None else float(v)  # None: couldn't be inferred

        row = {name: [value(name)] for name in self.feature_names}
        return pl.DataFrame(row, schema=dict.fromkeys(self.feature_names, pl.Float64))

    def predict(
        self, distance_km: float, mode: str, avg_heart_rate: float | None = None
    ) -> float:
        X = self.prep_input(
            distance_km=distance_km, mode=mode, avg_heart_rate=avg_heart_rate
        )
        return helpers.convert_pred_to_float(
            self.next_step_pred_pipeline.model.predict(X.to_numpy())
        )


def prep_data() -> pl.DataFrame:
    from data import config as data_config

    hr = pl.col("avg_heart_rate")
    return (
        pl.read_parquet(data_config.RUN_METRICS)
        # warm-ups, cool-downs and recovery jogs aren't efforts at their own HR
        .filter(pl.col("role") == "main")
        .filter(hr.is_not_null() & hr.is_not_nan())
        .with_columns(include=pl.lit(True))
        .sort("timestamp")
    )


def weight_races(df: pl.DataFrame) -> pl.DataFrame:
    from data import config as data_config

    races = pl.read_parquet(data_config.RACE_RESULTS)["activity_id"]
    return df.with_columns(
        pl.when(pl.col("activity_id").is_in(races.to_list()))
        .then(RACE_WEIGHT)
        .otherwise(1)
        .cast(pl.Float64)
        .alias(WEIGHT_COL)
    )


def train(model_name: str, features: list[str], weighted: bool = False) -> None:
    config.logger.info(f"***Training {model_name}...***")
    df = prep_data()
    if weighted:
        df = weight_races(df)
    pipeline = PacePredictorPipeline(
        df, feature_names=features, weight_col=WEIGHT_COL if weighted else None
    )
    # smoke test on the last cut-off
    pipeline.init_pipeline(label_id=pipeline.label_ids[-1])
    pipeline.next_step_pred_pipeline.fit(pipeline.df)
    for mode in ("optimal", "current"):
        config.logger.debug(
            pipeline.predict(distance_km=42.195, avg_heart_rate=150, mode=mode)
        )
    Trainer(model_name=model_name, pace_predictor_pipeline=pipeline).train(pipeline.df)
