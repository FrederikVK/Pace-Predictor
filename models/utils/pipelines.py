import mlflow
import numpy as np
import polars as pl
from mlflow.models.signature import infer_signature
from sklearn.base import BaseEstimator, RegressorMixin
from tqdm import tqdm

from models import config
from models.utils import helpers
from utils import log_utils


class NextStepPredictor(BaseEstimator, RegressorMixin):
    """
    Next step prediction for a given model: fit on all runs before the current
    label_id, then predict from the current optimal race features.

    Features are passed to the model as arrays in `feature_names` order
    (scikit-learn doesn't check column names of a Polars frame).
    """

    def __init__(
        self,
        feature_pipeline,
        model,
        label_id,
        feature_names,
        label_id_col="label_id",
        target_col="avg_speed_km_pr_hour",
        weight_col=None,
    ):
        self.feature_pipeline = feature_pipeline
        self.model = model
        self.label_id = label_id
        self.feature_names = feature_names
        self.label_id_col = label_id_col
        self.target_col = target_col
        self.weight_col = weight_col

    def _X(self, features: pl.DataFrame) -> np.ndarray:
        return features.select(self.feature_names).to_numpy()

    def fit(self, df: pl.DataFrame):
        train = self.feature_pipeline.fit_transform(
            df.filter(pl.col(self.label_id_col) < self.label_id)
        ).join(
            df.filter("include").select("activity_id", self.target_col),
            on="activity_id",
            how="inner",
            maintain_order="left",
        )
        weights = train[self.weight_col].to_numpy() if self.weight_col else None
        self.model.fit(
            self._X(train), train[self.target_col].to_numpy(), sample_weight=weights
        )
        return self

    def predict(self, df: pl.DataFrame) -> float:
        """Next step prediction from the features of the last run up to label_id."""
        test = self.feature_pipeline.transform(
            df.filter(pl.col(self.label_id_col) <= self.label_id)
        ).tail(1)
        return helpers.convert_pred_to_float(self.model.predict(self._X(test)))

    def predict_in_sample(self, df: pl.DataFrame) -> pl.DataFrame:
        """Fitted values per run: timestamp, y_pred."""
        X = self.feature_pipeline.transform(df).join(
            df.select("activity_id", "timestamp"),
            on="activity_id",
            how="left",
            maintain_order="left",
        )
        return X.select("timestamp").with_columns(
            y_pred=pl.Series(self.model.predict(self._X(X)))
        )


class Trainer:
    def __init__(
        self,
        model_name: str,
        pace_predictor_pipeline,
    ):
        self.model_name = model_name
        self.pace_predictor_pipeline = pace_predictor_pipeline
        self.label_ids = pace_predictor_pipeline.label_ids
        self.month_end_runs = pace_predictor_pipeline.month_end_runs

    def train(self, df: pl.DataFrame):
        mlflow.set_experiment(self.model_name)

        tqdm_logger = log_utils.TqdmLogger(config.logger)
        for label_id in tqdm(self.label_ids, file=tqdm_logger):
            with mlflow.start_run(run_name=f"label_{label_id}") as run:  # noqa
                # pipeline
                self.pace_predictor_pipeline.init_pipeline(label_id)
                self.pace_predictor_pipeline.next_step_pred_pipeline.fit(df)
                model = self.pace_predictor_pipeline.next_step_pred_pipeline.model

                # Log metadata
                mlflow.log_param("label_id", label_id)

                # Log coefficients
                try:
                    mlflow.log_param("intercept", model.intercept_)
                    for name, coef in zip(
                        self.pace_predictor_pipeline.feature_names,
                        model.coef_,
                        strict=True,
                    ):
                        mlflow.log_param(f"coef_{name}", coef)
                except Exception:
                    pass

                # Pace predictions
                if label_id in self.month_end_runs:
                    suffix = str(self.month_end_runs[label_id])

                    pace_pred = {
                        f"5k.{suffix}": model.predict(
                            self.pace_predictor_pipeline.prep_input(
                                distance_km=5.0,
                                avg_heart_rate=config.MAX_AVG_HR_5K,
                                mode="optimal",
                            )
                        ),
                        f"10k.{suffix}": model.predict(
                            self.pace_predictor_pipeline.prep_input(
                                distance_km=10.0,
                                avg_heart_rate=config.MAX_AVG_HR_10K,
                                mode="optimal",
                            )
                        ),
                        f"halfmarathon.{suffix}": model.predict(
                            self.pace_predictor_pipeline.prep_input(
                                distance_km=21.097,
                                avg_heart_rate=config.MAX_AVG_HR_HALFMARATHON,
                                mode="optimal",
                            )
                        ),
                        f"marathon.{suffix}": model.predict(
                            self.pace_predictor_pipeline.prep_input(
                                distance_km=42.195,
                                avg_heart_rate=config.MAX_AVG_HR_MARATHON,
                                mode="optimal",
                            )
                        ),
                    }

                    mlflow.log_metrics(pace_pred)  # type: ignore

                # If last model
                if label_id == self.label_ids[-1]:
                    # fitted values - in sample
                    df_sub = df.filter("include")
                    y_pred = self.pace_predictor_pipeline.next_step_pred_pipeline.predict_in_sample(
                        df_sub
                    )
                    file_path = f"{config.MODEL_OUTPUT_DIR}{self.model_name}_fitted_values.parquet"
                    y_pred.join(
                        df_sub.select(
                            "timestamp", y_test=pl.col("avg_speed_km_pr_hour")
                        ),
                        on="timestamp",
                        how="inner",
                    ).drop_nulls().sort("timestamp").write_parquet(file_path)

                    # Log and register pipeline, with current model
                    input_example = self.pace_predictor_pipeline.prep_input(
                        distance_km=5.0, avg_heart_rate=168, mode="optimal"
                    )
                    # MLflow can't infer a schema from a Polars frame
                    signature = infer_signature(
                        {c: input_example[c].to_numpy() for c in input_example.columns},
                        model.predict(input_example.to_numpy()),
                    )
                    mlflow.sklearn.log_model(  # type: ignore
                        self.pace_predictor_pipeline,
                        name=self.model_name,
                        registered_model_name=self.model_name,
                        signature=signature,
                    )
