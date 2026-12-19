import polars as pl

from models import config


def get_data_from_experiment(experiment_name):
    experiment = config.mlflow_client.get_experiment_by_name(experiment_name)

    # Get all runs from experiment
    runs = config.mlflow_client.search_runs(
        experiment_ids=[experiment.experiment_id],  # type: ignore
        order_by=["start_time DESC"],
    )

    # Extract model metrics and parameters (params are stored as strings)
    df = (
        pl.DataFrame(
            [run.data.params | run.data.metrics for run in runs],
            infer_schema_length=None,
        )
        .with_columns(pl.all().cast(pl.Float64))
        .with_columns(pl.col("label_id").cast(pl.Int64))
        .sort("label_id")
    )
    assert df["label_id"].is_unique().all(), "Multiple runs with same label_id"

    # Pace predictions are logged as "<distance>.<date>": one row per date,
    # one column per distance (mean if a date was logged twice)
    pace_cols = [col for col in df.columns if "." in col]
    km_pr_hour_pred = (
        df.select(pace_cols)
        .unpivot(variable_name="key", value_name="pace")
        .drop_nulls("pace")
        .group_by("key", maintain_order=True)
        .first()
        .with_columns(
            pl.col("key")
            .str.split_exact(".", 1)
            .struct.rename_fields(["distance", "date"])
        )
        .unnest("key")
        .with_columns(pl.col("date").str.to_date())
        .group_by("date", "distance")
        .agg(pl.col("pace").mean())
        .pivot("distance", index="date", values="pace")
        .sort("date")
    )

    coef = df.drop(pace_cols)
    return coef, km_pr_hour_pred


def main():
    res = []
    for model_name in config.MODEL_NAMES:
        coef, km_pr_hour_pred = get_data_from_experiment(experiment_name=model_name)
        coef.write_parquet(f"{config.MODEL_OUTPUT_DIR}{model_name}_coef.parquet")
        res.append(km_pr_hour_pred.with_columns(model=pl.lit(model_name)))
    (
        pl.concat(res, how="diagonal")
        .rename({"halfmarathon": "Halfmarathon", "marathon": "Marathon"})
        .select("date", "10k", "5k", "Halfmarathon", "Marathon", "model")
        .write_parquet(f"{config.MODEL_OUTPUT_DIR}km_pr_hour_pred.parquet")
    )
