"""Monitoring of energy-consumption predictions."""

from datetime import datetime, timezone

import numpy as np
import pandas as pd
from pyspark.sql import SparkSession


PREDICTIONS_TABLE = "mlops_dev.energy_forecast.predictions"

ACTUALS_TABLE = "mlops_dev.energy_forecast.actual_consumption"

MONITORING_TABLE = "mlops_dev.energy_forecast.model_monitoring"


def calculate_monitoring_metrics(
    data: pd.DataFrame,
) -> dict[str, float | int]:
    """Calculate prediction-quality metrics.

    The error follows the convention:

        error = predicted - observed

    Positive bias means overprediction.
    Negative bias means underprediction.
    """

    required_columns = {
        "predicted_consumption_kwh",
        "consumption_kwh",
    }

    missing_columns = required_columns - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if data.empty:
        raise ValueError(
            "Cannot calculate monitoring metrics on an empty dataset"
        )

    if data[list(required_columns)].isna().any().any():
        raise ValueError(
            "Monitoring data contains missing values"
        )

    data = data.copy()

    data["predicted_consumption_kwh"] = data[
        "predicted_consumption_kwh"
    ].astype(float)

    data["consumption_kwh"] = data[
        "consumption_kwh"
    ].astype(float)

    errors = (
        data["predicted_consumption_kwh"]
        - data["consumption_kwh"]
    )

    bias = float(errors.mean())

    mae = float(errors.abs().mean())

    rmse = float(
        np.sqrt(
            np.mean(
                np.square(errors)
            )
        )
    )

    return {
        "number_of_predictions": int(len(data)),
        "bias": bias,
        "mae": mae,
        "rmse": rmse,
    }


def main() -> None:
    """Monitor the most recent prediction run."""

    spark = SparkSession.builder.getOrCreate()

    print(f"Reading predictions from: {PREDICTIONS_TABLE}")
    print(f"Reading observations from: {ACTUALS_TABLE}")

    latest_prediction_run = spark.sql(
        f"""
        SELECT
            prediction_run_id,
            model_name,
            model_alias,
            model_version,
            MAX(prediction_timestamp) AS prediction_timestamp
        FROM {PREDICTIONS_TABLE}
        GROUP BY
            prediction_run_id,
            model_name,
            model_alias,
            model_version
        ORDER BY prediction_timestamp DESC
        LIMIT 1
        """
    ).first()

    if latest_prediction_run is None:
        raise RuntimeError(
            "No prediction run found in the predictions table"
        )

    prediction_run_id = latest_prediction_run["prediction_run_id"]
    model_name = latest_prediction_run["model_name"]
    model_alias = latest_prediction_run["model_alias"]
    model_version = latest_prediction_run["model_version"]

    print(f"Prediction run ID: {prediction_run_id}")
    print(f"Model version: {model_version}")

    monitoring_data_spark = spark.sql(
        f"""
        SELECT
            predictions.client_id,
            predictions.prediction_date,
            predictions.predicted_consumption_kwh,
            actuals.consumption_kwh
        FROM {PREDICTIONS_TABLE} AS predictions

        INNER JOIN {ACTUALS_TABLE} AS actuals
            ON predictions.client_id = actuals.client_id
            AND predictions.prediction_date = actuals.prediction_date

        WHERE predictions.prediction_run_id = '{prediction_run_id}'
        """
    )

    monitoring_data = monitoring_data_spark.toPandas()

    if monitoring_data.empty:
        raise RuntimeError(
            "No observations matched the latest prediction run"
        )

    metrics = calculate_monitoring_metrics(
        monitoring_data
    )

    monitoring_result = pd.DataFrame(
        [
            {
                "monitoring_timestamp": datetime.now(timezone.utc),
                "prediction_run_id": prediction_run_id,
                "model_name": model_name,
                "model_alias": model_alias,
                "model_version": str(model_version),
                "number_of_predictions": metrics[
                    "number_of_predictions"
                ],
                "bias": metrics["bias"],
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
            }
        ]
    )

    monitoring_result_spark = spark.createDataFrame(
        monitoring_result
    )

    (
        monitoring_result_spark.write
        .option("mergeSchema", "true")
        .mode("append")
        .saveAsTable(MONITORING_TABLE)
    )

    print(f"Monitoring results written to: {MONITORING_TABLE}")
    print(
        f"Number of predictions: "
        f"{metrics['number_of_predictions']}"
    )
    print(f"Bias: {metrics['bias']:.3f} kWh")
    print(f"MAE: {metrics['mae']:.3f} kWh")
    print(f"RMSE: {metrics['rmse']:.3f} kWh")


if __name__ == "__main__":
    main()