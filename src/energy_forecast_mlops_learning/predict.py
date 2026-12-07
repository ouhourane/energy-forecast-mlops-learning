from uuid import uuid4

import mlflow
import pandas as pd
from mlflow import MlflowClient
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

MODEL_NAME = "mlops_dev.energy_forecast.consumption_model"
MODEL_ALIAS = "champion"

INPUT_TABLE = "mlops_dev.energy_forecast.prediction_input"
OUTPUT_TABLE = "mlops_dev.energy_forecast.predictions"

MODEL_FEATURES = [
    "temperature_c",
    "is_weekend",
]


def get_champion_version() -> str:
    client = MlflowClient(
        registry_uri="databricks-uc",
    )

    champion = client.get_model_version_by_alias(
        name=MODEL_NAME,
        alias=MODEL_ALIAS,
    )

    return str(champion.version)


def load_champion_model():
    mlflow.set_registry_uri("databricks-uc")

    model_uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"

    print(f"Loading model: {model_uri}")

    return mlflow.pyfunc.load_model(model_uri)


def predict_consumption(data: pd.DataFrame) -> pd.DataFrame:
    model = load_champion_model()

    model_input = data[MODEL_FEATURES].copy()

    predictions = model.predict(model_input)

    result = data.copy()
    result["predicted_consumption_kwh"] = predictions

    return result


def main():
    spark = SparkSession.builder.getOrCreate()

    prediction_run_id = str(uuid4())
    model_version = get_champion_version()

    print(f"Reading input table: {INPUT_TABLE}")
    print(f"Prediction run ID: {prediction_run_id}")
    print(f"Model alias: {MODEL_ALIAS}")
    print(f"Model version: {model_version}")

    input_spark_df = spark.table(INPUT_TABLE)

    input_pandas_df = input_spark_df.toPandas()

    if input_pandas_df.empty:
        print("No data available for prediction.")
        return

    result_pandas_df = predict_consumption(input_pandas_df)

    result_spark_df = spark.createDataFrame(result_pandas_df)

    result_spark_df = (
        result_spark_df
        .withColumn(
            "prediction_timestamp",
            F.current_timestamp(),
        )
        .withColumn(
            "prediction_run_id",
            F.lit(prediction_run_id),
        )
        .withColumn(
            "model_name",
            F.lit(MODEL_NAME),
        )
        .withColumn(
            "model_alias",
            F.lit(MODEL_ALIAS),
        )
        .withColumn(
            "model_version",
            F.lit(model_version),
        )
    )

    (
        result_spark_df.write
        .option("mergeSchema", "true")
        .mode("append")
        .saveAsTable(OUTPUT_TABLE)
    )

    print(f"Predictions written to: {OUTPUT_TABLE}")

    result_spark_df.show(
        truncate=False,
    )


if __name__ == "__main__":
    main()