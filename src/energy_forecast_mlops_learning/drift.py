"""Data drift detection using Population Stability Index."""
"""Data drift detection using Population Stability Index."""

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient

MODEL_NAME = "mlops_dev.energy_forecast.consumption_model"

MODEL_ALIAS = "champion"

INPUT_TABLE = "mlops_dev.energy_forecast.prediction_input"


def calculate_psi(
    reference: pd.Series,
    current: pd.Series,
    number_of_bins: int = 10,
) -> float:
    """Compare two numerical distributions using PSI."""

    if number_of_bins < 2:
        raise ValueError("number_of_bins must be at least 2")

    reference_values = pd.to_numeric(reference, errors="raise").to_numpy(
        dtype=float
    )
    current_values = pd.to_numeric(current, errors="raise").to_numpy(
        dtype=float
    )

    if len(reference_values) == 0 or len(current_values) == 0:
        raise ValueError("Both datasets must contain observations")

    if not np.isfinite(reference_values).all():
        raise ValueError("Reference data contains invalid values")

    if not np.isfinite(current_values).all():
        raise ValueError("Current data contains invalid values")

    # Define bins using only the reference distribution.
    bin_edges = np.quantile(
        reference_values,
        np.linspace(0, 1, number_of_bins + 1),
    )

    bin_edges = np.unique(bin_edges)

    if len(bin_edges) < 3:
        raise ValueError(
            "Reference data does not contain enough distinct values"
        )

    # Include values outside the historical range.
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    reference_counts, _ = np.histogram(
        reference_values,
        bins=bin_edges,
    )

    current_counts, _ = np.histogram(
        current_values,
        bins=bin_edges,
    )

    reference_proportions = (
        reference_counts / reference_counts.sum()
    )

    current_proportions = (
        current_counts / current_counts.sum()
    )

    # Avoid log(0) using a small smoothing value.
    epsilon = 1e-6

    reference_proportions = np.maximum(
        reference_proportions,
        epsilon,
    )

    current_proportions = np.maximum(
        current_proportions,
        epsilon,
    )

    psi = np.sum(
        (current_proportions - reference_proportions)
        * np.log(
            current_proportions / reference_proportions
        )
    )

    return float(psi)

def load_training_reference() -> tuple[pd.DataFrame, str]:
    """Load training features for the Champion model."""

    mlflow.set_registry_uri("databricks-uc")

    client = MlflowClient()

    champion = client.get_model_version_by_alias(
        name=MODEL_NAME,
        alias=MODEL_ALIAS,
    )

    print(f"Champion version: {champion.version}")
    print(f"Training run ID: {champion.run_id}")

    artifact_uri = (
        f"runs:/{champion.run_id}/training_reference.json"
    )

    reference_json = mlflow.artifacts.load_dict(
        artifact_uri
    )

    reference_data = pd.DataFrame(
        reference_json["data"],
        columns=reference_json["columns"],
    )

    return reference_data, str(champion.version)


def calculate_temperature_drift(
    reference_data: pd.DataFrame,
    current_data: pd.DataFrame,
) -> float:
    """Calculate temperature PSI."""

    psi = calculate_psi(
        reference=reference_data["temperature_c"],
        current=current_data["temperature_c"],
    )

    return psi


def main() -> None:
    """Execute data drift monitoring in Databricks."""

    from pyspark.sql import SparkSession

    spark = SparkSession.builder.getOrCreate()

    # 1. Charger la référence du modèle Champion
    reference_data, model_version = load_training_reference()

    # 2. Charger les nouvelles données
    current_data = spark.table(
        INPUT_TABLE
    ).toPandas()

    if current_data.empty:
        raise ValueError(
            "Prediction input table contains no observations"
        )

    # 3. Calculer le PSI
    psi = calculate_temperature_drift(
        reference_data=reference_data,
        current_data=current_data,
    )

    # 4. Afficher les résultats
    print(f"Model version: {model_version}")

    print(f"Reference observations: {len(reference_data)}")

    print(f"Current observations: {len(current_data)}")

    print(f"Temperature PSI: {psi:.4f}")


if __name__ == "__main__":
    main()