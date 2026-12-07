import argparse
import os

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from energy_forecast_mlops_learning.data import (
    generate_energy_data,
    split_energy_data,
    validate_energy_data,
)
from energy_forecast_mlops_learning.modeling import prepare_features_and_target

REGISTERED_MODEL_NAME = "mlops_dev.energy_forecast.consumption_model"


def train_model(
    register_model_in_uc: bool = False,
) -> dict[str, float]:
    # 1. Générer et valider les données
    data = generate_energy_data(
        number_of_days=365,
        random_seed=42,
    )
    validate_energy_data(data)

    # 2. Séparer les données d'entraînement et de test
    train_data, test_data = split_energy_data(
        data,
        train_ratio=0.8,
    )

    # 3. Préparer les variables explicatives X et la cible y
    X_train, y_train = prepare_features_and_target(train_data)
    X_test, y_test = prepare_features_and_target(test_data)

    # 4. Déterminer le nom de l'expérience MLflow
    experiment_name = os.getenv(
        "MLFLOW_EXPERIMENT_NAME",
        "/Users/mohamedouhourane@gmail.com/energy-forecast-mlops-learning",
    )

    mlflow.set_experiment(experiment_name)

    # Utiliser Unity Catalog seulement lorsque le paramètre vaut True.
    if register_model_in_uc:
        mlflow.set_registry_uri("databricks-uc")

    # 5. Démarrer le run MLflow
    with mlflow.start_run():
        # Entraîner le modèle
        model = LinearRegression()
        model.fit(X_train, y_train)

        # Prédire la consommation sur les données de test
        predictions = model.predict(X_test)

        # 6. Calculer les métriques
        metrics = {
            "mae": float(mean_absolute_error(y_test, predictions)),
            "rmse": float(mean_squared_error(y_test, predictions) ** 0.5),
            "r2": float(r2_score(y_test, predictions)),
            "bias": float((predictions - y_test).mean()),
        }

        # 7. Enregistrer les paramètres dans MLflow
        mlflow.log_param("model_type", "LinearRegression")
        mlflow.log_param("number_of_days", 365)
        mlflow.log_param("random_seed", 42)
        mlflow.log_param("train_ratio", 0.8)
        mlflow.log_param("number_of_features", X_train.shape[1])
        mlflow.log_param("register_model_in_uc", register_model_in_uc)

        # 8. Enregistrer les métriques dans MLflow
        mlflow.log_metrics(metrics)
        # Enregistrer les variables d'entraînement
        # comme référence pour le Data Drift.

        mlflow.log_table(
            data=X_train.reset_index(drop=True),
            artifact_file="training_reference.json",
        )
        # 9. Créer un exemple d'entrée du modèle
        input_example = X_test.head(5).copy()
        output_example = model.predict(input_example)

        # 10. Déduire la signature du modèle
        signature = infer_signature(
            model_input=input_example,
            model_output=output_example,
        )

        # 11. Enregistrer le modèle
        if register_model_in_uc:
            # Dans le Job Databricks :
            # enregistre le modèle et crée une version dans Unity Catalog.
            model_info = mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                input_example=input_example,
                signature=signature,
                registered_model_name=REGISTERED_MODEL_NAME,
            )
        else:
            # En local et dans pytest :
            # enregistre seulement le modèle dans le run MLflow.
            model_info = mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                input_example=input_example,
                signature=signature,
            )

    # 12. Afficher les résultats
    print(f"Experiment      : {experiment_name}")
    print(f"Register in UC  : {register_model_in_uc}")
    print(f"Train rows      : {len(train_data)}")
    print(f"Test rows       : {len(test_data)}")
    print(f"Features        : {X_train.shape[1]}")
    print(f"MAE             : {metrics['mae']:.3f} kWh")
    print(f"RMSE            : {metrics['rmse']:.3f} kWh")
    print(f"R2              : {metrics['r2']:.3f}")
    print(f"Bias            : {metrics['bias']:.3f} kWh")
    print(f"Model URI       : {model_info.model_uri}")

    if register_model_in_uc:
        print(f"Registered model: {REGISTERED_MODEL_NAME}")

    return metrics


def main() -> None:
    # Lire les paramètres transmis à la commande train-energy-model.
    parser = argparse.ArgumentParser(
        description="Train the energy consumption forecasting model.",
    )

    parser.add_argument(
        "--register-model-in-uc",
        default="false",
        choices=("true", "false"),
        help="Register the trained model in Unity Catalog.",
    )

    arguments = parser.parse_args()

    register_model_in_uc = arguments.register_model_in_uc == "true"

    train_model(
        register_model_in_uc=register_model_in_uc,
    )


if __name__ == "__main__":
    main()