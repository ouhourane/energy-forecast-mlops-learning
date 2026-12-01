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


def train_model() -> dict[str, float]:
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

    # 4. Déterminer l'expérience MLflow
    experiment_name = os.getenv(
        "MLFLOW_EXPERIMENT_NAME",
        "/Users/mohamedouhourane@gmail.com/energy-forecast-mlops-learning",
    )

    # Par défaut, les tests locaux n'enregistrent pas dans Unity Catalog.
    # Dans le Job Databricks, cette variable devra avoir la valeur "true".
    register_model_in_uc = (
        os.getenv("REGISTER_MODEL_IN_UC", "false").strip().lower() == "true"
    )

    mlflow.set_experiment(experiment_name)

    # Utiliser le registre Unity Catalog uniquement dans Databricks.
    if register_model_in_uc:
        mlflow.set_registry_uri("databricks-uc")

    # 5. Démarrer un run MLflow
    with mlflow.start_run():
        model = LinearRegression()
        model.fit(X_train, y_train)

        # Prédictions sur les données de test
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

        # 8. Enregistrer les métriques
        mlflow.log_metrics(metrics)

        # 9. Créer un exemple d'entrée
        input_example = X_test.head(5).copy()
        output_example = model.predict(input_example)

        # 10. Déduire la signature du modèle
        signature = infer_signature(
            model_input=input_example,
            model_output=output_example,
        )

        # 11. Enregistrer le modèle
        if register_model_in_uc:
            # Exécution Databricks :
            # enregistre le modèle et crée une version dans Unity Catalog.
            model_info = mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                input_example=input_example,
                signature=signature,
                registered_model_name=REGISTERED_MODEL_NAME,
            )
        else:
            # Exécution locale et pytest :
            # enregistre le modèle dans le run, sans appeler Unity Catalog.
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


if __name__ == "__main__":
    train_model()