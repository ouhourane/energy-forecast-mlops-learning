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

    # 4. Utiliser le nom fourni par l'environnement Databricks.
    # Si la variable n'existe pas, utiliser l'expérience par défaut.
    experiment_name = os.getenv(
        "MLFLOW_EXPERIMENT_NAME",
        "/Users/mohamedouhourane@gmail.com/energy-forecast-mlops-learning",
    )
    mlflow.set_experiment(experiment_name)

    # 5. Démarrer un run MLflow
    with mlflow.start_run():
        model = LinearRegression()
        model.fit(X_train, y_train)

        # Prédictions sur toutes les données de test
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

        # 8. Enregistrer les métriques dans MLflow
        mlflow.log_metrics(metrics)

        # 9. Créer un petit exemple d'entrée du modèle
        input_example = X_test.head(5).copy()

        # Produire la sortie correspondant exactement à cet exemple
        output_example = model.predict(input_example)

        # 10. Déduire automatiquement le contrat entrées-sortie
        signature = infer_signature(
            model_input=input_example,
            model_output=output_example,
        )

        # 11. Enregistrer le modèle avec sa signature et son exemple
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            input_example=input_example,
            signature=signature,
        )

    # 12. Afficher les résultats dans l'Output du Job Databricks
    print(f"Experiment : {experiment_name}")
    print(f"Train rows : {len(train_data)}")
    print(f"Test rows  : {len(test_data)}")
    print(f"Features   : {X_train.shape[1]}")
    print(f"MAE        : {metrics['mae']:.3f} kWh")
    print(f"RMSE       : {metrics['rmse']:.3f} kWh")
    print(f"R2         : {metrics['r2']:.3f}")
    print(f"Bias       : {metrics['bias']:.3f} kWh")

    return metrics


if __name__ == "__main__":
    train_model()
