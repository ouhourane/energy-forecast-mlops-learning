import json
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from energy_forecast_mlops_learning.data import (
    generate_energy_data,
    split_energy_data,
    validate_energy_data,
)
from energy_forecast_mlops_learning.modeling import prepare_features_and_target


def train_model() -> dict[str, float]:
    data = generate_energy_data(
        number_of_days=365,
        random_seed=42,
    )
    validate_energy_data(data)

    train_data, test_data = split_energy_data(
        data,
        train_ratio=0.8,
    )

    X_train, y_train = prepare_features_and_target(train_data)
    X_test, y_test = prepare_features_and_target(test_data)

    mlflow.set_experiment("/Users/mohamedouhourane@gmail.com/energy-forecast-mlops-learning")

    with mlflow.start_run():
        model = LinearRegression()
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        metrics = {
            "mae": float(mean_absolute_error(y_test, predictions)),
            "rmse": float(mean_squared_error(y_test, predictions) ** 0.5),
            "r2": float(r2_score(y_test, predictions)),
            "bias": float((predictions - y_test).mean()),
        }

        mlflow.log_param("model_type", "LinearRegression")
        mlflow.log_param("number_of_days", 365)
        mlflow.log_param("train_ratio", 0.8)

        mlflow.log_metrics(metrics)

        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
        )

    print(f"Train rows : {len(train_data)}")
    print(f"Test rows  : {len(test_data)}")
    print(f"MAE        : {metrics['mae']:.3f} kWh")
    print(f"RMSE       : {metrics['rmse']:.3f} kWh")
    print(f"R2         : {metrics['r2']:.3f}")
    print(f"Bias       : {metrics['bias']:.3f} kWh")

    return metrics


if __name__ == "__main__":
    train_model()
