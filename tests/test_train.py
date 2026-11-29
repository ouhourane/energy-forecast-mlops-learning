from energy_forecast_mlops_learning.train import train_model


def test_train_model_returns_expected_metrics() -> None:
    metrics = train_model()

    assert set(metrics) == {"mae", "rmse", "r2", "bias"}
    assert metrics["mae"] >= 0
    assert metrics["rmse"] >= 0
    assert metrics["r2"] <= 1
