"""Tests for energy-consumption prediction monitoring."""

import pandas as pd
import pytest

from energy_forecast_mlops_learning.monitoring import (
    calculate_monitoring_metrics,
)


def test_calculate_monitoring_metrics() -> None:
    """Verify that monitoring metrics are calculated correctly."""

    data = pd.DataFrame(
        {
            "predicted_consumption_kwh": [
                110.0,
                92.0,
                100.0,
            ],
            "consumption_kwh": [
                100.0,
                100.0,
                100.0,
            ],
        }
    )

    metrics = calculate_monitoring_metrics(data)

    assert metrics["number_of_predictions"] == 3

    assert metrics["bias"] == pytest.approx(
        2.0 / 3.0
    )

    assert metrics["mae"] == pytest.approx(
        6.0
    )

    assert metrics["rmse"] == pytest.approx(
        7.393691,
        rel=1e-5,
    )


def test_monitoring_raises_when_column_is_missing() -> None:
    """Verify that a missing required column raises an error."""

    data = pd.DataFrame(
        {
            "predicted_consumption_kwh": [
                110.0,
                92.0,
            ],
        }
    )

    with pytest.raises(
        ValueError,
        match="Missing required columns",
    ):
        calculate_monitoring_metrics(data)


def test_monitoring_raises_when_dataset_is_empty() -> None:
    """Verify that an empty dataset raises an error."""

    data = pd.DataFrame(
        columns=[
            "predicted_consumption_kwh",
            "consumption_kwh",
        ]
    )

    with pytest.raises(
        ValueError,
        match="empty dataset",
    ):
        calculate_monitoring_metrics(data)


def test_monitoring_raises_when_value_is_missing() -> None:
    """Verify that missing values raise an error."""

    data = pd.DataFrame(
        {
            "predicted_consumption_kwh": [
                100.0,
                None,
            ],
            "consumption_kwh": [
                98.0,
                105.0,
            ],
        }
    )

    with pytest.raises(
        ValueError,
        match="missing values",
    ):
        calculate_monitoring_metrics(data)