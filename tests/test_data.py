import pandas as pd
import pytest

from energy_forecast_mlops_learning.data import (
    generate_energy_data,
    split_energy_data,
    validate_energy_data,
)


def test_generate_energy_data_returns_expected_structure() -> None:
    data = generate_energy_data(number_of_days=10)

    expected_columns = [
        "date",
        "temperature_c",
        "is_weekend",
        "consumption_kwh",
    ]

    assert isinstance(data, pd.DataFrame)
    assert len(data) == 10
    assert data.columns.tolist() == expected_columns


def test_generate_energy_data_is_reproducible() -> None:
    first_data = generate_energy_data(
        number_of_days=10,
        random_seed=42,
    )
    second_data = generate_energy_data(
        number_of_days=10,
        random_seed=42,
    )

    pd.testing.assert_frame_equal(first_data, second_data)


def test_generate_energy_data_rejects_invalid_number_of_days() -> None:
    with pytest.raises(
        ValueError,
        match="number_of_days must be greater than zero",
    ):
        generate_energy_data(number_of_days=0)


def test_validate_energy_data_accepts_valid_data() -> None:
    data = generate_energy_data(number_of_days=10)

    validate_energy_data(data)


def test_validate_energy_data_rejects_negative_consumption() -> None:
    data = generate_energy_data(number_of_days=10)
    data.loc[0, "consumption_kwh"] = -100

    with pytest.raises(
        ValueError,
        match="consumption_kwh must not be negative",
    ):
        validate_energy_data(data)


def test_split_energy_data_returns_expected_sizes() -> None:
    data = generate_energy_data(number_of_days=100)

    train_data, test_data = split_energy_data(data, train_ratio=0.8)

    assert len(train_data) == 80
    assert len(test_data) == 20


def test_split_energy_data_rejects_invalid_ratio() -> None:
    data = generate_energy_data(number_of_days=100)

    with pytest.raises(
        ValueError,
        match="train_ratio must be between 0 and 1",
    ):
        split_energy_data(data, train_ratio=1.5)
