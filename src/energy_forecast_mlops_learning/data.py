"""Generation and validation of synthetic energy-consumption data."""

import numpy as np
import pandas as pd


def generate_energy_data(
    number_of_days: int = 365,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Generate reproducible daily electricity-consumption data.

    Args:
        number_of_days: Number of daily observations to generate.
        random_seed: Seed controlling the random values.

    Returns:
        A DataFrame containing dates, temperatures, weekend indicators,
        and electricity consumption.
    """
    if number_of_days <= 0:
        raise ValueError("number_of_days must be greater than zero")

    random_generator = np.random.default_rng(random_seed)

    dates = pd.date_range(
        start="2025-01-01",
        periods=number_of_days,
        freq="D",
    )

    day_of_year = dates.day_of_year.to_numpy()

    seasonal_temperature = 10 - 15 * np.cos(2 * np.pi * (day_of_year - 15) / 365)

    temperature_noise = random_generator.normal(
        loc=0,
        scale=4,
        size=number_of_days,
    )

    temperature_c = seasonal_temperature + temperature_noise

    is_weekend = (dates.day_of_week >= 5).astype(int)

    heating_degree = np.maximum(18 - temperature_c, 0)

    consumption_noise = random_generator.normal(
        loc=0,
        scale=3,
        size=number_of_days,
    )

    consumption_kwh = 25 + 2.5 * heating_degree - 3 * is_weekend + consumption_noise

    data = pd.DataFrame(
        {
            "date": dates,
            "temperature_c": temperature_c.round(2),
            "is_weekend": is_weekend,
            "consumption_kwh": consumption_kwh.round(2),
        }
    )

    return data


def validate_energy_data(data: pd.DataFrame) -> None:
    """Validate the quality of an energy-consumption dataset."""

    required_columns = {
        "date",
        "temperature_c",
        "is_weekend",
        "consumption_kwh",
    }

    missing_columns = required_columns - set(data.columns)

    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    if data.empty:
        raise ValueError("The dataset must not be empty")

    if data[list(required_columns)].isna().any().any():
        raise ValueError("The dataset contains missing values")

    if data["date"].duplicated().any():
        raise ValueError("The dataset contains duplicate dates")

    if not data["is_weekend"].isin([0, 1]).all():
        raise ValueError("is_weekend must contain only 0 or 1")

    if (data["consumption_kwh"] < 0).any():
        raise ValueError("consumption_kwh must not be negative")

    if not data["temperature_c"].between(-60, 60).all():
        raise ValueError("temperature_c must be between -60 and 60")


def split_energy_data(
    data: pd.DataFrame,
    train_ratio: float = 0.8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1")

    split_index = int(len(data) * train_ratio)

    train_data = data.iloc[:split_index].copy()
    test_data = data.iloc[split_index:].copy()

    return train_data, test_data
