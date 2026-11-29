import pandas as pd

FEATURE_COLUMNS = [
    "temperature_c",
    "is_weekend",
]

TARGET_COLUMN = "consumption_kwh"


def prepare_features_and_target(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    X = data[FEATURE_COLUMNS].copy()
    y = data[TARGET_COLUMN].copy()

    return X, y
