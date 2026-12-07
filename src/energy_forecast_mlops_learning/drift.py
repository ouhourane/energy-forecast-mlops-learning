"""Data drift detection using Population Stability Index."""

import numpy as np
import pandas as pd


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