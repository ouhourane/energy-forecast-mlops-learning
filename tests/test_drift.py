"""Unit tests for data drift detection."""

import numpy as np
import pandas as pd
import pytest

from energy_forecast_mlops_learning.drift import calculate_psi


def test_psi_identical_distributions() -> None:
    """Identical distributions should produce PSI = 0."""

    reference = pd.Series(np.linspace(-20, 20, 100))
    current = reference.copy()

    psi = calculate_psi(reference, current)

    assert psi == pytest.approx(0.0)


def test_psi_detects_distribution_shift() -> None:
    """Different distributions should produce positive PSI."""

    reference = pd.Series(np.linspace(-20, 20, 100))
    current = pd.Series(np.linspace(-5, 35, 100))

    psi = calculate_psi(reference, current)

    assert psi > 0.0


def test_psi_rejects_missing_values() -> None:
    """Missing values should raise an error."""

    reference = pd.Series([-10.0, 0.0, 10.0, np.nan])
    current = pd.Series([-5.0, 5.0, 15.0])

    with pytest.raises(ValueError):
        calculate_psi(reference, current)


def test_psi_rejects_empty_data() -> None:
    """Empty datasets should raise an error."""

    reference = pd.Series(dtype=float)
    current = pd.Series([-10.0, 0.0, 10.0])

    with pytest.raises(ValueError):
        calculate_psi(reference, current)