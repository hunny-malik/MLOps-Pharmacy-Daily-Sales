"""
Tests for drift detection, monitoring, and retraining functions.
Ensures zero external dependency on raw data files (uses synthetic test fixtures).
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from src.mp108.monitoring import compute_psi, evaluate_mae_by_group, run_drift_analysis
from src.mp108.pipeline import create_pipeline


def test_compute_psi_identical_distributions():
    """PSI of a distribution against itself should be zero."""
    data = np.random.normal(loc=50.0, scale=10.0, size=500)
    psi = compute_psi(data, data, num_bins=10)
    assert psi == pytest.approx(0.0, abs=1e-3)


def test_compute_psi_shifted_distribution():
    """PSI between clearly shifted distributions should be positive and substantial."""
    base = np.random.normal(loc=10.0, scale=2.0, size=500)
    shifted = np.random.normal(loc=50.0, scale=2.0, size=500)
    psi = compute_psi(base, shifted, num_bins=10)
    assert psi > 0.25


def test_run_drift_analysis_synthetic():
    """Verify run_drift_analysis correctly identifies the most drifted column."""
    np.random.seed(42)
    n = 200
    train_df = pd.DataFrame({
        "feat_stable": np.random.normal(10, 1, n),
        "feat_drifted": np.random.normal(10, 1, n),
    })
    later_df = pd.DataFrame({
        "feat_stable": np.random.normal(10, 1, n),
        "feat_drifted": np.random.normal(100, 1, n),  # huge drift
    })
    psi_dict, most_drifted = run_drift_analysis(
        train_df, later_df, numeric_cols=["feat_stable", "feat_drifted"]
    )
    assert most_drifted == "feat_drifted"
    assert psi_dict["feat_drifted"] > psi_dict["feat_stable"]


def test_evaluate_mae_by_group_synthetic():
    """Verify group-wise MAE evaluation correctly identifies the worst-served locality."""
    pipe = create_pipeline(Ridge())
    df_train = pd.DataFrame({
        "flu_cases_reported": [10.0, 20.0, 30.0, 40.0],
        "temp_c": [15.0, 20.0, 25.0, 30.0],
        "nearby_clinics": [1.0, 2.0, 3.0, 4.0],
        "discount_pct": [5.0, 10.0, 15.0, 20.0],
        "stock_lines": [100.0, 200.0, 300.0, 400.0],
        "distance_to_hospital_km": [1.0, 2.0, 3.0, 4.0],
        "shop_type": ["chain", "independent", "chain", "hospital_store"],
        "locality": ["Old Town", "New Town", "Old Town", "New Town"],
        "units_sold": [100.0, 200.0, 300.0, 400.0],
    })
    features = [
        "flu_cases_reported", "temp_c", "nearby_clinics", "discount_pct",
        "stock_lines", "distance_to_hospital_km", "shop_type", "locality",
    ]
    pipe.fit(df_train[features], df_train["units_sold"])

    later_test = pd.DataFrame({
        "flu_cases_reported": [10.0, 20.0],
        "temp_c": [15.0, 20.0],
        "nearby_clinics": [1.0, 2.0],
        "discount_pct": [5.0, 10.0],
        "stock_lines": [100.0, 200.0],
        "distance_to_hospital_km": [1.0, 2.0],
        "shop_type": ["chain", "independent"],
        "locality": ["Old Town", "New Town"],
        "units_sold": [100.0, 999.0],  # big error on New Town
    })
    mae_dict, worst = evaluate_mae_by_group(
        pipe, later_test, group_col="locality", features=features
    )
    assert worst == "New Town"
    assert mae_dict["New Town"] > mae_dict["Old Town"]
