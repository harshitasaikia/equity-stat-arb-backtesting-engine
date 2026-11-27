"""Tests for the deterministic synthetic data generators."""

import numpy as np
import pandas as pd
import pytest

from src.synthetic import (
    ar1_noise,
    make_cointegrated_pair,
    make_independent_random_walks,
    make_open_prices,
    make_tiny_price_series,
)


def test_same_seed_gives_identical_data():
    pd.testing.assert_frame_equal(make_cointegrated_pair(seed=1), make_cointegrated_pair(seed=1))
    pd.testing.assert_frame_equal(
        make_independent_random_walks(seed=3), make_independent_random_walks(seed=3)
    )


def test_different_seed_gives_different_data():
    assert not make_cointegrated_pair(seed=1).equals(make_cointegrated_pair(seed=2))


def test_cointegrated_pair_shape_and_index():
    df = make_cointegrated_pair(n_days=250)
    assert list(df.columns) == ["A", "B"]
    assert len(df) == 250
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.is_monotonic_increasing
    assert (df > 0).all().all()


def test_cointegrated_pair_residual_is_the_ar1_noise():
    """A - alpha - beta*B should be exactly the AR(1) noise drawn with the same seed."""
    seed, n, alpha, beta, phi = 42, 1000, 10.0, 1.5, 0.8
    df = make_cointegrated_pair(seed=seed, n_days=n, alpha=alpha, beta=beta, ar_phi=phi)
    residual = df["A"] - alpha - beta * df["B"]

    # Re-create the noise: the generator draws B's shocks first, then the noise.
    rng = np.random.default_rng(seed)
    rng.normal(0.0, 1.0, size=n)  # skip B's shocks
    expected_noise = ar1_noise(rng, n, phi, 1.0)
    np.testing.assert_allclose(residual.to_numpy(), expected_noise, atol=1e-9)


def test_independent_walks_column_names():
    assert list(make_independent_random_walks().columns) == ["A", "B"]
    assert list(make_independent_random_walks(n_series=3).columns) == ["S1", "S2", "S3"]
    assert list(make_independent_random_walks(n_series=1, names=["X"]).columns) == ["X"]


def test_open_prices_follow_previous_close():
    close = make_independent_random_walks(n_days=100)
    opens = make_open_prices(close, seed=0, overnight_std=0.0)
    pd.testing.assert_series_equal(opens.iloc[0], close.iloc[0])
    # With zero overnight gap, each open equals the previous close exactly.
    pd.testing.assert_frame_equal(opens.iloc[1:], close.shift(1).iloc[1:])


def test_tiny_series_values():
    s = make_tiny_price_series()
    assert len(s) == 6
    assert s.iloc[0] == 100.0
    assert s.iloc[-1] == pytest.approx(99.7101)


@pytest.mark.parametrize(
    "kwargs",
    [{"n_days": 1}, {"ar_phi": 1.0}, {"ar_phi": -1.2}, {"noise_std": 0.0}, {"b_step_std": -1.0}],
)
def test_cointegrated_pair_invalid_params_raise(kwargs):
    with pytest.raises(ValueError):
        make_cointegrated_pair(**kwargs)


def test_non_positive_price_raises():
    # A start price of 1 with large steps must go below zero.
    with pytest.raises(ValueError, match="non-positive"):
        make_independent_random_walks(start_price=1.0, step_std=5.0)


def test_mismatched_names_raise():
    with pytest.raises(ValueError):
        make_independent_random_walks(n_series=2, names=["only_one"])
